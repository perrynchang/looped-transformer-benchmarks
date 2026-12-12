"""Fresh, resumable mixed BIO/QA pretraining; historical trainers stay unchanged."""
import argparse
from contextlib import nullcontext
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from bios.dataset import sha256
from bios.loop_model import LoopConfig, LoopGPT2RoPE, architecture_counts
from experiments.four_loop_mixed_model import (research_config, config_path, validate_config, ARCHITECTURES)
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json, reconcile_metrics
from experiments.evaluate import verify_file
from experiments.training_reference import training_reference
from experiments.fresh_mixed_data import FreshRecordStream, GROUPS, SOURCE_ORDER, SAMPLER_VERSION, target_contributions

TOKENS = Path('data/generated/tokenized_pilot')
PROTOCOL = 'docs/FOUR_LOOP_PROTOCOL.md'
STEPS = 37384
MILESTONES = (0, 3739, 11215, STEPS)
REFERENCE = str(training_reference('scaled_mixed'))
REPORT_HASH = '4f25d0e30afea085b754d75f6a8ad91230637a44e70c50b0a92b06d13ec4fb2f'
SOURCES = ('bios/model.py', 'bios/loop_model.py', 'experiments/four_loop_mixed_model.py', 'bios/dataset.py', 'experiments/fresh_mixed_data.py',
           'experiments/four_loop_mixed_train.py', 'experiments/architecture_runtime.py',
           'experiments/architecture_study.py', 'experiments/evaluate.py',
           'experiments/run_state.py', 'experiments/training_reference.py', REFERENCE, PROTOCOL,
           'experiments/four_loop_spec.py', 'docs/four_loop_inputs.json')


def atomic_save(path, value):
    temp = path.with_suffix('.tmp')
    torch.save(value, temp)
    temp.replace(path)


def learning_rate(update, steps=STEPS):
    if not 1 <= update <= steps:
        raise ValueError('Update outside schedule')
    if update <= 1000:
        return .001 * update / 1000
    return .0001 + .5 * (.001 - .0001) * (1 + math.cos(math.pi * (update-1000) / (steps-1000)))


def read_config(path):
    m = json.loads(path.read_text())['model']
    fixed = dict(architecture='gpt2_style_rope', activation='gelu_new',
                 normalization='pre_layer_norm', linear_bias=True,
                 layer_norm_bias=True, output_bias=False)
    if any(m.get(k) != v for k, v in fixed.items()):
        raise ValueError('Unsupported model configuration')
    config = LoopConfig(**{k: m[k] for k in ('vocab_size', 'd_model', 'n_heads',
        'mlp_ratio', 'context_length', 'rope_theta', 'layer_norm_eps', 'tie_word_embeddings', 'dropout')},
        n_layers=m['n_layers'], repetitions=m['repetitions'])
    config.validate()
    return config


def token_files(root):
    return [root / n for n in ('report.json', 'tokenizer.json', 'manifest.json')] + [
        root / f'{group}.{suffix}.bin' for group in GROUPS for suffix in ('tokens', 'offsets')]


def make_contract(args, config, runtime):
    manifest = json.loads((args.tokens / 'manifest.json').read_text())
    for path in token_files(args.tokens):
        if path.name != 'manifest.json':
            verify_file(args.tokens, manifest, path.name)
    report = json.loads((args.tokens / 'report.json').read_text())
    if report['vocab_size'] != config.vocab_size or report['eos_id'] != config.vocab_size - 1:
        raise ValueError('Tokenizer/model mismatch')
    contract = dict(phase='four_loop_mixed', architecture=args.architecture, seed=101, steps=args.steps,
        batch_size=args.batch_size, sequence_length=args.sequence_length,
        source_order=list(SOURCE_ORDER),
        sampler=dict(version=SAMPLER_VERSION, start="uniform_source_token",
                     continuation="uniform_record_with_replacement", rng_seeds={g:101 for g in GROUPS},
                     trace_columns=["batch_row","record_index","record_offset","token_count"]),
        groups=list(GROUPS), objective='all_next_tokens', smoke=args.smoke,
        runtime=runtime, device_type=args.device, torch_version=str(torch.__version__),
        config_sha256=sha256(args.config), model_config=config.__dict__,
        data_hashes={p.name: sha256(p) for p in token_files(args.tokens)},
        source_text_sha256={g: report['groups'][g]['source_sha256'] for g in GROUPS},
        source_manifest_sha256=report['source_manifests']['bio'],
        implementation_sha256={p: sha256(Path(p)) for p in SOURCES},
        optimizer=dict(lr=.001, min_lr=.0001, warmup_updates=1000,
                       betas=[.9, .95], eps=1e-6, weight_decay=.1, clip=1.))
    if not args.smoke:
        matched_reference(contract)
    return contract


def matched_reference(contract):
    """Allow only declared sharing/depth changes to the successful baseline."""
    path = Path(REFERENCE)
    reference = json.loads(path.read_text())['metadata']['training_contract']
    allowed = {'phase', 'architecture', 'config_sha256', 'model_config', 'implementation_sha256'}
    if contract.keys() != reference.keys():
        raise ValueError('Comparison contract fields changed')
    for key in reference.keys() - allowed:
        if contract[key] != reference[key]:
            raise ValueError('Reference setting differs: '+key)
    architecture = contract['architecture']
    validate_config(architecture, LoopConfig(**contract['model_config']), False)
    expected = dict(reference['model_config'],
        n_layers=ARCHITECTURES[architecture][0], repetitions=ARCHITECTURES[architecture][1])
    if contract['model_config'] != expected:
        raise ValueError('Only declared unique depth and repetitions may change')
    if contract['phase'] != 'four_loop_mixed' or contract['config_sha256'] != sha256(config_path(architecture)):
        raise ValueError('Comparison phase or configuration differs')
    for name, digest in reference['implementation_sha256'].items():
        if sha256(Path(name)) != digest:
            raise ValueError('Historical baseline source changed: '+name)
    return sha256(path)


def accumulated_backward(model, batches, total_tokens, device):
    """One token-weighted loss over all microbatches; no optimizer step here."""
    losses = {g: 0. for g in GROUPS}
    counts = {g: 0 for g in GROUPS}
    for group, x, y in batches:
        amp = torch.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else nullcontext()
        with amp:
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, model.config.vocab_size), y.reshape(-1), reduction='sum')
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        (loss / total_tokens).backward()
        losses[group] += float(loss.detach())
        counts[group] += y.numel()
    if sum(counts.values()) != total_tokens:
        raise ValueError('Accumulated token denominator mismatch')
    return losses, counts


def train(args):
    runtime = configure_runtime()
    torch.set_num_threads(4)
    if (not 0 <= args.stop_at <= args.steps or min(args.steps, args.batch_size,
            args.sequence_length, args.save_every) < 1 or args.save_every > 500):
        raise ValueError('Invalid training budget')
    config = read_config(args.config)
    validate_config(args.architecture, config, args.smoke)
    if args.sequence_length > config.context_length:
        raise ValueError('Context too short')
    if args.device == 'cuda' and not torch.cuda.is_bf16_supported():
        raise ValueError('BF16 is required on CUDA')
    if not args.smoke and (args.tokens != TOKENS or args.config != config_path(args.architecture)
            or config != research_config(args.architecture) or sha256(args.tokens/'report.json') != REPORT_HASH
            or args.steps != STEPS or args.batch_size != 4 or args.sequence_length != 512
            or args.device != 'cuda'):
        raise ValueError('Research run differs from fixed protocol')
    if not args.smoke and args.architecture != 'loop_6x4_w384':
        raise ValueError('Only the new four-loop model is authorized for research')
    contract = make_contract(args, config, runtime)
    # Lock lives beside output, so an initial failure cannot legitimize nonempty output.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _train_locked(args, config, contract)


def _train_locked(args, config, contract):
    args.output.mkdir(exist_ok=True)
    if not args.resume and any(args.output.iterdir()):
        raise ValueError('Choose fresh output or resume')
    checkpoint = args.output/'checkpoint.pt'
    torch.manual_seed(101)
    random.seed(101)
    model = LoopGPT2RoPE(config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, betas=(.9, .95), eps=1e-6, weight_decay=.1)
    streams = {g: FreshRecordStream(args.tokens, g) for g in GROUPS}
    rngs = {g: np.random.default_rng(101) for g in GROUPS}
    chains = {g: bytes(32) for g in GROUPS}
    tokens_seen = {g: 0 for g in GROUPS}
    record_targets = {g: np.zeros(streams[g].records, dtype=np.int64) for g in GROUPS}
    step = 0
    if args.resume:
        state = torch.load(checkpoint, map_location=args.device, weights_only=False)
        if (state.get('phase') != 'four_loop_mixed' or state['training_contract'] != contract
                or state['model_config'] != config.__dict__):
            raise ValueError('Resume contract changed')
        if state['step'] > args.stop_at:
            raise ValueError('Cannot rewind checkpoint')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        step = state['step']
        for g in GROUPS:
            rngs[g].bit_generator.state = state['numpy_rngs'][g]
            chains[g] = bytes.fromhex(state['sample_chains'][g])
        tokens_seen = state['tokens_seen']
        for g in GROUPS:
            record_targets[g] = state['record_target_tokens'][g].cpu().numpy().copy()
            if (record_targets[g].shape != (streams[g].records,) or record_targets[g].dtype != np.int64
                    or np.any(record_targets[g] < 0) or int(record_targets[g].sum()) != tokens_seen[g]):
                raise ValueError('Checkpoint per-record counters disagree')
        expected = {g: step * SOURCE_ORDER.count(g) * args.batch_size * args.sequence_length for g in GROUPS}
        if tokens_seen != expected:
            raise ValueError('Checkpoint token counters disagree')
        random.setstate(state['python_rng'])
        torch.set_rng_state(state['torch_rng'].cpu())
        if args.device == 'cuda':
            torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
        reconcile_metrics(args.output, step)
    counts = architecture_counts(config)
    atomic_json(args.output/'run.json', dict(training_contract=contract, parameter_counts=counts))

    def save():
        atomic_save(checkpoint, dict(phase='four_loop_mixed', step=step, model=model.state_dict(),
            model_config=config.__dict__, optimizer=optimizer.state_dict(), training_contract=contract,
            parameter_counts=counts, token_report_sha256=contract['data_hashes']['report.json'],
            tokens_seen=tokens_seen, record_target_tokens={g:torch.from_numpy(record_targets[g].copy()) for g in GROUPS},
            sample_chains={g: chains[g].hex() for g in GROUPS},
            numpy_rngs={g: rngs[g].bit_generator.state for g in GROUPS},
            python_rng=random.getstate(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if args.device == 'cuda' else None))

    def batches():
        for group in SOURCE_ORDER:
            x, y, trace = streams[group].batch(args.batch_size, args.sequence_length, args.device, rngs[group])
            contributions = target_contributions(trace)
            if int(contributions.sum()) != y.numel():
                raise ValueError('Trace target counts disagree')
            np.add.at(record_targets[group], trace[:,1], contributions)
            chains[group] = hashlib.sha256(chains[group] + trace.astype('<i8').tobytes()).digest()
            yield group, x, y

    fields = ['step', 'learning_rate', 'loss', 'bio_loss', 'qa_loss', 'bio_tokens', 'qa_tokens',
              'bio_tokens_seen', 'qa_tokens_seen', 'bio_sample_sha256', 'qa_sample_sha256', 'update_seconds']
    logpath = args.output/'metrics.csv'
    header = not logpath.exists()
    model.train()
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    total_tokens = len(SOURCE_ORDER) * args.batch_size * args.sequence_length
    timings = []
    with logpath.open('a', newline='') as log:
        writer = csv.DictWriter(log, fieldnames=fields)
        if header:
            writer.writeheader()
        for target in range(step + 1, args.stop_at + 1):
            start = time.perf_counter()
            lr = learning_rate(target, args.steps)
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            losses, ntokens = accumulated_backward(model, batches(), total_tokens, args.device)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if args.device == 'cuda':
                torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            timings.append(seconds)
            step = target
            for g in GROUPS:
                tokens_seen[g] += ntokens[g]
            record = dict(step=step, learning_rate=lr, loss=sum(losses.values()) / total_tokens,
                bio_loss=losses['biographies']/ntokens['biographies'], qa_loss=losses['qa_train']/ntokens['qa_train'],
                bio_tokens=ntokens['biographies'], qa_tokens=ntokens['qa_train'],
                bio_tokens_seen=tokens_seen['biographies'], qa_tokens_seen=tokens_seen['qa_train'],
                bio_sample_sha256=chains['biographies'].hex(), qa_sample_sha256=chains['qa_train'].hex(),
                update_seconds=seconds)
            writer.writerow(record)
            log.flush()
            if step == 1 or step % 100 == 0 or step == args.stop_at:
                print(json.dumps(record), flush=True)
            if step % args.save_every == 0:
                save()
    save()
    atomic_json(args.output/'record_exposures.json', {g:dict(
        records=streams[g].records, supervised_tokens=int(record_targets[g].sum()),
        covered_records=int((record_targets[g]>0).sum()),
        target_tokens_quantiles=np.quantile(record_targets[g],[0,.25,.5,.75,1]).tolist(),
        token_pass_equivalents_quantiles=np.quantile(record_targets[g]/streams[g].lengths,[0,.25,.5,.75,1]).tolist())
        for g in GROUPS})
    atomic_json(args.output/'segment.json', dict(stop=step, updates=len(timings), update_seconds=timings,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if args.device == 'cuda' else None,
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved() if args.device == 'cuda' else None))
    return checkpoint


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tokens', type=Path, default=TOKENS)
    p.add_argument('--architecture', choices=tuple(ARCHITECTURES), required=True)
    p.add_argument('--config', type=Path)
    p.add_argument('--steps', type=int, default=STEPS)
    p.add_argument('--stop-at', type=int, default=STEPS)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--sequence-length', type=int, default=512)
    p.add_argument('--save-every', type=int, default=500)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke', action='store_true', help='Software checks only; never accepted as research checkpoints')
    args = p.parse_args()
    if args.config is None:
        args.config = config_path(args.architecture)
    return args


if __name__ == '__main__':
    train(parse_args())
