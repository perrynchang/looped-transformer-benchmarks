"""Three end-to-end addition controls; no changes to BIO models or trainers."""
import argparse
import copy
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.nn import functional as F
import transformers
from transformers.optimization import Adafactor

from bios.loop_model import LoopConfig, LoopGPT2RoPE, architecture_counts
from experiments import addition_control_data as data

SOURCE_FILES = (
    'bios/__init__.py', 'bios/model.py', 'bios/loop_model.py', 'bios/dataset.py',
    'experiments/__init__.py', 'experiments/addition_control_data.py',
    'experiments/addition_control.py', 'experiments/addition_control_launch.py',
    'tests/test_addition_control.py', 'configs/addition_control.json',
    'requirements-addition-control.txt', 'docs/ADDITION_CONTROL_PROTOCOL.md',
    'scripts/preflight_bouchet_addition.sbatch', 'scripts/train_bouchet_addition.sbatch',
    'scripts/continue_bouchet_addition.sbatch',
    str(data.ROOT / 'manifest.json'), str(data.ROOT / 'validation.jsonl'),
)
RUNS = Path('runs/addition_control_20261107')
MANIFEST = Path('artifacts/addition_control_manifest.json')
PLAN = Path('artifacts/addition_control_execution_plan.json')
PREFLIGHT = RUNS / 'preflight.json'


def utc():
    return datetime.now(timezone.utc).isoformat()


def fingerprints():
    return {name: data.digest(name) for name in SOURCE_FILES}


def verify_manifest():
    manifest = json.loads(MANIFEST.read_text())
    if fingerprints() != manifest['source_sha256']:
        raise ValueError('Addition control source or data changed after preparation')
    # Historical source identities are checked read-only, never rewritten.
    for name, expected in manifest['protected_sha256'].items():
        if data.digest(name) != expected:
            raise ValueError('Protected historical file changed: ' + name)
    return manifest


def configure(device):
    torch.set_num_threads(4 if device == 'cuda' else 2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if device == 'cuda' and (not torch.cuda.is_available() or not os.environ.get('SLURM_JOB_ID')):
        raise RuntimeError('CUDA work requires an allocated Slurm GPU')


def model_config(architecture, cfg=None):
    cfg = cfg or data.config()
    if architecture not in cfg['architectures']:
        raise ValueError('Unknown addition architecture')
    layers, repetitions = cfg['architectures'][architecture]
    return LoopConfig(vocab_size=len(data.VOCAB), n_layers=layers, repetitions=repetitions,
                      **cfg['model'])


def new_model(architecture, device='cpu', cfg=None):
    cfg = cfg or data.config()
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    if device == 'cuda':
        torch.cuda.manual_seed_all(cfg['seed'])
    return LoopGPT2RoPE(model_config(architecture, cfg)).to(device)


def optimizer(model, lr=.005):
    # HF's explicit LR mode is deliberate. PyTorch Adafactor uses a relative LR cap.
    return Adafactor(model.parameters(), lr=lr, eps=(1e-30, 1e-3), clip_threshold=1.,
                     decay_rate=-.8, beta1=None, weight_decay=0.,
                     scale_parameter=False, relative_step=False, warmup_init=False)


def learning_rate(update, steps, cfg=None):
    cfg = cfg or data.config()
    if not 1 <= update <= steps:
        raise ValueError('Update outside fixed training schedule')
    warmup = max(1, round(steps * cfg['warmup_fraction']))
    if update <= warmup:
        return cfg['peak_lr'] * update / warmup
    fraction = (update - warmup) / (steps - warmup)
    return cfg['final_lr'] + (cfg['peak_lr'] - cfg['final_lr']) * .5 * (1 + math.cos(math.pi * fraction))


def example_losses(logits, labels, counts):
    losses = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(),
                             ignore_index=-100, reduction='none').view_as(labels)
    return losses.sum(1) / counts


def update(model, opt, groups, lr, microbatch=128, device='cpu'):
    """Accumulate the mean of per-example answer-token NLL, independent of groups."""
    model.train()
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group['lr'] = lr
    count = sum(len(values) for _, values in groups)
    if count < 1:
        raise ValueError('Empty training batch')
    total = torch.zeros((), device=device)
    for _, values in groups:
        for start in range(0, len(values), microbatch):
            x, y, counts = data.batch_tensors(values[start:start + microbatch], device)
            context = torch.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else nullcontext()
            with context:
                loss = example_losses(model(x), y, counts).sum() / count
            loss.backward()
            total += loss.detach()
    if not bool(torch.isfinite(total)):
        raise FloatingPointError('Nonfinite addition loss')
    # Check every gradient, without adding global clipping to Adafactor's own clipping.
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
    opt.step()
    return float(total), float(norm)


def environment(device):
    return dict(python=__import__('sys').version, numpy=np.__version__, torch=str(torch.__version__),
                transformers=transformers.__version__,
                adafactor_sha256=hashlib.sha256(inspect.getsource(Adafactor).encode()).hexdigest(),
                device_type=device, gpu=torch.cuda.get_device_name() if device == 'cuda' else None,
                precision='bf16_compute_fp32_parameters' if device == 'cuda' else 'fp32',
                attention='deterministic_math_sdpa', tf32=False)


def atomic_save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def rng_state():
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    torch.set_rng_state(state['cpu'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def checkpoint(path, model, opt, contract, counters):
    atomic_save(path, dict(model=model.state_dict(), optimizer=opt.state_dict(),
                          contract=contract, counters=counters, rng=rng_state()))


@torch.no_grad()
def generate(model, values, device='cpu'):
    """Free-running greedy generation. Gold answers never enter model inputs."""
    model.eval()
    x = torch.as_tensor(data.prompt_tokens(values), device=device)
    finished = torch.zeros(len(values), dtype=torch.bool, device=device)
    outputs = []
    for _ in range(6):  # At most five answer digits plus EOS.
        token = model(x)[:, -1].argmax(-1)
        token = torch.where(finished, data.EOS, token)
        outputs.append(token.cpu().tolist())
        finished |= token == data.EOS
        x = torch.cat((x, token[:, None]), dim=1)
        if bool(finished.all()):
            break
    return [list(row) for row in zip(*outputs)]


def evaluate(model, rows, output, step, architecture, contract, device='cpu'):
    output = Path(output)
    summary_path = output.with_suffix('.json')
    if output.exists() and summary_path.exists():
        saved = json.loads(summary_path.read_text())
        if saved['step'] != step or saved['contract'] != contract or saved['predictions_sha256'] != data.digest(output):
            raise ValueError('Existing evaluation does not match this state/contract')
        return saved
    start = time.monotonic()
    results = []
    summary = {}
    for n in sorted({row['n'] for row in rows}):
        group = [row for row in rows if row['n'] == n]
        nll_sum = 0.
        for offset in range(0, len(group), 64):
            batch = group[offset:offset + 64]
            values = np.array([row['operands'] for row in batch], dtype=np.int64)
            with torch.no_grad():
                x, y, counts = data.batch_tensors(values, device)
                nll_sum += float(example_losses(model(x), y, counts).sum())
            outputs = generate(model, values, device)
            for row, tokens in zip(batch, outputs):
                results.append(dict(row, **data.score(tokens, row['answer'])))
        selected = results[-len(group):]
        summary[str(n)] = dict(examples=len(group), correct=sum(r['correct'] for r in selected),
                               eos=sum(r['eos'] for r in selected), mean_example_nll=nll_sum / len(group))
        summary[str(n)]['accuracy'] = summary[str(n)]['correct'] / len(group)
    tmp = output.with_suffix(output.suffix + '.tmp')
    tmp.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in results))
    tmp.replace(output)
    report = dict(architecture=architecture, step=step, contract=contract, by_length=summary,
                  predictions_sha256=data.digest(output), seconds=time.monotonic() - start,
                  biography_data_used=False, reserved_biography_test_evaluated=False)
    data.write_json(summary_path, report)
    print(json.dumps(dict(event='evaluation', architecture=architecture, step=step, by_length=summary)), flush=True)
    return report


def identical(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(identical(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(identical(x, y) for x, y in zip(a, b))
    return a == b


def preflight():
    verify_manifest()
    configure('cuda')
    cfg, stream = data.config(), data.Stream()
    RUNS.mkdir(parents=True, exist_ok=True)
    report = dict(status='running', started_utc=utc(), source_sha256=fingerprints(),
                  manifest_sha256=data.digest(MANIFEST), environment=environment('cuda'), arms={})
    # No validation accuracy is used to choose budgets or change hyperparameters.
    for architecture in cfg['architectures']:
        model = new_model(architecture, 'cuda')
        opt = optimizer(model)
        for step in (1, 2):
            groups, _ = stream.batch(step, 32)
            update(model, opt, groups, learning_rate(step, 200000), 16, 'cuda')
        state = dict(model=copy.deepcopy(model.state_dict()), optimizer=copy.deepcopy(opt.state_dict()), rng=rng_state())
        for step in (3, 4):
            groups, _ = stream.batch(step, 32)
            update(model, opt, groups, learning_rate(step, 200000), 16, 'cuda')
        expected = dict(model=copy.deepcopy(model.state_dict()), optimizer=copy.deepcopy(opt.state_dict()), rng=rng_state())
        temp_path = RUNS / (architecture + '_resume_probe.pt')
        atomic_save(temp_path, state)
        del model, opt, state
        torch.cuda.empty_cache()
        saved = torch.load(temp_path, map_location='cpu', weights_only=False)
        model = new_model(architecture, 'cuda')
        opt = optimizer(model)
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        restore_rng(saved['rng'])
        del saved
        for step in (3, 4):
            groups, _ = stream.batch(step, 32)
            update(model, opt, groups, learning_rate(step, 200000), 16, 'cuda')
        actual = dict(model=model.state_dict(), optimizer=opt.state_dict(), rng=rng_state())
        if not identical(expected, actual):
            raise ValueError('GPU checkpoint resume was not bitwise exact: ' + architecture)
        del expected, actual
        temp_path.unlink()
        # Fresh model: benchmark uses exactly the research batch/sequence/microbatch shapes.
        del model, opt
        torch.cuda.empty_cache()
        model = new_model(architecture, 'cuda')
        opt = optimizer(model)
        seconds, losses = [], []
        torch.cuda.reset_peak_memory_stats()
        total = cfg['benchmark_warmup_updates'] + cfg['benchmark_updates']
        for step in range(1, total + 1):
            torch.cuda.synchronize()
            start = time.monotonic()
            groups, _ = stream.batch(step)
            loss, norm = update(model, opt, groups, learning_rate(step, 200000),
                                cfg['microbatch_size'], 'cuda')
            torch.cuda.synchronize()
            if step > cfg['benchmark_warmup_updates']:
                seconds.append(time.monotonic() - start)
                losses.append(loss)
        worst_block = max(statistics.mean(seconds[i:i + 5]) for i in range(0, len(seconds), 5))
        # Generation path is separately exercised; these development probes are not a result.
        probes = data.validation()[:4]
        generated = generate(model, np.array([r['operands'] for r in probes]), 'cuda')
        counts = architecture_counts(model.config)
        if counts['total'] != sum(p.numel() for p in model.parameters()):
            raise ValueError('Parameter accounting disagreement')
        report['arms'][architecture] = dict(counts=counts, model_config=asdict(model.config),
            exact_resume=True, measured_updates=len(seconds), mean_seconds_per_update=statistics.mean(seconds),
            conservative_seconds_per_update=worst_block, raw_seconds=seconds, losses=losses,
            peak_memory_bytes=torch.cuda.max_memory_allocated(), generation_probe_outputs=generated)
        data.write_json(RUNS / 'preflight_partial.json', report)
        print(json.dumps(dict(event='benchmark', architecture=architecture, **report['arms'][architecture])), flush=True)
        del model, opt
        torch.cuda.empty_cache()
    report.update(status='passed', completed_utc=utc())
    data.write_json(PREFLIGHT, report)


def train(architecture, device='cuda', resume=False):
    verify_manifest()
    cfg = data.config()
    plan = json.loads(PLAN.read_text())
    if plan['source_sha256'] != fingerprints() or plan['preflight_sha256'] != data.digest(PREFLIGHT):
        raise ValueError('Training execution plan identity changed')
    steps = plan['updates']
    if steps not in cfg['candidate_updates']:
        raise ValueError('Unapproved update budget')
    configure(device)
    root = RUNS / architecture
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract = dict(version=cfg['version'], architecture=architecture, steps=steps,
            config_sha256=data.digest(data.CONFIG), source_sha256=fingerprints(),
            plan_sha256=data.digest(PLAN), manifest_sha256=data.digest(MANIFEST),
            model_config=asdict(model_config(architecture)), runtime=environment(device))
        path = root / 'last.pt'
        if (root / 'complete.json').exists():
            saved = json.loads((root / 'complete.json').read_text())
            if saved['contract'] != contract or saved['checkpoint_sha256'] != data.digest(path):
                raise ValueError('Completed run identity differs')
            print('Already complete: ' + architecture, flush=True)
            return
        model, stream = new_model(architecture, device), data.Stream()
        opt = optimizer(model)
        counters = dict(updates=0)
        if path.exists():
            if not resume:
                raise ValueError('Existing checkpoint: pass --resume explicitly')
            state = torch.load(path, map_location='cpu', weights_only=False)
            if state['contract'] != contract:
                raise ValueError('Resume contract mismatch')
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            restore_rng(state['rng'])
            counters = state['counters']
            del state
        elif any(p.name != 'lock' for p in root.iterdir()):
            raise ValueError('Nonempty run root lacks a recoverable checkpoint')
        data.write_json(root / 'contract.json', contract)
        rows = data.validation()
        milestones = sorted(set([0, 1000, 10000, steps // 2, steps]))
        metrics = root / 'metrics.jsonl'
        if metrics.exists():
            old = [json.loads(line) for line in metrics.read_text().splitlines()]
            metrics.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in old
                                       if row['update'] <= counters['updates']))
        if counters['updates'] == 0:
            checkpoint(path, model, opt, contract, counters)
        if counters['updates'] in milestones:
            evaluate(model, rows, root / f'validation_{counters["updates"]:06d}.jsonl',
                     counters['updates'], architecture, contract, device)
        block_start = time.monotonic()
        block_loss, block_grad, block_count = 0., 0., 0
        for step in range(counters['updates'] + 1, steps + 1):
            groups, batch_hash = stream.batch(step)
            lr = learning_rate(step, steps)
            loss, norm = update(model, opt, groups, lr, cfg['microbatch_size'], device)
            counters = data.advance_counters(counters, groups, batch_hash, step)
            block_loss += loss
            block_grad += norm
            block_count += 1
            if step % cfg['log_interval'] == 0 or step == steps:
                row = dict(update=step, mean_example_nll=block_loss / block_count,
                           mean_gradient_norm=block_grad / block_count, lr=lr,
                           seconds_per_update=(time.monotonic() - block_start) / block_count,
                           counters=counters)
                with metrics.open('a') as handle:
                    handle.write(json.dumps(row, sort_keys=True) + '\n')
                print(json.dumps(dict(event='training', architecture=architecture, **row)), flush=True)
                block_loss, block_grad, block_count = 0., 0., 0
                block_start = time.monotonic()
            if step % cfg['checkpoint_interval'] == 0 or step in milestones:
                checkpoint(path, model, opt, contract, counters)
            if step in milestones:
                shutil.copy2(path, root / f'step_{step:06d}.pt')
                evaluate(model, rows, root / f'validation_{step:06d}.jsonl', step, architecture, contract, device)
                block_start = time.monotonic()
        final = json.loads((root / f'validation_{steps:06d}.json').read_text())
        data.write_json(root / 'complete.json', dict(status='completed', completed_utc=utc(),
            contract=contract, counters=counters, checkpoint_sha256=data.digest(path),
            final_validation=final, slurm_job_id=os.environ.get('SLURM_JOB_ID'),
            biography_data_used=False, reserved_biography_test_evaluated=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--architecture', choices=tuple(data.config()['architectures']))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.preflight:
        if args.architecture or args.resume:
            parser.error('Preflight is separate from training')
        preflight()
    elif args.architecture:
        train(args.architecture, resume=args.resume)
    else:
        parser.error('Choose --preflight or --architecture')


if __name__ == '__main__':
    main()
