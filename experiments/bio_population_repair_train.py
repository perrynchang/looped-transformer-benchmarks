"""Full-population BIO addition using the fixed lexical-row repair recipe."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from experiments.architecture_runtime import configure_runtime
from experiments.bio_addition_repair_train import (
    STREAMS, KL_COEFFICIENTS, collate, collate_records, example_losses, kl_sum,
    make_streams, reconcile_log, state_digest)
from experiments.bio_token_repair_model import (
    TokenRepairAdapter, from_parent_state, assert_trainability, protected_state,
    protected_digest, internal_state)

BACKBONE_COUNT = 29946240
INTERNAL_COUNT = 1179648
LEXICAL_COUNT = 768


def parameter_counts(arm):
    if arm != 'trainable_rows':
        raise ValueError('Only the fixed trainable-row population arm is allowed')
    lexical = LEXICAL_COUNT
    return dict(backbone=BACKBONE_COUNT, internal=INTERNAL_COUNT,
                lexical_trainable=lexical, trainable=INTERNAL_COUNT+lexical,
                allocated_lexical=LEXICAL_COUNT, total=BACKBONE_COUNT+INTERNAL_COUNT+LEXICAL_COUNT)


def load_parent():
    from experiments.bio_population_repair_spec import parent_path, PARENT_SHA256, digest
    from experiments.bio_addition_repair_train import validate_state as validate_parent
    path = parent_path()
    if digest(path) != PARENT_SHA256:
        raise ValueError('Wrong failed-pilot parent checkpoint')
    parent = torch.load(path, map_location='cpu', weights_only=False)
    validate_parent(parent, 'vanilla_6_w384', research=True)
    if parent['step'] != 100000:
        raise ValueError('Wrong parent training step')
    return parent


def make_model(arm, device='cpu', parent=None):
    if arm != 'trainable_rows':
        raise ValueError('Only the fixed trainable-row population arm is allowed')
    return from_parent_state(load_parent() if parent is None else parent, arm, device)


# The immutable short-study objective is reused with an explicit new-schedule
# rate. Its old 2,000-step scheduler is never invoked by this wrapper.
from experiments.bio_token_repair_train import make_optimizer, update as _token_update


def update(model, teacher, optimizer, streams, device='cuda', microbatch=8, step=1,
           rate=None):
    from experiments.bio_population_repair_spec import learning_rate
    expected = learning_rate(step)
    if rate is not None and rate != expected:
        raise ValueError('Explicit rate differs from the fixed population schedule')
    return _token_update(model, teacher, optimizer, streams, device=device,
                         microbatch=microbatch, step=step, rate=expected)


def expected_model_config():
    from experiments.matched_mixed_model import research_config
    return research_config('vanilla_6_w384').__dict__


def validate_state(state, arm, research=True, verify_tensors=True):
    from experiments.bio_population_repair_spec import (
        ARMS, STEPS, SPECIAL_IDS, INPUTS, PARENT_SHA256, contract, learning_rate)
    c = state['contract']
    if arm not in ARMS or state['phase'] != 'bio_population_repair' or c['arm'] != arm:
        raise ValueError('Wrong checkpoint arm/phase')
    if c != contract(arm, c['microbatch'], c['smoke'], c['runtime']):
        raise ValueError('Changed checkpoint contract')
    if state['model_config'] != expected_model_config():
        raise ValueError('Changed model configuration')
    if (state['input_sha256'] != c['input_manifest_sha256']
            or state['source_sha256'].get(str(INPUTS)) != state['input_sha256']
            or state['parent_checkpoint_sha256'] != PARENT_SHA256):
        raise ValueError('Changed checkpoint/source/parent identity')
    if research and (c['smoke'] or c['runtime']['device'] != 'cuda'):
        raise ValueError('Smoke/CPU checkpoint is not research')
    step = state['step']
    if type(step) is not int or not 0 <= step <= STEPS:
        raise ValueError('Invalid checkpoint step')
    if len(bytes.fromhex(state['sample_chain'])) != 32:
        raise ValueError('Invalid sample hash chain')
    if sum(v['examples'] for v in state['counters'].values()) != step*168:
        raise ValueError('Invalid checkpoint example counts')
    if state['parameter_counts'] != parameter_counts(arm):
        raise ValueError('Parameter counts differ')
    if state['teacher_tensor_sha256'] != state['base_tensor_sha256']:
        raise ValueError('Teacher is not the original frozen BIO base')
    if verify_tensors:
        values = state['model']
        if values['row_ids'].dtype != torch.int64 or values['row_ids'].tolist() != list(SPECIAL_IDS):
            raise ValueError('Wrong selected vocabulary rows')
        if values['row_delta'].shape != (2, state['model_config']['d_model']):
            raise ValueError('Wrong lexical delta shape')
        if step == 0 and bool(values['row_delta'].count_nonzero()):
            raise ValueError('Frozen/initial lexical rows changed')
        if protected_digest(values) != state['base_tensor_sha256']:
            raise ValueError('Original backbone changed')
        if step == 0:
            parent_values = {k: v for k, v in values.items() if k not in ('row_delta', 'row_ids')}
            if state_digest(parent_values) != state['parent_model_tensor_sha256']:
                raise ValueError('Initial internal model differs from failed parent')
        expected = {}
        for name, value in protected_state(values).items():
            if name.endswith(('attn.qkv.weight', 'attn.proj.weight', 'mlp.0.weight', 'mlp.2.weight')):
                prefix = 'base.'+name.removesuffix('.weight')+'.delta.'
                expected[prefix+'a'] = (value.shape[0], 32)
                expected[prefix+'b'] = (32, value.shape[1])
        actual_internal = internal_state(values)
        if (set(expected) != set(actual_internal)
                or any(tuple(actual_internal[k].shape) != shape for k, shape in expected.items())
                or sum(v.numel() for v in actual_internal.values()) != INTERNAL_COUNT):
            raise ValueError('Changed internal adapter structure')
        if any(v.dtype != torch.float32 or not bool(torch.isfinite(v).all())
               for k, v in values.items() if k != 'row_ids'):
            raise ValueError('Invalid model tensor dtype/value')
        optimizer = state['optimizer']
        if len(optimizer['param_groups']) != 1:
            raise ValueError('Changed optimizer groups')
        group = optimizer['param_groups'][0]
        trainables = {k: v for k, v in values.items() if '.delta.' in k
                      or (k == 'row_delta' and arm == 'trainable_rows')}
        if (tuple(group['betas']) != (.9, .95) or group['eps'] != 1e-6
                or group['weight_decay'] != .01 or len(group['params']) != len(trainables)):
            raise ValueError('Changed optimizer settings/parameters')
        if step == 0:
            if optimizer['state']:
                raise ValueError('Initial optimizer is not fresh')
        else:
            if group['lr'] != learning_rate(step) or set(optimizer['state']) != set(group['params']):
                raise ValueError('Optimizer states/learning rate differ')
            for parameter_id, parameter in zip(group['params'], trainables.values()):
                moment = optimizer['state'][parameter_id]
                if moment['step'].ndim != 0 or float(moment['step']) != step:
                    raise ValueError('Optimizer resumed an old step')
                for key in ('exp_avg', 'exp_avg_sq'):
                    if (moment[key].shape != parameter.shape or moment[key].dtype != torch.float32
                            or not bool(torch.isfinite(moment[key]).all())):
                        raise ValueError('Invalid optimizer moment')
                if bool((moment['exp_avg_sq'] < 0).any()):
                    raise ValueError('Negative optimizer second moment')
    return c


def inspect_state(state_or_path, arm=None, research=True):
    state = torch.load(state_or_path, map_location='cpu', weights_only=False) if isinstance(state_or_path, (str, Path)) else state_or_path
    arm = arm or state['contract']['arm']
    validate_state(state, arm, research)
    return dict(step=state['step'], arm=arm, parameter_counts=state['parameter_counts'],
                protected_sha256=protected_digest(state['model']),
                teacher_tensor_sha256=state['teacher_tensor_sha256'],
                parent_checkpoint_sha256=state['parent_checkpoint_sha256'],
                parent_model_tensor_sha256=state['parent_model_tensor_sha256'],
                lexical_row_norms=state['model']['row_delta'].norm(dim=1).tolist(),
                counters=state['counters'], sample_chain=state['sample_chain'],
                source_sha256=state['source_sha256'], input_sha256=state['input_sha256'])


def load_model_state(checkpoint, device='cuda', research=True):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    arm = state['contract']['arm']
    validate_state(state, arm, research)
    parent = load_parent()
    if (state_digest(parent['model']) != state['parent_model_tensor_sha256']
            or parent['base_tensor_sha256'] != state['base_tensor_sha256']):
        raise ValueError('Loaded parent differs from checkpoint provenance')
    model = make_model(arm, device, parent)
    model.load_state_dict(state['model'], strict=True)
    assert_trainability(model)
    merged = model.merged()
    del model, parent
    return merged, state


def run(arm, output, stop_at=10000, resume=False, smoke=False, device='cuda', microbatch=8):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(arm, output, stop_at, resume, smoke, device, microbatch)


def _run(arm, output, stop_at, resume, smoke, device, microbatch):
    from experiments.bio_population_repair_spec import (
        ARMS, STEPS, STOPS, INPUTS, DATA, PARENT_SHA256, contract, digest,
        fingerprints, atomic_json, atomic_save, load_teacher)
    from experiments.bio_population_repair_data import Corpus, batch_digest, batch_statistics, add_counts
    if (arm not in ARMS or type(stop_at) is not int or not 0 <= stop_at <= STEPS
            or microbatch != 8 or (not smoke and device != 'cuda')):
        raise ValueError('Invalid training configuration')
    if not resume and any(p.name != 'run.lock' for p in output.iterdir()):
        raise ValueError('Use a fresh output or explicit resume')
    runtime = configure_runtime()
    torch.set_num_threads(4)
    runtime.update(device=device, torch=str(torch.__version__), numpy=str(np.__version__))
    if device == 'cuda' and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise ValueError('BF16 GPU required')
    sources = fingerprints()
    input_sha = digest(INPUTS)
    c = contract(arm, microbatch, smoke, runtime)
    data = Corpus()
    report = json.loads((DATA/'report.json').read_text())
    for sampled_update, expected_hash in report['sample_batches'].items():
        if batch_digest(*data.batch(int(sampled_update))) != expected_hash:
            raise ValueError('Cross-platform fixed-pool batch differs')
    parent = load_parent()
    parent_model_sha = state_digest(parent['model'])
    teacher = load_teacher(device)
    teacher_sha = state_digest(teacher.state_dict())
    if teacher_sha != parent['base_tensor_sha256']:
        raise ValueError('Teacher is not the original BIO model')
    random.seed(101)
    np.random.seed(101)
    torch.manual_seed(101)
    model = make_model(arm, device, parent)
    base_sha = protected_digest(model)
    counts = parameter_counts(arm)
    actual = assert_trainability(model, teacher)
    if (base_sha != teacher_sha or actual['internal'] != INTERNAL_COUNT
            or actual['trainable'] != counts['trainable']
            or sum(p.numel() for p in model.parameters()) != counts['total']):
        raise ValueError('Model parameter/protected state mismatch')
    del parent
    # Restart from the original failed parent; neither short-study weights nor moments are used.
    optimizer = make_optimizer(model)
    step, chain, counters = 0, bytes(32), {}
    checkpoint, logpath = output/'checkpoint.pt', output/'metrics.jsonl'
    if resume:
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        validate_state(state, arm, research=not smoke)
        if (state['contract'] != c or state['source_sha256'] != sources
                or state['input_sha256'] != input_sha or state['step'] > stop_at
                or state['teacher_tensor_sha256'] != teacher_sha
                or state['parent_model_tensor_sha256'] != parent_model_sha):
            raise ValueError('Resume identity/budget differs')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        step, chain, counters = state['step'], bytes.fromhex(state['sample_chain']), state['counters']
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'].cpu())
        if device == 'cuda':
            torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
        reconcile_log(logpath, step, chain.hex(), counters)
        del state
    identity = dict(contract=c, model_config=model.config.__dict__, parameter_counts=counts,
                    source_sha256=sources, input_sha256=input_sha,
                    parent_checkpoint_sha256=PARENT_SHA256, parent_model_tensor_sha256=parent_model_sha,
                    teacher_tensor_sha256=teacher_sha, base_tensor_sha256=base_sha)
    atomic_json(output/'run.json', identity)

    def save(snapshot=False):
        assert_trainability(model, teacher)
        if protected_digest(model) != base_sha or state_digest(teacher.state_dict()) != teacher_sha:
            raise ValueError('Teacher or original base changed')
        state = dict(phase='bio_population_repair', step=step, **identity,
                     model=model.state_dict(), optimizer=optimizer.state_dict(),
                     sample_chain=chain.hex(), counters=counters,
                     python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                     torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if device == 'cuda' else None)
        atomic_save(checkpoint, state)
        if snapshot:
            atomic_save(output/f'checkpoint_step{step}.pt', state)

    if not resume:
        save(snapshot=True)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    initial_step, started = step, time.perf_counter()
    with logpath.open('a') as log:
        for u in range(step+1, stop_at+1):
            if device == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            rows, records = data.batch(u)
            result = update(model, teacher, optimizer, make_streams(rows, records, research=True),
                            device, microbatch, u)
            increments = batch_statistics(rows, records)
            add_counts(counters, increments)
            batch_sha = batch_digest(rows, records)
            chain = hashlib.sha256(chain+bytes.fromhex(batch_sha)).digest()
            if device == 'cuda':
                torch.cuda.synchronize()
            step = u
            record = dict(step=u, **result, batch_sha256=batch_sha, sample_chain=chain.hex(),
                          increments=increments, counters=counters,
                          lexical_row_norms=model.row_delta.detach().norm(dim=1).cpu().tolist(),
                          seconds=time.perf_counter()-start,
                          peak_cuda_bytes=torch.cuda.max_memory_allocated() if device == 'cuda' else 0)
            log.write(json.dumps(record, allow_nan=False)+'\n')
            log.flush()
            if u == 1 or u % 100 == 0 or u == stop_at:
                print(json.dumps({k: record[k] for k in ('step', 'loss', 'stream_ce', 'stream_kl', 'lexical_row_norms', 'seconds')}), flush=True)
            if u % 100 == 0 or u in STOPS or u == stop_at:
                save(snapshot=u in STOPS or u == stop_at)
    if step == initial_step:
        save(snapshot=True)
    atomic_json(output/f'segment_{initial_step}_{step}.json', dict(
        start_step=initial_step, stop_step=step, updates=step-initial_step,
        seconds=time.perf_counter()-started, checkpoint_sha256=digest(checkpoint),
        source_sha256=sources, input_sha256=input_sha,
        protected_sha256=protected_digest(model), teacher_tensor_sha256=teacher_sha))
    return checkpoint


def train(args):
    return run(args.arm, args.output, args.stop_at, args.resume, args.smoke, args.device, args.microbatch)


def parser():
    from experiments.bio_population_repair_spec import ARMS, STEPS
    p = argparse.ArgumentParser()
    p.add_argument('--arm', choices=ARMS, default='trainable_rows')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stop-at', type=int, default=STEPS)
    p.add_argument('--microbatch', type=int, choices=(8,), default=8)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke', action='store_true')
    return p


if __name__ == '__main__':
    train(parser().parse_args())
