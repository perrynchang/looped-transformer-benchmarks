"""Frozen-base BIO addition repair with globally normalized rehearsal losses.

The four streams have equal weight. Task/QA CE averages examples after averaging
each example's target tokens; BIO CE and both teacher KLs average target tokens.
Microbatches divide by full-stream denominators, never their own padded size.
"""
import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from bios.inverse_adapter import InverseAdapter, original_key
from experiments.architecture_runtime import configure_runtime

STREAMS = ('stored', 'supplied', 'qa', 'bio')
KL_COEFFICIENTS = {'qa': 8., 'bio': 4.}
EXPECTED_BATCHES = {'stored': 64, 'supplied': 64, 'qa': 32, 'bio': 8}
ADAPTER_COUNTS = {'vanilla_6_w384': 1179648, 'loop_6x2_w384': 1179648,
                  'vanilla_12_w384': 2359296}


def state_digest(values):
    """Hash actual named tensors, including aliases, independently of torch.save."""
    h = hashlib.sha256()
    for name, value in sorted(values.items()):
        if not isinstance(value, torch.Tensor):
            raise ValueError('Expected tensor state')
        h.update(json.dumps([name, str(value.dtype), list(value.shape)],
                            separators=(',', ':')).encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def protected_state(values):
    """Unwrap the adapter state into the original, entirely protected backbone."""
    out = {}
    for name, value in values.items():
        if '.delta.' in name:
            if not name.endswith(('.delta.a', '.delta.b')):
                raise ValueError('Unknown adapter tensor')
            continue
        key = original_key(name)
        if key in out:
            raise ValueError('Duplicate protected tensor')
        out[key] = value
    return out


def protected_digest(model_or_state):
    values = model_or_state.state_dict() if hasattr(model_or_state, 'state_dict') else model_or_state
    return state_digest(protected_state(values))


def assert_trainability(model, teacher=None, expected=None):
    count = 0
    for name, parameter in model.named_parameters():
        intended = name.endswith(('.delta.a', '.delta.b'))
        if parameter.requires_grad != intended:
            raise ValueError('Unexpected trainability: ' + name)
        if intended:
            count += parameter.numel()
        elif parameter.grad is not None:
            raise ValueError('Protected parameter received a gradient: ' + name)
    if not count or (expected is not None and count != expected):
        raise ValueError('Adapter parameter count differs')
    if model.base.wte.weight is not model.base.lm_head.weight:
        raise ValueError('Input/output embeddings are no longer tied')
    if teacher is not None:
        if teacher.training or any(p.requires_grad or p.grad is not None for p in teacher.parameters()):
            raise ValueError('Teacher is not immutable/evaluation-only')
    return count


def collate_records(records, eos_id=50256, context_length=512, device='cpu'):
    """Prepend initial EOS, retaining BIO's first-token target at loss_start=0."""
    if not records:
        raise ValueError('Empty batch')
    for ids, start in records:
        if (not ids or len(ids) > context_length or ids[-1] != eos_id
                or not isinstance(start, (int, np.integer)) or not 0 <= start < len(ids)
                or any(not 0 <= int(t) <= eos_id for t in ids)
                or eos_id in ids[:-1]):
            raise ValueError('Invalid token record')
    width = max(len(ids) for ids, _ in records)
    x = torch.full((len(records), width), eos_id, dtype=torch.long, device=device)
    y = torch.full_like(x, -100)
    mask = torch.zeros_like(x, dtype=torch.bool)
    for i, (ids, start) in enumerate(records):
        length = len(ids)
        x[i, :length] = torch.tensor([eos_id] + list(ids[:-1]), device=device)
        y[i, start:length] = torch.tensor(ids[start:], device=device)
        mask[i, :length] = True
    return x, y, mask


def collate(records, device='cpu'):
    """Research tokenizer/context convenience wrapper for workflow preflights."""
    return collate_records(records, 50256, 512, device)


def example_losses(logits, targets):
    losses = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(),
                             ignore_index=-100, reduction='none').reshape(targets.shape)
    counts = (targets != -100).sum(1)
    if bool((counts == 0).any()):
        raise ValueError('Example has no target tokens')
    return losses.sum(1) / counts


def kl_sum(student_logits, teacher_logits, mask, chunk=128):
    """Full-vocabulary KL(teacher||student), summed over protected positions."""
    if student_logits.shape != teacher_logits.shape or mask.shape != student_logits.shape[:2]:
        raise ValueError('KL shapes differ')
    student = student_logits[mask]
    teacher = teacher_logits[mask]
    if not len(student):
        raise ValueError('No KL positions')
    total = student.new_zeros((), dtype=torch.float32)
    for begin in range(0, len(student), chunk):
        t = F.log_softmax(teacher[begin:begin + chunk].float(), dim=-1)
        s = F.log_softmax(student[begin:begin + chunk].float(), dim=-1)
        total = total + (t.exp() * (t - s)).sum()
    return total


def make_streams(rows, records, research=False):
    if len(rows) != len(records):
        raise ValueError('Rows/records differ')
    streams = {k: [] for k in STREAMS}
    for row, record in zip(rows, records):
        condition = row['condition']
        kind = 'supplied' if condition in ('supplied_true', 'supplied_override') else condition
        if kind not in streams:
            raise ValueError('Unknown training condition: ' + condition)
        streams[kind].append(record)
    if any(not records for records in streams.values()):
        raise ValueError('All four streams are required')
    if research:
        if {k: len(v) for k, v in streams.items()} != EXPECTED_BATCHES:
            raise ValueError('Changed stream batch sizes')
        if any(sum(r['condition'] == c for r in rows) != 32
               for c in ('supplied_true', 'supplied_override')):
            raise ValueError('Changed supplied true/override split')
    return streams


def make_optimizer(model):
    assert_trainability(model)
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=1e-4, betas=(.9, .95), eps=1e-6, weight_decay=.01)


def update(model, teacher, optimizer, streams, device='cuda', microbatch=8,
           step=1, rate=None):
    """Apply one logical update; return normalized losses and clipping metadata."""
    from experiments.bio_addition_repair_spec import learning_rate
    if set(streams) != set(STREAMS) or any(not v for v in streams.values()):
        raise ValueError('Exactly four nonempty streams are required')
    if not isinstance(microbatch, int) or microbatch < 1:
        raise ValueError('Invalid microbatch')
    assert_trainability(model, teacher)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    rate = learning_rate(step) if rate is None else rate
    if not 0 < rate <= 1e-4:
        raise ValueError('Invalid learning rate')
    for group in optimizer.param_groups:
        group['lr'] = rate
    ce_values, kl_values, positions = {}, {}, {}
    eos_id, context = model.config.vocab_size - 1, model.config.context_length
    for kind in STREAMS:
        records = streams[kind]
        token_count = sum(len(ids) - start for ids, start in records)
        if token_count <= 0:
            raise ValueError('Unsupervised stream')
        positions[kind] = token_count
        order = sorted(range(len(records)), key=lambda i: (len(records[i][0]), i))
        ce_total = 0.
        kl_total = 0.
        for begin in range(0, len(order), microbatch):
            selected = [records[i] for i in order[begin:begin + microbatch]]
            x, y, mask = collate_records(selected, eos_id, context, device)
            amp = torch.autocast('cuda', dtype=torch.bfloat16) if str(device).startswith('cuda') else nullcontext()
            with amp:
                logits = model(x, mask)
            if kind == 'bio':
                ce = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(),
                                     ignore_index=-100, reduction='sum') / token_count
            else:
                ce = example_losses(logits, y).sum() / len(records)
            loss = ce
            ce_total += float(ce.detach())
            if kind in KL_COEFFICIENTS:
                amp = torch.autocast('cuda', dtype=torch.bfloat16) if str(device).startswith('cuda') else nullcontext()
                with torch.no_grad(), amp:
                    teacher_logits = teacher(x, mask)
                protected = y != -100
                kl = kl_sum(logits, teacher_logits, protected) / token_count
                if not torch.isfinite(kl) or float(kl.detach()) < -1e-5:
                    raise ValueError('Invalid teacher KL')
                kl_total += float(kl.detach())
                loss = loss + KL_COEFFICIENTS[kind] * kl
                del teacher_logits, kl
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            del logits, loss, ce
        ce_values[kind] = ce_total
        if kind in KL_COEFFICIENTS:
            kl_values[kind] = kl_total
    parameters = [p for p in model.parameters() if p.requires_grad]
    grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True))
    optimizer.step()
    assert_trainability(model, teacher)
    return dict(loss=sum(ce_values.values()) + sum(KL_COEFFICIENTS[k] * v for k, v in kl_values.items()),
                stream_ce=ce_values, stream_kl=kl_values, target_positions=positions,
                grad_norm_before_clip=grad_norm, learning_rate=rate)


def validate_state(state, arch, research=True, verify_tensors=True):
    from experiments.bio_addition_repair_spec import contract, COUNTS, INPUTS
    from experiments.matched_mixed_model import research_config
    c = state['contract']
    if state.get('phase') != 'bio_addition_repair' or c.get('architecture') != arch:
        raise ValueError('Wrong checkpoint identity')
    expected = contract(arch, c['microbatch'], c['smoke'], c['runtime'])
    if c != expected or state['model_config'] != research_config(arch).__dict__:
        raise ValueError('Changed checkpoint contract/configuration')
    if (state['input_sha256'] != c['input_manifest_sha256']
            or state['source_sha256'].get(str(INPUTS)) != state['input_sha256']):
        raise ValueError('Checkpoint input/source identity differs')
    if research and (c['smoke'] or c['runtime']['device'] != 'cuda'):
        raise ValueError('Smoke/CPU state is not research')
    if type(state['step']) is not int or not 0 <= state['step'] <= 100000:
        raise ValueError('Invalid checkpoint step')
    if len(bytes.fromhex(state['sample_chain'])) != 32:
        raise ValueError('Invalid sampling chain')
    if sum(v['examples'] for v in state['counters'].values()) != state['step'] * 168:
        raise ValueError('Invalid example counters')
    if state['parameter_counts'] != dict(backbone=COUNTS[arch], trainable=ADAPTER_COUNTS[arch],
                                        total=COUNTS[arch] + ADAPTER_COUNTS[arch]):
        raise ValueError('Parameter counts differ')
    if state['teacher_tensor_sha256'] != state['base_tensor_sha256']:
        raise ValueError('Teacher and original base differ')
    if verify_tensors:
        if protected_digest(state['model']) != state['base_tensor_sha256']:
            raise ValueError('Frozen backbone changed')
        trainables = {k: v for k, v in state['model'].items() if '.delta.' in k}
        if sum(v.numel() for v in trainables.values()) != ADAPTER_COUNTS[arch]:
            raise ValueError('Adapter state count differs')
        shapes = {}
        for name, value in protected_state(state['model']).items():
            if name.endswith(('attn.qkv.weight', 'attn.proj.weight', 'mlp.0.weight', 'mlp.2.weight')):
                prefix = 'base.' + name.removesuffix('.weight') + '.delta.'
                shapes[prefix + 'a'] = (value.shape[0], 32)
                shapes[prefix + 'b'] = (32, value.shape[1])
        if set(shapes) != set(trainables) or any(tuple(trainables[k].shape) != v for k, v in shapes.items()):
            raise ValueError('Adapter tensor names/shapes differ')
        if state['step'] == 0 and any(bool(v.count_nonzero()) for k, v in trainables.items() if k.endswith('.a')):
            raise ValueError('Initial adapter delta is nonzero')
        if any(v.dtype != torch.float32 or not bool(torch.isfinite(v).all()) for v in state['model'].values()):
            raise ValueError('Invalid checkpoint tensor dtype/value')
        optimizer = state['optimizer']
        if len(optimizer['param_groups']) != 1:
            raise ValueError('Changed optimizer groups')
        group = optimizer['param_groups'][0]
        if (tuple(group['betas']) != (.9, .95) or group['eps'] != 1e-6
                or group['weight_decay'] != .01 or len(group['params']) != len(trainables)):
            raise ValueError('Changed optimizer configuration')
        if state['step'] == 0:
            if optimizer['state']:
                raise ValueError('Initial optimizer has moments')
        else:
            from experiments.bio_addition_repair_spec import learning_rate
            if (group['lr'] != learning_rate(state['step'])
                    or set(optimizer['state']) != set(group['params'])):
                raise ValueError('Optimizer checkpoint step/rate differs')
            for parameter_id, parameter in zip(group['params'], trainables.values()):
                values = optimizer['state'][parameter_id]
                if values['step'].ndim != 0 or float(values['step']) != state['step']:
                    raise ValueError('Optimizer moments use another step')
                for key in ('exp_avg', 'exp_avg_sq'):
                    if (values[key].shape != parameter.shape or values[key].dtype != torch.float32
                            or not bool(torch.isfinite(values[key]).all())):
                        raise ValueError('Invalid optimizer moments')
                if bool((values['exp_avg_sq'] < 0).any()):
                    raise ValueError('Negative optimizer second moments')
    return c


def inspect_state(state_or_path, arch=None, research=True):
    state = torch.load(state_or_path, map_location='cpu', weights_only=False) if isinstance(state_or_path, (str, Path)) else state_or_path
    arch = arch or state['contract']['architecture']
    validate_state(state, arch, research)
    return dict(step=state['step'], architecture=arch, parameter_counts=state['parameter_counts'],
                protected_sha256=protected_digest(state['model']),
                teacher_tensor_sha256=state['teacher_tensor_sha256'],
                sample_chain=state['sample_chain'], counters=state['counters'],
                source_sha256=state['source_sha256'], input_sha256=state['input_sha256'])


def load_model_state(checkpoint, device='cuda', research=True):
    from experiments.bio_addition_repair_spec import load_initial
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    arch = state['contract']['architecture']
    validate_state(state, arch, research)
    base = load_initial(arch, device)
    if state_digest(base.state_dict()) != state['base_tensor_sha256']:
        raise ValueError('Checkpoint original base identity differs')
    adapter = InverseAdapter(base).to(device)
    adapter.load_state_dict(state['model'], strict=True)
    assert_trainability(adapter, expected=ADAPTER_COUNTS[arch])
    merged = adapter.merged().float().eval()
    del adapter, base
    return merged, state


def reconcile_log(path, step, chain, counters):
    """Checkpoint is authoritative, including after a torn last log write."""
    path = Path(path)
    lines = path.read_text().splitlines() if path.exists() else []
    kept = []
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1 and len(kept) >= step:
                break
            raise ValueError('Corrupt committed training log')
        if row['step'] <= step:
            kept.append(row)
    if [r['step'] for r in kept] != list(range(1, step + 1)):
        raise ValueError('Missing or duplicate committed metrics')
    if kept and (kept[-1]['sample_chain'] != chain or kept[-1]['counters'] != counters):
        raise ValueError('Log and checkpoint differ')
    if len(lines) != len(kept):
        backup = path.with_name('metrics.interrupted-' + str(time.time_ns()) + '.jsonl')
        path.rename(backup)
        temp = path.with_suffix('.tmp')
        temp.write_text(''.join(json.dumps(r, allow_nan=False) + '\n' for r in kept))
        temp.replace(path)


def run(architecture, output, stop_at=100000, resume=False, smoke=False,
        device='cuda', microbatch=8):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(architecture, output, stop_at, resume, smoke, device, microbatch)


def _run(arch, output, stop_at, resume, smoke, device, microbatch):
    from experiments.bio_addition_repair_spec import (
        ARCHES, COUNTS, STOPS, INPUTS, DATA, contract, digest, fingerprints, load_initial,
        atomic_json, atomic_save)
    from experiments.bio_addition_repair_data import Corpus, batch_digest, batch_statistics, add_counts
    if (arch not in ARCHES or type(stop_at) is not int or not 0 <= stop_at <= 100000
            or microbatch not in (4, 8, 16) or (not smoke and device != 'cuda')):
        raise ValueError('Invalid research configuration')
    existing = [p for p in output.iterdir() if p.name != 'run.lock']
    if not resume and existing:
        raise ValueError('Use a fresh output or explicit resume')
    runtime = configure_runtime()
    torch.set_num_threads(4)
    runtime.update(device=device, torch=str(torch.__version__), numpy=str(np.__version__))
    if device == 'cuda' and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise ValueError('BF16 GPU required')
    identities = fingerprints()
    input_sha = digest(INPUTS)
    data = Corpus()
    report = json.loads((DATA / 'report.json').read_text())
    for sampled_update, expected_hash in report['sample_batches'].items():
        if batch_digest(*data.batch(int(sampled_update))) != expected_hash:
            raise ValueError('Cross-platform sampling/tokenization differs')
    c = contract(arch, microbatch, smoke, runtime)
    teacher = load_initial(arch, device).eval().requires_grad_(False)
    teacher_sha = state_digest(teacher.state_dict())
    base = load_initial(arch, device)
    base_sha = state_digest(base.state_dict())
    if base_sha != teacher_sha:
        raise ValueError('Different teacher and base initialization')
    random.seed(101)
    np.random.seed(101)
    torch.manual_seed(101)
    model = InverseAdapter(base).to(device)
    count = assert_trainability(model, teacher, ADAPTER_COUNTS[arch])
    counts = dict(backbone=COUNTS[arch], trainable=count, total=COUNTS[arch] + count)
    optimizer = make_optimizer(model)
    step, chain, counters = 0, bytes(32), {}
    checkpoint, logpath = output / 'checkpoint.pt', output / 'metrics.jsonl'
    if resume:
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        validate_state(state, arch, research=not smoke)
        if (state['contract'] != c or state['source_sha256'] != identities
                or state['input_sha256'] != input_sha or state['step'] > stop_at
                or state['teacher_tensor_sha256'] != teacher_sha):
            raise ValueError('Resume identity, budget or immutable inputs differ')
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
    atomic_json(output / 'run.json', dict(contract=c, model_config=model.config.__dict__,
                parameter_counts=counts, source_sha256=identities, input_sha256=input_sha,
                teacher_tensor_sha256=teacher_sha, base_tensor_sha256=base_sha))

    def save(snapshot=False):
        assert_trainability(model, teacher, ADAPTER_COUNTS[arch])
        if protected_digest(model) != base_sha or state_digest(teacher.state_dict()) != teacher_sha:
            raise ValueError('Teacher or protected backbone changed')
        state = dict(phase='bio_addition_repair', contract=c, step=step,
                     model=model.state_dict(), model_config=model.config.__dict__,
                     optimizer=optimizer.state_dict(), parameter_counts=counts,
                     counters=counters, sample_chain=chain.hex(),
                     source_sha256=identities, input_sha256=input_sha,
                     teacher_tensor_sha256=teacher_sha, base_tensor_sha256=base_sha,
                     torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                     numpy_rng=np.random.get_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if device == 'cuda' else None)
        atomic_save(checkpoint, state)
        if snapshot:
            atomic_save(output / ('checkpoint_step' + str(step) + '.pt'), state)

    if not resume:
        save(snapshot=True)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    initial_step = step
    started = time.perf_counter()
    with logpath.open('a') as log:
        for u in range(step + 1, stop_at + 1):
            if device == 'cuda':
                torch.cuda.synchronize()
            begin = time.perf_counter()
            rows, records = data.batch(u)
            streams = make_streams(rows, records, research=True)
            result = update(model, teacher, optimizer, streams, device, microbatch, u)
            increments = batch_statistics(rows, records)
            add_counts(counters, increments)
            batch_sha = batch_digest(rows, records)
            chain = hashlib.sha256(chain + bytes.fromhex(batch_sha)).digest()
            if device == 'cuda':
                torch.cuda.synchronize()
            step = u
            record = dict(step=u, **result, batch_sha256=batch_sha, sample_chain=chain.hex(),
                          increments=increments, counters=counters,
                          seconds=time.perf_counter() - begin,
                          peak_cuda_bytes=torch.cuda.max_memory_allocated() if device == 'cuda' else 0)
            log.write(json.dumps(record, allow_nan=False) + '\n')
            log.flush()
            if u == 1 or u % 100 == 0 or u == stop_at:
                print(json.dumps({k: record[k] for k in ('step', 'loss', 'stream_ce', 'stream_kl', 'seconds')}), flush=True)
            if u % 1000 == 0 or u in STOPS or u == stop_at:
                save(snapshot=u in STOPS or u == stop_at)
    if step == initial_step:
        save(snapshot=True)
    elapsed = time.perf_counter() - started
    atomic_json(output / ('segment_' + str(initial_step) + '_' + str(step) + '.json'),
                dict(start_step=initial_step, stop_step=step, updates=step-initial_step,
                     seconds=elapsed, checkpoint_sha256=digest(checkpoint),
                     source_sha256=identities, input_sha256=input_sha,
                     protected_sha256=protected_digest(model), teacher_tensor_sha256=teacher_sha))
    return checkpoint


def train(args):
    return run(args.architecture, args.output, args.stop_at, args.resume, args.smoke,
               args.device, args.microbatch)


def parser():
    from experiments.bio_addition_repair_spec import ARCHES
    p = argparse.ArgumentParser()
    p.add_argument('--architecture', choices=ARCHES, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stop-at', type=int, default=100000)
    p.add_argument('--microbatch', type=int, choices=(4, 8, 16), default=8)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke', action='store_true')
    return p


if __name__ == '__main__':
    train(parser().parse_args())
