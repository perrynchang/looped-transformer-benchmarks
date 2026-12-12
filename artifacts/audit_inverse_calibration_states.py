"""Independent CPU inspection of downloaded actual calibration/optimizer states."""
import gc
import hashlib
import json
import math
from pathlib import Path
import tarfile
import numpy as np
import torch

from audit_inverse_calibration import JOB, PREFIX, ROOT, read, rows, sha


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def main():
    torch.set_num_threads(4)
    archive = Path('artifacts/inverse_calibration_states_' + JOB + '.tar.gz')
    expected = archive.with_suffix(archive.suffix + '.sha256').read_text().split()[0]
    assert sha(archive) == expected
    complete = read(ROOT / 'complete.json')
    directory = Path('artifacts/inverse_calibration_states_' + JOB)
    selected = [PREFIX + '/preflight/' + k + '/checkpoint.pt' for k in ('continuous', 'resumed')]
    selected += [PREFIX + '/' + mode + '/training/checkpoint.pt' for mode in ('fit128', 'holdout32') if complete[mode] is not None]
    if not directory.exists():
        directory.mkdir()
        with tarfile.open(archive) as tar:
            members = tar.getmembers()
            assert len(members) == len(selected) and {m.name for m in members} == set(selected)
            for member in members:
                assert member.isfile() and 0 < member.size < 500_000_000
                target = directory / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, target.open('wb') as out:
                    while block := source.read(8 * 1024 * 1024):
                        out.write(block)
    for p in selected:
        assert sha(directory / p) == complete['checkpoint_sha256'][p]
    a, b = [torch.load(directory / p, map_location='cpu', weights_only=False, mmap=True) for p in selected[:2]]
    assert a['step'] == b['step'] == 12 and equal(a, b)
    assert (ROOT / 'preflight/continuous/metrics.jsonl').read_bytes() == (ROOT / 'preflight/resumed/metrics.jsonl').read_bytes()
    del a, b; gc.collect()
    initial_path = Path('artifacts/scaled_mixed_archive08_step37384.pt')
    assert sha(initial_path) == '3aeea485aa910ca510c6715117972e0dccec03ee132be271f07686aef0b6f679'
    initial = torch.load(initial_path, map_location='cpu', weights_only=False, mmap=True)['model']
    results = {}
    for mode in ('fit128', 'holdout32'):
        if complete[mode] is None:
            continue
        path = directory / PREFIX / mode / 'training/checkpoint.pt'
        state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        assert state['phase'] == 'inverse_fit_calibration' and state['step'] == 2000
        c = state['contract']
        assert c['mode'] == mode and not c['smoke'] and not c['test_evaluated']
        assert c['implementation_sha256'] == complete['implementation_sha256']
        checked, adapters = set(), {}
        for key, value in state['model'].items():
            assert torch.isfinite(value).all()
            old = key.removeprefix('base.').replace('.qkv.base.', '.qkv.')
            if key.startswith('base.') and old in initial:
                assert torch.equal(value, initial[old]), key
                checked.add(old)
            else:
                assert key.endswith(('.a', '.b')), key
                adapters[key] = value
        assert checked == set(initial) and len(adapters) == 26
        assert sum(t.numel() for t in adapters.values()) == 1694240
        assert torch.count_nonzero(adapters['embedding.a']) > 0
        optimizer = state['optimizer']
        assert len(optimizer['state']) == 26
        group = optimizer['param_groups'][0]
        assert len(group['params']) == 26 and group['betas'] == (.9, .95) and group['eps'] == 1e-6 and group['weight_decay'] == .01
        logs = rows(ROOT / mode / 'training/metrics.jsonl')
        assert state['counters'] == logs[-1]['counters'] and state['chains'] == logs[-1]['chains']
        assert abs(group['lr'] - logs[-1]['learning_rate']) <= 4 * math.ulp(group['lr'])
        for p, tensor in zip(group['params'], adapters.values()):
            moment = optimizer['state'][p]
            assert float(moment['step']) == 2000
            assert moment['exp_avg'].shape == moment['exp_avg_sq'].shape == tensor.shape
            assert torch.isfinite(moment['exp_avg']).all() and torch.isfinite(moment['exp_avg_sq']).all()
            assert (moment['exp_avg_sq'] >= 0).all()
        exposures = {}
        for kind, seed in dict(qa=4971, record=4973, rehearsal=4919).items():
            s = state['samplers'][kind]
            count = 96 if mode == 'holdout32' and kind == 'qa' else (30000 if kind == 'rehearsal' else 128)
            rng = np.random.default_rng(seed)
            orders = [rng.permutation(count) for _ in range(math.ceil(64000 / count))]
            indices = np.concatenate(orders)[:64000]
            expected_sampler = dict(count=count, seed=seed, order=orders[-1].tolist(), cursor=64000 % count or count,
                                    epochs_started=len(orders), consumed=64000, rng=rng.bit_generator.state)
            assert s == expected_sampler
            assert state['exposures'][kind].tolist() == np.bincount(indices, minlength=count).tolist()
            chain = bytes(32)
            for batch in indices.reshape(2000, 32):
                chain = hashlib.sha256(chain + batch.astype('<i8').tobytes()).digest()
            assert state['chains'][kind] == chain.hex()
            exposures[kind] = dict(records=count, examples=64000, chain_sha256=chain.hex())
        results[mode] = dict(status='passed', frozen_base_tensors=len(checked), frozen_base_exact=True,
                             trainable_parameters=1694240, adapter_tensors=26, optimizer_states=26,
                             step=2000, checkpoint_sha256=sha(path), sampling=exposures)
        del state, adapters, optimizer; gc.collect()
    result = dict(status='passed', job_id=JOB, execution='local CPU; no inference or training',
                  archive_sha256=expected, preflight_exact_actual_state_resume=True,
                  checkpoint_files_verified=len(selected), final_states=results, test_evaluated=False)
    Path('docs/inverse_calibration_state_audit.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
