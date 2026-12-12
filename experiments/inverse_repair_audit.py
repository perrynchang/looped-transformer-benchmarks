"""Independent streaming verification of actual inverse-repair states and outputs."""
from pathlib import Path
import hashlib
import json
import math
import tarfile
import numpy as np
import torch
from experiments.completion_suite_spec import initial_path, INITIAL, digest
from experiments.inverse_confirmation_data import rows
from experiments.inverse_repair_data import bio_rows
from experiments.month_retention_data import QAReplayRecords
from experiments.inverse_calibration_data import tokenizer


def read(p): return json.loads(Path(p).read_text())
def lines(p): return [json.loads(x) for x in Path(p).read_text().splitlines()]


class Replay:
    """Independent reference permutation stream, with sequential epoch crossings."""
    def __init__(self, count, seed):
        self.count, self.seed = count, seed
        self.rng = np.random.default_rng(seed)
        self.order = np.empty(0, dtype=np.int64)
        self.cursor = self.epochs = self.consumed = 0

    def take(self, n):
        result = []
        for _ in range(n):
            if self.cursor == len(self.order):
                self.order = self.rng.permutation(self.count)
                self.cursor = 0
                self.epochs += 1
            result.append(self.order[self.cursor])
            self.cursor += 1
            self.consumed += 1
        return np.array(result, dtype='<i8')

    def state(self):
        return dict(count=self.count, seed=self.seed, order=self.order.tolist(), cursor=self.cursor,
                    epochs_started=self.epochs, consumed=self.consumed, rng=self.rng.bit_generator.state)


def inspect_state(path):
    path = Path(path)
    state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    c, step = state['contract'], state['step']
    assert state['phase'] == c['phase'] == 'inverse_repair'
    assert c['adapter']['embedding'] == 'frozen_tied' and c['adapter']['rank'] == 32
    assert c['steps'] == (256 if c['smoke'] else 300000)
    assert c['record_only_steps'] == (6 if c['smoke'] else 100000)
    assert 0 < step <= c['steps'] and c['seed'] == 101 and not c['test_evaluated']
    source = initial_path(c['architecture'])
    assert digest(source) == INITIAL[c['architecture']][1]
    original = torch.load(source, map_location='cpu', weights_only=False, mmap=True)['model']
    h = hashlib.sha256()
    for name, tensor in sorted(original.items()):
        t = tensor.detach().contiguous()
        h.update(json.dumps([name, str(t.dtype), list(t.shape)]).encode())
        h.update(t.numpy().tobytes())
    assert h.hexdigest() == state['teacher_tensor_sha256']
    protected, adapters = set(), {}
    for name, value in state['model'].items():
        assert torch.isfinite(value).all()
        if '.delta.' in name:
            assert name.endswith(('.delta.a', '.delta.b'))
            adapters[name] = value
        else:
            key = name.removeprefix('base.').replace('.base.', '.')
            assert key in original and torch.equal(value, original[key]), name
            protected.add(key)
    assert protected == set(original)
    layers = 12 if c['architecture'] == 'vanilla_12_w384' else 6
    assert len(adapters) == layers * 8 and sum(v.numel() for v in adapters.values()) == layers * 196608
    opt = state['optimizer']
    group = opt['param_groups'][0]
    assert len(opt['state']) == len(group['params']) == len(adapters)
    assert group['betas'] == (.9, .95) and group['eps'] == 1e-6 and group['weight_decay'] == .01
    for key, tensor in zip(group['params'], adapters.values()):
        moment = opt['state'][key]
        assert float(moment['step']) == step
        assert moment['exp_avg'].shape == moment['exp_avg_sq'].shape == tensor.shape
        assert torch.isfinite(moment['exp_avg']).all() and torch.isfinite(moment['exp_avg_sq']).all()
        assert (moment['exp_avg_sq'] >= 0).all()
    data = rows()
    dim = lambda r: (len(r['input_ids']) - 1 + len(r['target_ids']), len(r['target_ids']))
    rehearsal = QAReplayRecords()
    sizes = dict(record=np.array([dim(r['record']) for r in data]),
                 qa=np.array([dim(r['qa']) for r in data if r['partition'] == 'train']),
                 rehearsal=np.array([(len(ids), len(ids) - start) for ids, start in rehearsal.records]),
                 bio=np.array([(len(r['ids']), len(r['ids'])) for r in bio_rows()]))
    variants = np.array([[dim(v)[0] for v in r['record_pool']] for r in data])
    seeds = dict(record=4973, qa=4971, rehearsal=4919, bio=4987)
    batches = dict(record=32, qa=32, rehearsal=32, bio=8)
    references = {k: Replay(len(v), seeds[k]) for k, v in sizes.items()}
    exposure = {k: np.zeros(len(v), dtype=np.int64) for k, v in sizes.items()}
    chains = {k: bytes(32) for k in sizes}
    counters = {k: dict(examples=0, supervised_tokens=0, input_tokens=0, padded_input_tokens=0) for k in sizes}
    variant_counts = np.zeros((6000, 6), dtype=np.int64)
    seen_steps = 0
    with path.with_name('metrics.jsonl').open() as log:
        for line in log:
            row = json.loads(line)
            seen_steps += 1
            assert row['step'] == seen_steps
            rate = .00001 + .5 * (.0001 - .00001) * (1 + math.cos(math.pi * (seen_steps - 1) / c['steps']))
            assert abs(row['learning_rate'] - rate) <= 4 * math.ulp(rate)
            assert math.isfinite(row['grad_norm']) and row['grad_norm'] >= 0
            active = [k for k in seeds if k != 'qa' or seen_steps > c['record_only_steps']]
            assert set(row['increments']) == set(active)
            assert set(row['losses']) == set(active) | {'rehearsal_kl', 'bio_kl'}
            assert all(math.isfinite(v) and v >= (-1e-6 if k.endswith('_kl') else 0)
                       for k, v in row['losses'].items())
            for kind in active:
                ids = references[kind].take(batches[kind])
                lengths = sizes[kind][ids, 0]
                if kind == 'record':
                    chosen = []
                    for index in ids:
                        variant = int(exposure[kind][index] % 6)
                        exposure[kind][index] += 1
                        chosen.append(variant)
                        variant_counts[index, variant] += 1
                    assert chosen == row['record_variants']
                    lengths = variants[ids, chosen]
                else:
                    np.add.at(exposure[kind], ids, 1)
                inc = dict(examples=len(ids), supervised_tokens=int(sizes[kind][ids, 1].sum()),
                           input_tokens=int(lengths.sum()), padded_input_tokens=int(lengths.max()) * len(ids))
                assert row['increments'][kind] == inc
                counters[kind] = {k: counters[kind][k] + v for k, v in inc.items()}
                chains[kind] = hashlib.sha256(chains[kind] + ids.tobytes()).digest()
            assert row['counters'] == counters and row['chains'] == {k: v.hex() for k, v in chains.items()}
            assert row['kl_positions'] == dict(rehearsal=row['increments']['rehearsal']['supervised_tokens'],
                                                bio=row['increments']['bio']['input_tokens'])
    assert seen_steps == step
    assert abs(group['lr'] - rate) <= 4 * math.ulp(rate)
    for kind in seeds:
        assert state['samplers'][kind] == references[kind].state()
        assert state['exposures'][kind].tolist() == exposure[kind].tolist()
    assert state['counters'] == counters and state['chains'] == {k: v.hex() for k, v in chains.items()}
    assert state['record_variant_exposures'].tolist() == variant_counts.tolist()
    return dict(status='passed', step=step, frozen_base_tensors=len(protected), embedding_exact=True,
                teacher_original_exact=True, optimizer_states=len(adapters),
                streams={k: dict(records=len(sizes[k]), examples=int(exposure[k].sum()),
                                exposure_min=int(exposure[k].min()), exposure_max=int(exposure[k].max())) for k in seeds},
                record_format_exposure_min=int(variant_counts.min()),
                record_format_exposure_max=int(variant_counts.max()), checkpoint_sha256=digest(path))


def audit_run(root):
    root = Path(root)
    complete = read(root / 'complete.json')
    assert complete['status'] == 'completed' and not complete['test_evaluated']
    for name, value in complete['implementation_sha256'].items(): assert digest(name) == value, name
    for name, value in complete['checkpoint_sha256'].items(): assert digest(name) == value, name
    state_result = inspect_state(root / 'training/checkpoint.pt')
    from tests.test_month_retention import equal_nested
    a = torch.load(root / 'preflight/continuous/checkpoint.pt', map_location='cpu', weights_only=False, mmap=True)
    b = torch.load(root / 'preflight/resumed/checkpoint.pt', map_location='cpu', weights_only=False, mmap=True)
    assert equal_nested(a, b) and a['step'] == 256
    assert (root / 'preflight/continuous/metrics.jsonl').read_bytes() == (root / 'preflight/resumed/metrics.jsonl').read_bytes()
    del a, b
    data = rows()
    probe = [r for r in data if r['partition'] == 'validation' or r['training_probe']]
    tok = tokenizer()
    arch = complete['architecture']
    ref = read('docs/completion_suite_inputs.json')['pretraining_references'][arch]
    assert digest(ref['archive']) == ref['archive_sha256']
    with tarfile.open(ref['archive']) as archive:
        old = [json.loads(line) for line in archive.extractfile(
            ref['root'] + '/qa_step37384/predictions.jsonl').read().splitlines()]
    native = {(r['person_id'], r['attribute']): r for r in old if r['partition'] == 'validation'}
    assert len(native) == 6000
    outcomes, total = {}, 0
    stats = lambda g: dict(examples=len(g), correct=sum(r['correct'] for r in g), accuracy=sum(r['correct'] for r in g) / len(g))
    for step in (0, 100000, 200000, 300000):
        path = root / f'eval_step{step}/predictions.jsonl'
        summary = read(path.with_name('summary.json'))
        assert digest(path) == summary['predictions_sha256']
        assert summary['checkpoint_sha256'] == digest(root / f'training/checkpoint_step{step}.pt')
        actual = lines(path)
        total += len(actual)
        expected = {'qa': data if step == 300000 else probe, 'record': data if step == 300000 else probe,
                    'augmented_record': [(r, v) for r in probe for v in r['variants']], 'factual_qa': native}
        assert {r['kind'] for r in actual} == set(expected)
        for row in actual:
            ids = row['generated_ids']
            assert 1 <= len(ids) <= 32 and all(type(i) is int and 0 <= i < 50257 for i in ids)
            assert (row['finish_reason'] == 'eos') == (ids[-1] == 50256) and 50256 not in ids[:-1]
            assert row['finish_reason'] in ('eos', 'token_limit')
            text = tok.decode(ids[:-1] if ids[-1] == 50256 else ids, skip_special_tokens=False)
            normalize = lambda s: (s.strip()[:-1].rstrip() if s.strip().endswith('.') else s.strip()).casefold()
            assert row['generated_text'] == text and row['correct'] == (ids[-1] == 50256 and normalize(text) == normalize(row['answer']))
        groups = {}
        for kind, population in expected.items():
            group = [r for r in actual if r['kind'] == kind]
            assert len(group) == len(population)
            if kind == 'factual_qa':
                assert {(r['person_id'], r['attribute']) for r in group} == set(native)
                for row in group:
                    old = native[(row['person_id'], row['attribute'])]
                    for key in ('prompt', 'answer'): assert row[key] == old[key]
                    if step == 0:
                        for key in ('generated_ids', 'generated_text', 'finish_reason', 'correct'): assert row[key] == old[key]
            else:
                for row, item in zip(group, population):
                    person, fmt = item if kind == 'augmented_record' else (item, item[kind])
                    for key in ('person_id', 'partition'): assert row[key] == person[key]
                    for key in ('prompt', 'answer'): assert row[key] == fmt[key]
                    if kind == 'augmented_record': assert row['variant'] == fmt['variant']
            groups[kind] = stats(group)
            if kind in ('qa', 'record'):
                for part in ('train', 'validation'):
                    groups[kind + '_' + part] = stats([r for r in group if r['partition'] == part])
            if kind == 'augmented_record':
                for v in range(5): groups['augmented_variant' + str(v)] = stats([r for r in group if r['variant'] == v])
        assert groups == summary['summary'] == complete['outcomes'][str(step)]['summary']
        outcomes[str(step)] = groups
    assert total == 68656
    final, initial = outcomes['300000'], outcomes['0']
    gates = dict(training_qa=final['qa_train']['correct'] >= 4950,
                 validation_qa=final['qa_validation']['correct'] >= 969,
                 validation_canonical_record=final['record_validation']['correct'] >= 993,
                 factual_retention=final['factual_qa']['correct'] >= initial['factual_qa']['correct'] - 300)
    assert gates == complete['gates'] and all(gates.values()) == complete['control_passed']
    return dict(status='passed', architecture=arch, training_job_id=complete['job_id'],
                predictions_rescored=total, actual_state_audit=state_result, actual_preflight_exact_resume=True,
                source_files_verified=len(complete['implementation_sha256']), gates=gates,
                control_passed=all(gates.values()), outcomes=outcomes, test_evaluated=False,
                limitation='Exploratory repair; one seed; development validation; no causal attribution among recipe changes.')
