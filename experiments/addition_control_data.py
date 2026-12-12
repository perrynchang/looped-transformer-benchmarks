"""Online, reproducible addition data, independent of all biography data.

Digits are individual tokens. Operand count is sampled independently per example.
Validation input tuples are explicitly excluded from the online training stream.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

PLUS, EQUALS, BOS, EOS, PAD = 10, 11, 12, 13, 14
VOCAB = [str(i) for i in range(10)] + ['+', '=', '<bos>', '<eos>', '<pad>']
ROOT = Path('data/generated/addition_control_20261107')
CONFIG = Path('configs/addition_control.json')


def config():
    return json.loads(CONFIG.read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def key(operands):
    return np.asarray(operands, dtype='<u2').tobytes()


def strings(operands):
    values = [int(x) for x in operands]
    if not values or any(x < 0 or x > 999 for x in values):
        raise ValueError('Operands must be integers in [0,999]')
    return '+'.join(f'{x:03d}' for x in values) + '=', str(sum(values))


def prompt_tokens(operands):
    values = np.asarray(operands)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError('Expected nonempty [examples, operands] matrix')
    if not np.issubdtype(values.dtype, np.integer) or np.any((values < 0) | (values > 999)):
        raise ValueError('Operands must be integers in [0,999]')
    batch, n = values.shape
    out = np.full((batch, 4 * n + 1), PLUS, dtype=np.int64)
    out[:, 0] = BOS
    digits = (values[..., None] // np.array([100, 10, 1])) % 10
    out[:, 1:].reshape(batch, n, 4)[:, :, :3] = digits
    out[:, -1] = EQUALS
    return out


def batch_tensors(operands, device='cpu'):
    """Right-padded teacher forcing; only answer digits and EOS have labels."""
    prompts = prompt_tokens(operands)
    answers = [str(int(row.sum())) for row in np.asarray(operands, dtype=np.int64)]
    p = prompts.shape[1]
    full = np.full((len(answers), p + max(map(len, answers)) + 1), PAD, dtype=np.int64)
    full[:, :p] = prompts
    for i, answer in enumerate(answers):
        full[i, p:p + len(answer)] = [int(x) for x in answer]
        full[i, p + len(answer)] = EOS
    x = torch.as_tensor(full[:, :-1].copy(), device=device)
    y = torch.as_tensor(full[:, 1:].copy(), device=device)
    y[:, :p - 1] = -100
    y[y == PAD] = -100
    # No key mask is needed: padding is to the right and attention is causal.
    counts = (y != -100).sum(1)
    return x, y, counts


def build_validation():
    cfg = config()
    rows = []
    for n in cfg['evaluation_operands']:
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([cfg['evaluation_seed'], n])))
        seen = set()
        while len(seen) < cfg['evaluation_per_length']:
            operands = rng.integers(0, 1000, size=n, dtype=np.int64)
            k = key(operands)
            if k in seen:
                continue
            seen.add(k)
            prompt, answer = strings(operands)
            rows.append(dict(id=f'n{n:02d}-{len(seen)-1:04d}', n=n,
                             operands=operands.tolist(), prompt=prompt, answer=answer))
    ROOT.mkdir(parents=True, exist_ok=True)
    payload = ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows)
    path = ROOT / 'validation.jsonl'
    if path.exists() and path.read_text() != payload:
        raise ValueError('Refusing to overwrite different validation data')
    if not path.exists():
        path.write_text(payload)
    manifest = dict(version=cfg['version'], examples=len(rows),
                    per_length=cfg['evaluation_per_length'], lengths=cfg['evaluation_operands'],
                    config_sha256=digest(CONFIG), validation_sha256=digest(path), vocabulary=VOCAB,
                    task='sum uniformly sampled zero-padded three-digit operands',
                    split='development validation; explicitly excluded from training',
                    biography_data_used=False, reserved_biography_test_evaluated=False)
    target = ROOT / 'manifest.json'
    if target.exists() and json.loads(target.read_text()) != manifest:
        raise ValueError('Existing data manifest differs')
    write_json(target, manifest)
    return manifest


def validation():
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    path = ROOT / 'validation.jsonl'
    if manifest['validation_sha256'] != digest(path) or manifest['config_sha256'] != digest(CONFIG):
        raise ValueError('Addition validation/config identity changed')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != manifest['examples']:
        raise ValueError('Wrong validation count')
    for row in rows:
        if (row['prompt'], row['answer']) != strings(row['operands']) or row['n'] != len(row['operands']):
            raise ValueError('Incorrect validation label')
    return rows


class Stream:
    """Stateless batch generation permits independent exact update replay."""
    def __init__(self, cfg=None, rows=None):
        self.cfg = cfg or config()
        self.reserved = {}
        for row in validation() if rows is None else rows:
            self.reserved.setdefault(row['n'], set()).add(key(row['operands']))

    def batch(self, update, size=None):
        if type(update) is not int or update < 1:
            raise ValueError('Updates start at one')
        size = self.cfg['batch_size'] if size is None else size
        if type(size) is not int or size < 1:
            raise ValueError('Positive integer batch required')
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.cfg['data_seed'], update])))
        ns = rng.choice(self.cfg['train_operands'], size=size)
        groups = []
        hasher = hashlib.sha256(np.asarray(ns, dtype='<u2').tobytes())
        for n in self.cfg['train_operands']:
            count = int((ns == n).sum())
            if not count:
                continue
            values = rng.integers(0, 1000, size=(count, n), dtype=np.int64)
            reserved = self.reserved.get(n, set())
            for i in range(count):
                while key(values[i]) in reserved:
                    values[i] = rng.integers(0, 1000, size=n, dtype=np.int64)
            hasher.update(np.asarray([n, count], dtype='<u8').tobytes())
            hasher.update(values.astype('<u2').tobytes())
            groups.append((n, values))
        return groups, hasher.hexdigest()


def advance_counters(counters, groups, batch_hash, update):
    out = dict(counters)
    out['examples_per_length'] = dict(counters.get('examples_per_length', {}))
    for n, values in groups:
        count = len(values)
        targets = sum(len(str(int(x))) + 1 for x in values.sum(1))
        out['examples'] = out.get('examples', 0) + count
        out['target_tokens'] = out.get('target_tokens', 0) + targets
        # x contains prompt + answer excluding the terminal EOS.
        out['input_tokens'] = out.get('input_tokens', 0) + count * (4 * n) + targets
        out['examples_per_length'][str(n)] = out['examples_per_length'].get(str(n), 0) + count
    previous = counters.get('chain', '0' * 64)
    out['chain'] = hashlib.sha256(bytes.fromhex(previous) + update.to_bytes(8, 'little') +
                                  bytes.fromhex(batch_hash)).hexdigest()
    out['updates'] = update
    return out


def score(tokens, answer):
    """Strict canonical decimal answer with EOS; no gold-dependent parsing."""
    ids = [int(x) for x in tokens]
    ended = EOS in ids
    body = ids[:ids.index(EOS)] if ended else ids
    valid = bool(body) and all(0 <= x <= 9 for x in body)
    text = ''.join(str(x) for x in body) if valid else None
    return dict(generated_tokens=ids, generated_text=text, eos=ended,
                correct=ended and valid and text == answer)
