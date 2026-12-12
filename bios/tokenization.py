"""Offline GPT-2 tokenization with record boundaries and completion-only masks."""
import json
import shutil
import struct
import tempfile
from collections import Counter
from pathlib import Path

from .dataset import dump_json, read_jsonl, sha256


def find_tokenizer():
    cache = Path.home() / '.cache/huggingface/hub'
    candidates = sorted(cache.glob('models--*gpt2/snapshots/*/tokenizer.json'))
    if candidates:
        return candidates[0]
    bundled = Path(__file__).resolve().parents[1] / 'data/generated/tokenized_pilot/tokenizer.json'
    if bundled.is_file():
        return bundled
    raise ValueError('Supply --tokenizer-file pointing to the standard GPT-2 tokenizer.json')


def encode_record(tokenizer, prompt, completion=None):
    text = prompt if completion is None else prompt + completion
    encoded = tokenizer.encode(text, add_special_tokens=False)
    if tokenizer.decode(encoded.ids, skip_special_tokens=False) != text:
        raise ValueError('Tokenizer round-trip failed')
    start = 0
    if completion is not None:
        prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
        start = len(prefix)
        if encoded.ids[:start] != prefix or start == len(encoded.ids):
            raise ValueError('Prompt/completion boundary is not an exact token boundary')
    eos = tokenizer.token_to_id('<|endoftext|>')
    return encoded.ids + [eos], start, encoded.offsets


def token_span(offsets, span):
    indices = [i for i, (a, b) in enumerate(offsets) if b > span[0] and a < span[1]]
    if not indices:
        raise ValueError('Character span has no tokens')
    return [indices[0], indices[-1] + 1]


def lengths(values):
    ordered = sorted(values)
    return {'min': ordered[0], 'mean': sum(values)/len(values),
            'p50': ordered[(len(values)-1)//2],
            'p95': ordered[int((len(values)-1)*.95)], 'max': ordered[-1]}


def build_tokenized(bio_source, manipulation_source, output, tokenizer_file=None):
    from tokenizers import Tokenizer, __version__ as tokenizer_version
    from .validate import validate_dataset
    from .manipulation_validate import validate_manipulation
    bio_source, manipulation_source, output = map(Path, (bio_source, manipulation_source, output))
    if output.exists():
        raise ValueError(f'Output already exists: {output}')
    validate_dataset(bio_source)
    validate_manipulation(manipulation_source)
    if sha256(bio_source / "manifest.json") != sha256(manipulation_source / "source_manifest.json"):
        raise ValueError("Manipulation data does not derive from this BIO dataset")
    tokenizer_file = Path(tokenizer_file) if tokenizer_file else find_tokenizer()
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    if tokenizer.get_vocab_size() != 50257 or tokenizer.token_to_id('<|endoftext|>') != 50256:
        raise ValueError('Expected standard GPT-2 vocabulary and EOS ID')
    tokenizer.no_padding()
    tokenizer.no_truncation()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + '.tmp-', dir=output.parent))
    try:
        tokenizer.save(str(stage / 'tokenizer.json'))
        groups = [('biographies', bio_source / 'biographies.jsonl', None)]
        for split in ('train', 'validation', 'test'):
            groups.append((f'qa_{split}', bio_source / f'qa_{split}.jsonl', 'qa'))
            for family in ('classification', 'comparison'):
                for fmt in ('direct', 'cot'):
                    groups.append((f'{family}_{split}_{fmt}', manipulation_source / f'{family}_{split}.jsonl', fmt))
        reports = {}
        vocabularies = {}
        for name, source, fmt in groups:
            sizes, prompt_sizes, completion_sizes = [], [], []
            vocab = Counter()
            offset = 0
            with (stage / f'{name}.tokens.bin').open('wb') as tokens, (stage / f'{name}.offsets.bin').open('wb') as boundaries, (stage / f'{name}.loss_start.bin').open('wb') as masks, (stage / f'{name}.spans.jsonl').open('w') as spans:
                boundaries.write(struct.pack('<Q', 0))
                for row in read_jsonl(source):
                    target = row if fmt == 'qa' else row.get(fmt) if fmt else None
                    ids, start, offsets = encode_record(tokenizer, target['prompt'] if target else row['text'], target['completion'] if target else None)
                    tokens.write(struct.pack('<' + 'H'*len(ids), *ids))
                    offset += len(ids)
                    boundaries.write(struct.pack('<Q', offset))
                    masks.write(struct.pack('<I', start))
                    sizes.append(len(ids)); vocab.update(ids)
                    if target:
                        prompt_sizes.append(start); completion_sizes.append(len(ids)-start)
                    else:
                        annotation = {'bio_id': row['bio_id'], 'name_token_spans': [token_span(offsets, s) for s in row['name_spans']], 'values': [{'attribute': s['attribute'], 'token_span': token_span(offsets, s['value_span'])} for s in row['sentences']]}
                        spans.write(json.dumps(annotation, separators=(',', ':')) + '\n')
            if fmt:
                (stage / f'{name}.spans.jsonl').unlink()
            reports[name] = {'records': len(sizes), 'tokens': offset, 'length_including_eos': lengths(sizes), 'over_512_tokens': sum(n > 512 for n in sizes), 'observed_token_ids': len(vocab), 'source_filename': source.name, 'source_sha256': sha256(source), 'format': fmt}
            if fmt:
                reports[name].update(prompt_length=lengths(prompt_sizes), completion_length_including_eos=lengths(completion_sizes))
            vocabularies[name] = set(vocab)
            print(f'{name}: {len(sizes):,} records, {offset:,} tokens, max {max(sizes)}', flush=True)
        train_vocab = set().union(*(v for name, v in vocabularies.items() if name == 'biographies' or '_train' in name))
        report = {'schema_version': 1, 'tokenizer': 'GPT-2', 'tokenizers_version': tokenizer_version, 'vocab_size': 50257, 'eos_id': 50256, 'token_dtype': 'little-endian uint16', 'offset_dtype': 'little-endian uint64', 'loss_start_dtype': 'little-endian uint32', 'truncation': False, 'round_trip_checked_every_record': True, 'train_observed_token_ids': len(train_vocab), 'groups': reports, 'eval_ids_absent_from_training': {name: sorted(v-train_vocab) for name,v in vocabularies.items() if '_validation' in name or '_test' in name}, 'source_manifests': {'bio': sha256(bio_source / 'manifest.json'), 'manipulation': sha256(manipulation_source / 'manifest.json')}}
        dump_json(stage / 'report.json', report)
        dump_json(stage / 'manifest.json', {'schema_version': 1, 'files': {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size} for p in sorted(stage.iterdir())}, 'code_sha256': sha256(Path(__file__))})
        stage.rename(output)
        return {'output': str(output), 'groups': len(groups), 'records': sum(r['records'] for r in reports.values()), 'tokens': sum(r['tokens'] for r in reports.values())}
    except BaseException:
        shutil.rmtree(stage)
        raise


def read_tokenized_record(root, group, index):
    """Return (token IDs, first supervised token index) without loading the corpus."""
    root = Path(root)
    report = json.loads((root / 'report.json').read_text())
    if group not in report['groups'] or not 0 <= index < report['groups'][group]['records']:
        raise IndexError((group, index))
    with (root / f'{group}.offsets.bin').open('rb') as handle:
        handle.seek(index * 8)
        begin, end = struct.unpack('<QQ', handle.read(16))
    with (root / f'{group}.tokens.bin').open('rb') as handle:
        handle.seek(begin * 2)
        ids = list(struct.unpack('<'+'H'*(end-begin), handle.read((end-begin)*2)))
    with (root / f'{group}.loss_start.bin').open('rb') as handle:
        handle.seek(index * 4)
        start = struct.unpack('<I', handle.read(4))[0]
    return ids, start
