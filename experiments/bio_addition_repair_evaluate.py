"""Fixed-prompt fact-first BIO addition and unchanged factual/BIO probes."""
from collections import Counter, defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import re
import time

import torch

TASK_CAP = 32
QA_CAP = 32
BATCH = 16
CONDITIONS = ('stored', 'supplied_true', 'supplied_override')
LENGTHS = (1, 2, 4, 8)
METRICS = ('correct', 'numeric_correct', 'date_correct', 'year_correct',
           'joint_correct', 'year_joint_correct', 'operation_consistent', 'format_valid')
PATTERN = re.compile(r'^Birth date: ([A-Za-z]+ [0-9]{1,2}, [0-9]{4})\.[ \t]*\nAnswer: ([0-9 ]+)$', re.I)


def normalize(text):
    return text.strip().removesuffix('.').rstrip().casefold()


def parse_response(text):
    """Parse one date and one numeric answer; never accept prose or alternatives."""
    value = text.strip()
    match = PATTERN.fullmatch(value)
    if match is None:
        return None
    date_text, number_text = match.groups()
    try:
        date = datetime.strptime(date_text, '%B %d, %Y').date()
    except ValueError:
        return None
    digits = number_text.replace(' ', '')
    if re.fullmatch(r'[1-9][0-9]{3}', digits) is None:
        return None
    canonical_date = f'{date.strftime("%B")} {date.day}, {date.year}'
    canonical_number = ' '.join(digits)
    return dict(date=canonical_date, year=date.year, number=int(digits), digits=digits,
                strict_format=value == f'Birth date: {canonical_date}.\nAnswer: {canonical_number}')


def score_task(row, text, finish):
    parsed = parse_response(text)
    usable = parsed is not None and finish == 'eos'
    numeric = bool(usable and parsed['number'] == row['sum'])
    date_correct = bool(usable and normalize(parsed['date']) == normalize(row['birth_date']))
    year_correct = bool(usable and parsed['year'] == row['year'])
    strict = bool(usable and parsed['strict_format'])
    return dict(correct=numeric and strict, numeric_correct=numeric, date_correct=date_correct,
                year_correct=year_correct, joint_correct=numeric and date_correct,
                year_joint_correct=numeric and year_correct,
                operation_consistent=bool(usable and parsed['number'] == parsed['year'] + sum(row['offsets'])),
                format_valid=strict, parsed_year=None if parsed is None else parsed['year'],
                parsed_sum=None if parsed is None else parsed['number'])


def summarize_task(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[f'{row["condition"]}:{row["n"]}'].append(row)
    result = {}
    for name, group in sorted(groups.items()):
        result[name] = dict(examples=len(group), **{metric: sum(r[metric] for r in group) for metric in METRICS},
                            **{metric+'_accuracy': sum(r[metric] for r in group)/len(group) for metric in METRICS},
                            finishes=dict(sorted(Counter(r['finish_reason'] for r in group).items())))
    return result


def summarize_references(rows, mode):
    groups = defaultdict(list)
    for row in rows:
        if mode == 'qa':
            groups['overall'].append(row)
            groups[row['attribute']].append(row)
        else:
            groups[row['partition']+':'+row['condition']].append(row)
    return {name: dict(examples=len(group), correct=sum(r['correct'] for r in group),
                       accuracy=sum(r['correct'] for r in group)/len(group),
                       finishes=dict(sorted(Counter(r['finish_reason'] for r in group).items())))
            for name, group in sorted(groups.items())}


def reference_rows(tokenizer, mode):
    from experiments.completion_suite_retention import probes
    _, rows = probes(mode, tokenizer)
    return [r for r in rows if r['partition'] == 'validation'] if mode == 'qa' else rows


def task_rows(partition='validation'):
    from experiments.bio_addition_repair_data import load_rows
    return load_rows(partition)


def qa_rows():
    from experiments.bio_addition_repair_data import load_rows
    return load_rows('qa_validation')


def bio_rows(tokenizer):
    return reference_rows(tokenizer, 'bio')


def evaluate(arch, statepath, outputdir, partition='validation', include_references=True,
             device='cuda', smoke=False, limit=None):
    from experiments.architecture_runtime import configure_runtime
    from experiments.evaluate import greedy_generate
    from experiments.bio_addition_repair_spec import ARCHES, COUNTS, ADAPTER_COUNTS, fingerprints, digest, atomic_json
    from experiments.bio_addition_repair_data import Corpus, load_rows
    from experiments.bio_addition_repair_train import load_model_state
    if arch not in ARCHES or partition not in ('validation', 'calibration'):
        raise ValueError('Unknown evaluation identity')
    if not smoke and (device != 'cuda' or not os.environ.get('SLURM_JOB_ID') or limit is not None):
        raise ValueError('Research generation requires an allocated GPU and full population')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('Invalid smoke limit')
    sources = fingerprints()
    statepath, outputdir = Path(statepath), Path(outputdir)
    checkpoint_hash = digest(statepath)
    identity = dict(architecture=arch, checkpoint_sha256=checkpoint_hash, partition=partition,
                    include_references=include_references, smoke=smoke, limit=limit,
                    source_sha256=sources, test_evaluated=False)
    summarypath = outputdir/'summary.json'
    if summarypath.exists():
        cached = json.loads(summarypath.read_text())
        if cached['status'] != 'complete' or any(cached.get(k) != v for k, v in identity.items()):
            raise ValueError('Completed evaluation identity differs')
        for name, h in cached['prediction_sha256'].items():
            if digest(outputdir/name) != h:
                raise ValueError('Completed predictions changed')
        return cached
    if outputdir.exists() and any(outputdir.iterdir()):
        raise ValueError('Inspect partial evaluation before retrying')
    outputdir.mkdir(parents=True, exist_ok=True)
    runtime = configure_runtime()
    torch.set_num_threads(4)
    model, state = load_model_state(statepath, device=device, research=not smoke)
    if state['contract']['architecture'] != arch or bool(state['contract']['smoke']) != smoke:
        raise ValueError('Checkpoint architecture or scope differs')
    if sum(p.numel() for p in model.parameters()) != COUNTS[arch]:
        raise ValueError('Merged parameter count differs')
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('Evaluation model must use FP32 weights')
    model.eval().requires_grad_(False)
    corpus = Corpus()
    tokenizer = corpus.tokenizer
    task_rows = load_rows(partition)
    if limit is not None:
        task_rows = task_rows[:limit]
    records = corpus.encode(task_rows)
    prepared = []
    for row, (ids, boundary) in zip(task_rows, records):
        ids = list(map(int, ids))
        assert ids[-1] == 50256 and 0 < boundary < len(ids)
        assert len(ids)-boundary <= TASK_CAP
        assert tokenizer.encode(row['prompt']).ids == ids[:boundary]
        prepared.append((row, [50256]+ids[:boundary], ids[boundary:]))
    groups = [('task', prepared)]
    if include_references:
        for mode in ('qa', 'bio'):
            rows = reference_rows(tokenizer, mode)
            if limit is not None:
                rows = rows[:limit]
            groups.append((mode, [(r, r['prompt_ids'], r['target_ids']+([50256] if mode == 'qa' else [])) for r in rows]))
    summaries, hashes, sizes = {}, {}, {}
    start = time.perf_counter()
    for mode, examples in groups:
        scored = []
        temporary = outputdir/(mode+'_predictions.jsonl.partial')
        with temporary.open('x') as stream:
            for offset in range(0, len(examples), BATCH):
                batch = examples[offset:offset+BATCH]
                cap = TASK_CAP if mode == 'task' else QA_CAP if mode == 'qa' else max(len(r[2]) for r in batch)
                assert all(len(prompt)+cap <= 512 and prompt[0] == 50256 for _, prompt, _ in batch)
                generated = greedy_generate(model, [prompt for _, prompt, _ in batch], 50256, cap, device)
                if len(generated) != len(batch):
                    raise ValueError('Generation batch is incomplete')
                for (source, _, target), prediction in zip(batch, generated):
                    ids, finish = prediction['ids'], prediction['finish_reason']
                    text = tokenizer.decode(ids[:-1] if finish == 'eos' else ids, skip_special_tokens=False)
                    row = {k: v for k, v in source.items() if k not in ('prompt_ids', 'target_ids')}
                    row.update(generated_ids=ids, generated_text=text, finish_reason=finish,
                               generation_cap=cap, target_tokens=len(target))
                    if mode == 'task':
                        row.update(score_task(source, text, finish))
                    else:
                        row['correct'] = (finish == 'eos' and normalize(text) == normalize(source['answer'])
                                          if mode == 'qa' else ids[:len(target)] == target)
                    scored.append(row)
                    stream.write(json.dumps(row, sort_keys=True, allow_nan=False)+'\n')
        destination = outputdir/(mode+'_predictions.jsonl')
        temporary.rename(destination)
        summaries[mode] = summarize_task(scored) if mode == 'task' else summarize_references(scored, mode)
        hashes[destination.name] = digest(destination)
        sizes[mode] = len(scored)
        print(json.dumps(dict(evaluated=arch, step=state['step'], partition=partition, mode=mode, examples=len(scored))), flush=True)
    assert digest(statepath) == checkpoint_hash and fingerprints() == sources
    result = dict(status='complete', **identity, checkpoint_path=str(statepath), step=state['step'],
                  model_config=state['model_config'], parameter_count=COUNTS[arch], adapter_parameter_count=ADAPTER_COUNTS[arch],
                  batch_size=BATCH, task_generation_cap=TASK_CAP, qa_generation_cap=QA_CAP,
                  initial_eos=True, generation_precision='float32', runtime=runtime,
                  execution=dict(job_id=os.environ.get('SLURM_JOB_ID'), torch=str(torch.__version__),
                                 gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None),
                  prediction_sha256=hashes, examples=sizes, summary=summaries, seconds=time.perf_counter()-start,
                  initial_task_scope='Unadapted output-format diagnostic' if state['step'] == 0 else None,
                  bio_scope='Historical gold-length prefix agreement, not a capacity estimate')
    atomic_json(summarypath, result)
    return result
