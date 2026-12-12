"""Matched vanilla/loop free generation with unchanged arithmetic scoring.

All fixed milestones use the same calibration, development, QA and BIO probes.
The primary supplied-date comparison is synthesized by the independent audit.
"""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import time

import torch

from experiments.bio_addition_repair_evaluate import (
    score_task as original_score_task, reference_rows, normalize,
    summarize_references, METRICS as ORIGINAL_METRICS,
)

TASK_CAP = QA_CAP = 32
BATCH = 16
TASK_GROUPS = ('calibration', 'validation')
ALL_GROUPS = ('calibration', 'validation', 'qa', 'bio')
METRICS = ORIGINAL_METRICS + ('complete_correct', 'whole_response_exact',
    'free_answer_valid', 'free_answer_numeric_correct', 'zero_digit_correct')


def free_answer(text, finish):
    """Accept one final four-digit answer line, irrespective of the first line."""
    parts = text.strip().split('\n')
    lines = [v for v in parts if re.match(r'^\s*Answer\s*:', v, re.I)]
    match = re.fullmatch(r'\s*Answer: *([0-9 ]+)\s*', parts[-1], re.I)
    digits = match.group(1).replace(' ', '') if match else ''
    if finish != 'eos' or len(lines) != 1 or not re.fullmatch(r'[1-9][0-9]{3}', digits):
        return None
    return digits


def score_task(row, text, finish):
    result = original_score_task(row, text, finish)
    digits = free_answer(text, finish)
    target = str(row['sum'])
    zeros = [i for i, ch in enumerate(target) if ch == '0']
    result.update(
        complete_correct=bool(result['correct'] and result['date_correct']),
        whole_response_exact=bool(finish == 'eos' and text.strip().casefold() == row['completion'].strip().casefold()),
        free_answer_valid=digits is not None,
        free_answer_numeric_correct=bool(digits is not None and int(digits) == row['sum']),
        zero_digit_correct=bool(zeros and digits is not None and all(digits[i] == '0' for i in zeros)),
        free_answer_sum=None if digits is None else int(digits),
        zero_in_sum='0' in target,
    )
    return result


def group_tasks(rows):
    groups = defaultdict(list)
    for row in rows:
        zero = 'zero_sum' if '0' in str(row['sum']) else 'no_zero_sum'
        for name in ('overall', row['condition'], f'{row["condition"]}:{row["n"]}',
                     zero, row['condition']+':'+zero):
            groups[name].append(row)
    return groups


def summarize_task(rows):
    result = {}
    for name, group in sorted(group_tasks(rows).items()):
        result[name] = dict(examples=len(group),
            **{metric:sum(r[metric] for r in group) for metric in METRICS},
            **{metric+'_accuracy':sum(r[metric] for r in group)/len(group) for metric in METRICS},
            finishes=dict(sorted(Counter(r['finish_reason'] for r in group).items())))
    return result


def task_rows(group='calibration'):
    if group == 'calibration':
        from experiments.bio_population_repair_data import load_rows
    elif group == 'validation':
        from experiments.bio_addition_repair_data import load_rows
    else:
        raise ValueError('Unknown task group')
    return load_rows(group)


def evaluate(architecture, statepath, outputdir, groups=ALL_GROUPS, device='cuda', smoke=False, limit=None):
    from experiments.architecture_runtime import configure_runtime
    from experiments.evaluate import greedy_generate
    from experiments.bio_loop_comparison_spec import ARCHES, fingerprints, digest, atomic_json
    from experiments.bio_population_repair_data import Corpus
    from experiments.bio_loop_comparison_train import load_model_state
    groups = tuple(groups)
    if architecture not in ARCHES or not groups or len(set(groups)) != len(groups) or any(g not in ALL_GROUPS for g in groups):
        raise ValueError('Invalid evaluation identity/groups')
    if not smoke and (device != 'cuda' or not os.environ.get('SLURM_JOB_ID') or limit is not None):
        raise ValueError('Research generation requires allocated GPU and full populations')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('Invalid smoke limit')
    sources = fingerprints()
    statepath, outputdir = Path(statepath), Path(outputdir)
    checkpoint_hash = digest(statepath)
    identity = dict(architecture=architecture,checkpoint_sha256=checkpoint_hash,groups=list(groups),
                    smoke=smoke,limit=limit,source_sha256=sources,test_evaluated=False)
    summarypath = outputdir/'summary.json'
    if summarypath.exists():
        cached = json.loads(summarypath.read_text())
        if cached.get('status') != 'complete' or any(cached.get(k) != v for k,v in identity.items()):
            raise ValueError('Completed evaluation identity differs')
        if any(digest(outputdir/p) != h for p,h in cached['prediction_sha256'].items()):
            raise ValueError('Completed predictions changed')
        return cached
    if outputdir.exists() and any(outputdir.iterdir()):
        raise ValueError('Inspect partial evaluation before retrying')
    outputdir.mkdir(parents=True,exist_ok=True)
    runtime = configure_runtime()
    torch.set_num_threads(4)
    model, state = load_model_state(statepath,device=device,research=not smoke)
    if state['contract']['architecture'] != architecture or bool(state['contract']['smoke']) != smoke:
        raise ValueError('Checkpoint architecture or scope differs')
    if sum(p.numel() for p in model.parameters()) != state['parameter_counts']['backbone']:
        raise ValueError('Merged model parameter count differs')
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('Evaluation requires FP32 model weights')
    model.eval().requires_grad_(False)
    corpus = Corpus()
    tokenizer = corpus.tokenizer
    summaries, hashes, sizes = {}, {}, {}
    started = time.perf_counter()
    for mode in groups:
        rows = task_rows(mode) if mode in TASK_GROUPS else reference_rows(tokenizer,mode)
        if limit is not None:
            rows = rows[:limit]
        if mode in TASK_GROUPS:
            records = corpus.encode(rows)
            examples = []
            for row,(ids,boundary) in zip(rows,records):
                ids = list(map(int,ids))
                if ids[-1] != 50256 or not 0 < boundary < len(ids) or len(ids)-boundary > TASK_CAP:
                    raise ValueError('Invalid task token boundary/cap')
                if tokenizer.encode(row['prompt']).ids != ids[:boundary]:
                    raise ValueError('Task prompt boundary differs')
                examples.append((row,[50256]+ids[:boundary],ids[boundary:]))
        else:
            examples = [(r,r['prompt_ids'],r['target_ids']+([50256] if mode == 'qa' else [])) for r in rows]
        scored = []
        temporary = outputdir/(mode+'_predictions.jsonl.partial')
        with temporary.open('x') as stream:
            for begin in range(0,len(examples),BATCH):
                batch = examples[begin:begin+BATCH]
                cap = max(len(r[2]) for r in batch) if mode == 'bio' else 32
                if not all(prompt[0] == 50256 and len(prompt)+cap <= 512 for _,prompt,_ in batch):
                    raise ValueError('Invalid inference context')
                generated = greedy_generate(model,[prompt for _,prompt,_ in batch],50256,cap,device)
                if len(generated) != len(batch):
                    raise ValueError('Incomplete generated batch')
                for (source,_,target),prediction in zip(batch,generated):
                    ids,finish = prediction['ids'],prediction['finish_reason']
                    text = tokenizer.decode(ids[:-1] if finish == 'eos' else ids,skip_special_tokens=False)
                    row = {k:v for k,v in source.items() if k not in ('prompt_ids','target_ids')}
                    row.update(generated_ids=ids,generated_text=text,finish_reason=finish,generation_cap=cap,target_tokens=len(target))
                    if mode in TASK_GROUPS:
                        row.update(score_task(source,text,finish))
                    else:
                        row['correct'] = (finish == 'eos' and normalize(text) == normalize(source['answer'])
                                          if mode == 'qa' else ids[:len(target)] == target)
                    scored.append(row)
                    stream.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
        destination = outputdir/(mode+'_predictions.jsonl')
        temporary.rename(destination)
        summaries[mode] = summarize_task(scored) if mode in TASK_GROUPS else summarize_references(scored,mode)
        hashes[destination.name] = digest(destination)
        sizes[mode] = len(scored)
        print(json.dumps(dict(evaluated=architecture,step=state['step'],group=mode,examples=len(scored))),flush=True)
    if digest(statepath) != checkpoint_hash or fingerprints() != sources:
        raise ValueError('Frozen identity changed during generation')
    result = dict(status='complete',**identity,checkpoint_path=str(statepath),step=state['step'],
        model_config=state['model_config'],parameter_counts=state['parameter_counts'],
        initial_checkpoint_sha256=state['initial_checkpoint_sha256'],batch_size=BATCH,
        task_generation_cap=32,qa_generation_cap=32,initial_eos=True,generation_precision='float32',runtime=runtime,
        execution=dict(job_id=os.environ.get('SLURM_JOB_ID'),torch=str(torch.__version__),
                       gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None),
        prediction_sha256=hashes,examples=sizes,summary=summaries,seconds=time.perf_counter()-started,
        scope='Calibration uses training people with held-out n>1 offset lists; n1 is a trained-target probe. Development uses unchanged held-out task people. Matched parameter/data/update budgets; loop compute is larger. No free-answer diagnostic replaces the primary endpoint.')
    atomic_json(summarypath,result)
    return result
