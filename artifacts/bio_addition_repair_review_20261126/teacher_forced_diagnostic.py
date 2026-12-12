"""Posthoc, read-only CPU format diagnosis of the frozen failed BIO pilot.

No training, source changes, test-person evaluation or replacement benchmark.
The balanced slice is two lexicographically first people in each existing
calibration/development partition, every condition and operand count, first list.
"""
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.architecture_runtime import configure_runtime
from experiments.bio_addition_repair_data import Corpus, load_rows
from experiments.bio_addition_repair_spec import digest, atomic_json
from experiments.bio_addition_repair_train import load_model_state, collate_records
from experiments.bio_addition_repair_evaluate import score_task
from experiments.evaluate import greedy_generate

HERE = Path('artifacts/bio_addition_repair_review_20261126')
DOWNLOADED = Path('artifacts/bio_addition_repair_results_20261126')
ARM = Path('runs/bio_addition_repair_20261122/vanilla_6_w384')
CHECKPOINT = HERE/'checkpoint_step100000.pt'
MANIFEST = Path('artifacts/bio_addition_repair_results_20261126_manifest.json')
CONDITIONS = ('stored', 'supplied_true', 'supplied_override')
LENGTHS = (1, 2, 4, 8)


def select_rows():
    selected = []
    for partition in ('calibration', 'validation'):
        rows = load_rows(partition)
        people = sorted({r['person_id'] for r in rows})[:2]
        for pid in people:
            for condition in CONDITIONS:
                for n in LENGTHS:
                    candidates = [r for r in rows if r['person_id'] == pid
                                  and r['condition'] == condition and r['n'] == n]
                    selected.append(sorted(candidates, key=lambda r: r['example_id'])[0])
    assert len(selected) == 48
    return selected


def aggregate(records):
    if not records:
        return dict(tokens=0)
    return dict(tokens=len(records), mean_ce=sum(r['ce'] for r in records)/len(records),
                mean_target_probability=sum(r['probability'] for r in records)/len(records),
                mean_target_rank=sum(r['rank'] for r in records)/len(records),
                argmax_correct=sum(r['argmax_id'] == r['target_id'] for r in records),
                argmax_accuracy=sum(r['argmax_id'] == r['target_id'] for r in records)/len(records))


def main():
    configure_runtime()
    torch.set_num_threads(4)
    manifest = json.loads(MANIFEST.read_text())
    auditpath = ARM/'audit.json'
    assert digest(DOWNLOADED/auditpath) == manifest['files'][str(auditpath)]
    audit = json.loads((DOWNLOADED/auditpath).read_text())
    expected = audit['audited_files'][str(ARM/'training/checkpoint_step100000.pt')]
    assert digest(CHECKPOINT) == expected
    started = time.monotonic()
    model, state = load_model_state(CHECKPOINT, device='cpu', research=True)
    model.eval().requires_grad_(False)
    assert state['step'] == 100000
    corpus = Corpus()
    tokenizer = corpus.tokenizer
    selected = select_rows()
    all_tokens, by_group, cases = [], defaultdict(list), []
    with torch.inference_mode():
        for row in selected:
            ids, boundary = corpus.encode([row])[0]
            x, y, mask = collate_records([(ids, boundary)], device='cpu')
            logits = model(x, mask)[0, boundary:len(ids)].float()
            target = torch.tensor(ids[boundary:], dtype=torch.long)
            logp = F.log_softmax(logits, dim=-1)
            answer_boundary = len(tokenizer.encode(row['prompt'] + row['completion'].split('\nAnswer:')[0]+'\nAnswer:').ids)-boundary
            measurements = []
            for i, token_id in enumerate(target.tolist()):
                best = int(logits[i].argmax())
                decoded = tokenizer.decode([token_id], skip_special_tokens=False)
                role = ('first_token' if i == 0 else
                        'sum_digit_0' if i >= answer_boundary and decoded == ' 0' else
                        'sum_digit_nonzero' if i >= answer_boundary and decoded in [' '+str(d) for d in range(1, 10)] else
                        'eos' if token_id == 50256 else 'other')
                score = dict(position=i, target_id=token_id, target_text=decoded, role=role,
                             ce=float(-logp[i, token_id]), probability=float(logp[i, token_id].exp()),
                             rank=int((logits[i] > logits[i, token_id]).sum())+1,
                             argmax_id=best, argmax_text=tokenizer.decode([best], skip_special_tokens=False))
                if i == 0:
                    values, indices = logp[i].topk(10)
                    score['top10'] = [dict(token_id=int(t), text=tokenizer.decode([int(t)], skip_special_tokens=False),
                                          probability=float(v.exp())) for v, t in zip(values, indices)]
                measurements.append(score)
                all_tokens.append(score)
                for key in (role, row['partition']+':'+role, row['partition']+':'+row['condition']+':'+role):
                    by_group[key].append(score)
            cases.append(dict(example_id=row['example_id'], person_id=row['person_id'], partition=row['partition'],
                              condition=row['condition'], n=row['n'], prompt=row['prompt'], completion=row['completion'],
                              per_example_mean_ce=sum(t['ce'] for t in measurements)/len(measurements), tokens=measurements))
    # The static header supplies no person's fact, year or arithmetic answer.
    # Twelve fixed examples: first selected person in each partition, n4/n8,
    # every condition. This posthoc intervention does not replace task scoring.
    chosen = []
    for partition in ('calibration', 'validation'):
        pid = min(r['person_id'] for r in selected if r['partition'] == partition)
        chosen.extend(r for r in selected if r['partition'] == partition and r['person_id'] == pid and r['n'] in (4, 8))
    assert len(chosen) == 12
    probes = []
    prefix = ' Birth date:'
    with torch.inference_mode():
        for row in chosen:
            prompt_ids = [50256]+tokenizer.encode(row['prompt']+prefix).ids
            prediction = greedy_generate(model, [prompt_ids], 50256, 32, 'cpu')[0]
            ids = prediction['ids']
            finish = prediction['finish_reason']
            body = ids[:-1] if finish == 'eos' else ids
            text = prefix+tokenizer.decode(body, skip_special_tokens=False)
            probes.append(dict(example_id=row['example_id'], partition=row['partition'], condition=row['condition'],
                               n=row['n'], gold_date=row['birth_date'], gold_sum=row['sum'],
                               supplied_static_prefix=prefix, generated_ids=ids, finish_reason=finish,
                               reconstructed_text=text, metrics=score_task(row, text, finish)))
    result = dict(status='complete', utc=datetime.now(timezone.utc).isoformat(),
                  checkpoint_sha256=expected, original_checkpoint_sha256=state['contract']['initial_sha256'],
                  script_sha256=digest(Path(__file__)), manifest_sha256=digest(MANIFEST),
                  selection='two lexicographically first people per calibration/development partition; all3conditions, all4lengths; firstreplicate',
                  cases=len(cases), token_summary=aggregate(all_tokens),
                  mean_per_example_ce=sum(c['per_example_mean_ce'] for c in cases)/len(cases),
                  ce_mass_fraction={role:sum(t['ce'] for t in all_tokens if t['role']==role)/sum(t['ce'] for t in all_tokens)
                                    for role in ('first_token','sum_digit_0','sum_digit_nonzero','other','eos')},
                  groups={k: aggregate(v) for k, v in sorted(by_group.items())},
                  teacher_forced_cases=cases, static_prefix_probes=probes,
                  probe_counts={k: sum(p['metrics'][k] for p in probes) for k in ('format_valid','numeric_correct','date_correct','year_correct','joint_correct')},
                  seconds=time.monotonic()-started, new_training=False, test_evaluated=False,
                  scope='Posthoc format diagnosis on48fixeddevelopment/calibration cases and12static-header probes; teacherforcing supplies all earlier gold tokens. Not a replacement benchmark or generalization estimate.')
    atomic_json(HERE/'teacher_forced_diagnostic.json', result)
    print(json.dumps({k:result[k] for k in ('status','cases','mean_per_example_ce','token_summary','probe_counts','seconds')}, indent=2))
    for key in ('first_token', 'sum_digit_0', 'sum_digit_nonzero'):
        print(key, json.dumps(result['groups'].get(key)))


if __name__ == '__main__':
    main()
