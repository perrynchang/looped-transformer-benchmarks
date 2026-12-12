"""Post-hoc read-only lexical coverage/geometry diagnostic; no model inference."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import scipy
from scipy.optimize import linprog
import torch
from tokenizers import Tokenizer


ROOT = Path('artifacts/bio_addition_repair_review_20261126')
TOKENS = Path('data/generated/tokenized_pilot')
CHECKPOINT = Path('artifacts/scaled_mixed_archive08_step37384.pt')
DATA = Path('data/generated/bio_addition_repair')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for piece in iter(lambda: handle.read(8*1024*1024), b''):
            h.update(piece)
    return h.hexdigest()


def run():
    torch.set_num_threads(2)
    tokenizer = Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
    tokenizer.no_padding(); tokenizer.no_truncation()
    paths = [CHECKPOINT, TOKENS/'tokenizer.json', DATA/'validation.jsonl']
    counts = {}
    for group in ('biographies', 'qa_train'):
        paths += [TOKENS/(group+'.'+suffix+'.bin') for suffix in ('tokens', 'offsets', 'loss_start')]
        ids = np.fromfile(TOKENS/(group+'.tokens.bin'), dtype='<u2')
        offsets = np.fromfile(TOKENS/(group+'.offsets.bin'), dtype='<u8')
        starts = np.fromfile(TOKENS/(group+'.loss_start.bin'), dtype='<u4')
        counts[group] = np.bincount(ids, minlength=50257)
        if group == 'qa_train':
            is_target = np.ones(len(ids), dtype=bool)
            for index, start in enumerate(starts):
                a = int(offsets[index]); is_target[a:a+int(start)] = False
            counts['qa_completion_only'] = np.bincount(ids[is_target], minlength=50257)
            counts['qa_prompt_only'] = np.bincount(ids[~is_target], minlength=50257)
    observed = counts['biographies'] + counts['qa_train'] > 0
    new_counts = {'task_prompt': Counter(), 'task_target': Counter(), 'target_first': Counter()}
    with (DATA/'validation.jsonl').open() as handle:
        for line in handle:
            row = json.loads(line)
            prompt = tokenizer.encode(row['prompt']).ids
            target = tokenizer.encode(row['completion']).ids+[50256]
            new_counts['task_prompt'].update(prompt)
            new_counts['task_target'].update(target)
            new_counts['target_first'][target[0]] += 1
    expected_sha = '3aeea485aa910ca510c6715117972e0dccec03ee132be271f07686aef0b6f679'
    if sha(CHECKPOINT) != expected_sha:
        raise ValueError('Historical baseline checkpoint identity changed')
    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    weights = state['model']['wte.weight'].float()
    assert torch.equal(weights, state['model']['lm_head.weight'])
    assert not any(k.startswith('lm_head.') and 'bias' in k for k in state['model'])
    norms = weights.norm(dim=1).numpy()
    extra = (' Birth date:', 'Birth date:', 'Response:', ' date', ':', '\nAnswer:',
             ' Detroit', ' 0', ' 1', ' 9', ' September')
    selected = sorted(set(i for text in extra for i in tokenizer.encode(text).ids) |
                      {i for i in new_counts['task_target'] if not observed[i]})
    token_results = {}
    for index in selected:
        token_results[str(index)] = dict(text=tokenizer.decode([index]),
            corpus_counts={name: int(value[index]) for name, value in counts.items()},
            new_validation_counts={name: int(value[index]) for name, value in new_counts.items()},
            embedding_norm=float(norms[index]))
    coverage = {}
    for name, counter in new_counts.items():
        unseen = {str(i): dict(text=tokenizer.decode([i]), occurrences=n)
                  for i, n in sorted(counter.items()) if not observed[i]}
        coverage[name] = dict(total_tokens=sum(counter.values()), distinct_ids=len(counter),
                             unseen_occurrences=sum(x['occurrences'] for x in unseen.values()), unseen_ids=unseen)
    # Bounded exploratory convex-hull test. A successful numerical certificate
    # would show this output row is not a unique greedy maximizer for any hidden
    # vector. Infeasibility for the chosen candidate set proves no converse.
    candidate_ids = np.flatnonzero(observed)
    w = weights.numpy().astype(np.float64)
    aeq = np.vstack([w[candidate_ids].T, np.ones(len(candidate_ids))])
    convex = {}
    start_all = time.perf_counter()
    for target in (17647, 657):
        if time.perf_counter()-start_all > 40:
            convex[str(target)] = dict(status='skipped_time_budget')
            continue
        started = time.perf_counter()
        result = linprog(np.zeros(len(candidate_ids)), A_eq=aeq,
                         b_eq=np.r_[w[target], 1.], bounds=(0., None), method='highs',
                         options=dict(time_limit=18., primal_feasibility_tolerance=1e-8,
                                      dual_feasibility_tolerance=1e-8))
        record = dict(candidate_rows=len(candidate_ids), candidates='all observed pretraining token IDs',
                      status=int(result.status), success=bool(result.success), message=result.message,
                      seconds=time.perf_counter()-started)
        if result.success:
            support = np.flatnonzero(result.x > 0)
            record.update(residual_linf=float(np.abs(aeq@result.x-np.r_[w[target],1.]).max()),
                          min_weight=float(result.x.min()), total_weight=float(result.x.sum()),
                          support=[dict(id=int(candidate_ids[i]),weight=float(result.x[i])) for i in support])
        convex[str(target)] = record
    report = dict(scope='Post-hoc lexical diagnostic, without generation/training/weight changes',
                  initial_checkpoint=str(CHECKPOINT), phase=state['phase'], step=state['step'],
                  input_sha256={str(p): sha(p) for p in paths},
                  script_sha256=sha(__file__), numpy=np.__version__, scipy=scipy.__version__,
                  counts_scope='One serialized source-corpus pass, not realized repeated training exposures; '
                               'main mixed pretraining supervises QA prompt AND completion positions.',
                  pretraining_observed_ids=int(observed.sum()), pretraining_unobserved_ids=int((~observed).sum()),
                  output_embeddings_tied=True, output_bias=False,
                  norm_quantiles={name: dict(zip(('min','p10','median','p90','max'),
                      np.quantile(norms[mask], [0., .1, .5, .9, 1.]).tolist()))
                      for name, mask in (('observed', observed), ('unobserved', ~observed))},
                  tokens=token_results, new_task_coverage=coverage,
                  convex_hull_diagnostic=convex,
                  caveat='Zero source occurrence and low frozen row norms support a representation mismatch, '
                         'but do not alone prove a token impossible to generate or identify the sole cause. '
                         'Numerical LP outcomes are conditional on the stated candidate set and tolerances.')
    out = ROOT/'lexical_diagnostic.json'
    out.write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    print(json.dumps(dict(output=str(out), observed_ids=report['pretraining_observed_ids'],
                         unseen_target_ids=coverage['task_target']['unseen_ids'],
                         norm_quantiles=report['norm_quantiles'],
                         convex_hull={k:{f:v for f,v in r.items() if f != 'support'} for k,r in convex.items()}),
                     indent=2))


if __name__ == '__main__':
    run()
