"""Independent raw-output and actual-state audit for the two-row repair control."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

import torch

from experiments import bio_addition_repair_audit as old

METRICS = old.METRICS + ('complete_correct','whole_response_exact',
    'free_answer_valid','free_answer_numeric_correct','zero_digit_correct')
CONDITIONS = old.CONDITIONS


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle]


def independent_task_score(row, text, finish):
    result = old.independent_task_score(row,text,finish)
    parts = text.strip().split('\n')
    count = sum(bool(re.match(r'^\s*answer\s*:',line,re.I)) for line in parts)
    digits = None
    if parts and count == 1 and finish == 'eos':
        last = parts[-1].strip()
        if last.lower().startswith('answer:'):
            value = last[len('answer:'):]
            if value and all(c in '0123456789 ' for c in value):
                candidate = value.replace(' ','')
                if len(candidate) == 4 and candidate.isascii() and candidate.isdigit() and candidate[0] != '0':
                    digits = candidate
    target = str(row['sum'])
    zero_positions = [i for i,c in enumerate(target) if c == '0']
    result.update(complete_correct=bool(result['correct'] and result['date_correct']),
        whole_response_exact=bool(finish == 'eos' and text.strip().casefold() == row['completion'].strip().casefold()),
        free_answer_valid=digits is not None,
        free_answer_numeric_correct=bool(digits is not None and int(digits) == row['sum']),
        zero_digit_correct=bool(zero_positions and digits is not None and all(digits[i] == '0' for i in zero_positions)),
        free_answer_sum=None if digits is None else int(digits),zero_in_sum='0' in target)
    return result


def rescore_rows(actual, expected, tokenizer, mode):
    original = old.rescore_rows(actual,expected,tokenizer,'task' if mode in ('fit','validation') else mode)
    if mode not in ('fit','validation'):
        return original
    for row,gold in zip(original,expected):
        values = independent_task_score(gold,row['generated_text'],row['finish_reason'])
        require(all(row.get(k) == v and (type(row[k]) is bool if type(v) is bool else True)
                    for k,v in values.items()),'Additional saved metrics differ from independent scores')
        row.update(values)
    return original


def summarize(rows, mode):
    if mode not in ('fit','validation'):
        return old.summarize(rows,mode)
    grouped = defaultdict(list)
    for row in rows:
        zero = 'zero_sum' if '0' in str(row['sum']) else 'no_zero_sum'
        keys = ['overall',row['condition'],row['condition']+':'+str(row['n']),zero,row['condition']+':'+zero]
        for key in keys:
            grouped[key].append(row)
    return {name:dict(examples=len(group),
        **{metric:sum(r[metric] for r in group) for metric in METRICS},
        **{metric+'_accuracy':sum(r[metric] for r in group)/len(group) for metric in METRICS},
        finishes=dict(sorted(Counter(r['finish_reason'] for r in group).items())))
        for name,group in sorted(grouped.items())}


def gates(fit, validation, original_retention):
    fit_checks = {key:fit[key]['complete_correct'] >= .99*fit[key]['examples']
                  for key in ('overall',*CONDITIONS,'zero_sum')}
    format_checks = dict(fit=fit['overall']['format_valid'] >= .99*fit['overall']['examples'],
                        validation=validation['overall']['format_valid'] >= .99*validation['overall']['examples'])
    development = old.pilot_gates(validation,original_retention)
    fit_pass,format_pass = all(fit_checks.values()),all(format_checks.values())
    if fit_pass and development['passed'] and format_pass:
        classification = 'overfit_and_development_pass'
    elif fit_pass:
        classification = 'overfit_pass_development_incomplete'
    elif any(format_checks.values()):
        classification = 'partial_repair'
    else:
        classification = 'repair_failed'
    return dict(short_overfit_checks=fit_checks,short_overfit_passed=fit_pass,
                format_checks=format_checks,format_repair_passed=format_pass,
                development=development,classification=classification,
                all_passed=fit_pass and format_pass and development['passed'],
                automatic_long_training_authorized=False)


def person_vector(rows, metric='complete_correct', lengths=None, condition=None, zero=None):
    grouped = defaultdict(list)
    for row in rows:
        if lengths is not None and row['n'] not in lengths:
            continue
        if condition is not None and row['condition'] != condition:
            continue
        if zero is not None and ('0' in str(row['sum'])) != zero:
            continue
        grouped[row['person_id']].append(int(row[metric]))
    require(bool(grouped),'Empty person comparison')
    return {person:sum(values)/len(values) for person,values in grouped.items()}


def audit_evaluation(directory, arm, step, groups, sources, corpus):
    from experiments.bio_token_repair_spec import digest, PARENT_SHA256
    from experiments.bio_token_repair_evaluate import task_rows
    from experiments.bio_addition_repair_evaluate import reference_rows
    from experiments.matched_mixed_model import research_config
    directory = Path(directory)
    summary = read(directory/'summary.json')
    expected_meta = dict(status='complete',arm=arm,step=step,groups=list(groups),source_sha256=sources,
                         smoke=False,limit=None,test_evaluated=False,batch_size=16,task_generation_cap=32,
                         qa_generation_cap=32,initial_eos=True,generation_precision='float32',parent_checkpoint_sha256=PARENT_SHA256)
    require(all(summary.get(k) == v for k,v in expected_meta.items()),'Evaluation identity differs')
    require(summary['model_config'] == research_config('vanilla_6_w384').__dict__,'Wrong model configuration')
    runtime = summary['runtime']
    require(runtime['sdpa_backend'] == 'math' and runtime['tf32'] is False and runtime['deterministic_algorithms'] is True,'Wrong evaluation runtime')
    require(digest(summary['checkpoint_path']) == summary['checkpoint_sha256'],'Evaluated checkpoint changed')
    require(set(summary['prediction_sha256']) == {g+'_predictions.jsonl' for g in groups},'Prediction groups differ')
    outputs,files = {},{str(directory/'summary.json'):digest(directory/'summary.json')}
    for mode in groups:
        gold = task_rows(mode) if mode in ('fit','validation') else reference_rows(corpus.tokenizer,mode)
        if mode in ('fit','validation'):
            people = 32 if mode == 'fit' else 1000
            require(len(gold) == (672 if mode == 'fit' else 39000) and len({r['person_id'] for r in gold}) == people,'Wrong task population')
            require(len({r['example_id'] for r in gold}) == len(gold),'Duplicate task example')
            allowed = set(corpus.splits['train' if mode == 'fit' else 'validation'])
            for row in gold:
                require(row['person_id'] in allowed and row['person_id'] not in corpus.splits['test'],'Forbidden task identity')
                old.validate_task_gold(row,corpus.people[row['person_id']])
                if 'zero_in_sum' in row:
                    require(row['zero_in_sum'] == ('0' in str(row['sum'])),'Wrong zero stratum')
        path = directory/(mode+'_predictions.jsonl')
        require(digest(path) == summary['prediction_sha256'][path.name],'Predictions changed')
        actual = rescore_rows(lines(path),gold,corpus.tokenizer,mode)
        require(summarize(actual,mode) == summary['summary'][mode] and len(actual) == summary['examples'][mode],'Summary differs from raw outputs')
        outputs[mode] = actual
        files[str(path)] = digest(path)
    return dict(summary=summary,groups=outputs,files=files)


def audit_training(arm,sources):
    from experiments.bio_token_repair_spec import ROOT,FINAL,INPUTS,parent_path,PARENT_SHA256,digest,learning_rate,canonical
    from experiments.bio_token_repair_train import validate_state
    from experiments.bio_token_repair_model import protected_state,internal_state,SPECIAL_IDS
    from experiments.bio_addition_repair_spec import load_initial
    from experiments.bio_addition_repair_train import state_digest
    from experiments.bio_token_repair_data import Corpus
    root = ROOT/arm/'training'
    initial = torch.load(root/'checkpoint_step0.pt',map_location='cpu',weights_only=False,mmap=True)
    final = torch.load(root/f'checkpoint_step{FINAL}.pt',map_location='cpu',weights_only=False,mmap=True)
    parent_checkpoint = parent_path()
    require(digest(parent_checkpoint) == PARENT_SHA256,'Repair parent changed')
    parent = torch.load(parent_checkpoint,map_location='cpu',weights_only=False,mmap=True)
    original = load_initial('vanilla_6_w384','cpu')
    original_values = original.state_dict()
    parent_tensor_sha = state_digest(parent['model'])
    require(set(initial['model']) == set(parent['model']) | {'row_delta','row_ids'},'Initial model tensor namespace')
    require(all(torch.equal(initial['model'][k],v) for k,v in parent['model'].items()),'Initial internal adapters/base differ from failed parent')
    for state,step in ((initial,0),(final,FINAL)):
        validate_state(state,arm,research=True)
        require(state['step'] == step and state['source_sha256'] == sources and state['input_sha256'] == digest(INPUTS),'Training checkpoint identity')
        require(state['parent_checkpoint_sha256'] == PARENT_SHA256,'Wrong parent checkpoint')
        require(state['parent_model_tensor_sha256'] == parent_tensor_sha,'Wrong parent tensor identity')
        protected = protected_state(state['model'])
        require(protected.keys() == original_values.keys() and all(torch.equal(protected[k],v) for k,v in original_values.items()),'Original backbone changed')
        require(state['teacher_tensor_sha256'] == state_digest(original_values) == state['base_tensor_sha256'],'Teacher/original identity differs')
        require(torch.equal(state['model']['row_ids'],torch.tensor(SPECIAL_IDS)),'Special vocabulary rows changed')
        require(torch.equal(protected['wte.weight'],protected['lm_head.weight']),'Original embedding tie values differ')
    require(not bool(initial['model']['row_delta'].count_nonzero()),'Initial lexical delta must be zero')
    if arm == 'frozen_rows':
        require(not bool(final['model']['row_delta'].count_nonzero()),'Control vocabulary rows changed')
    else:
        require(all(bool(row.count_nonzero()) for row in final['model']['row_delta']),'An intended lexical row never changed')
    require(all(not torch.equal(initial['model'][k],v) for k,v in internal_state(final['model']).items()),'An internal adapter never changed')
    require(not initial['optimizer']['state'],'Optimizer did not reset at continuation start')
    row_norms = final['model']['row_delta'].norm(dim=1).tolist()
    del original,original_values,parent,protected,initial
    run = read(root/'run.json')
    require(run['contract'] == final['contract'] and run['source_sha256'] == sources,'Run contract differs')
    files = {str(p):digest(p) for p in (root/'checkpoint_step0.pt',root/f'checkpoint_step{FINAL}.pt',root/'run.json',root/'metrics.jsonl')}
    corpus = Corpus()
    chain,counters,count = bytes(32),{},0
    with (root/'metrics.jsonl').open() as handle:
        for line in handle:
            row = json.loads(line)
            count += 1
            require(row['step'] == count,'Training step missing/duplicated')
            rows,records = corpus.batch(count)
            require(row['batch_sha256'] == hashlib.sha256(canonical([rows,records])).hexdigest(),'Independent training batch replay differs')
            increments,positions = {},defaultdict(int)
            for item,(ids,start) in zip(rows,records):
                kind = 'supplied' if item['condition'].startswith('supplied_') else item['condition']
                positions[kind] += len(ids)-start
                name = f'{item["condition"]}:{item["n"]}'
                current = increments.setdefault(name,dict(examples=0,input_tokens=0,target_tokens=0))
                current['examples'] += 1
                current['input_tokens'] += len(ids)
                current['target_tokens'] += len(ids)-start
                if count in (1,500,501,1000,1001,1999,2000) and kind in ('stored','supplied'):
                    require(item['person_id'] in corpus.splits['train'],'Held-out person enters task training')
                    old.validate_task_gold(item,corpus.people[item['person_id']])
            require(row['increments'] == increments and row['target_positions'] == dict(positions),'Training token counters differ')
            require(set(row['stream_ce']) == {'stored','supplied','qa','bio'} and set(row['stream_kl']) == {'qa','bio'},'Training loss streams differ')
            loss = sum(row['stream_ce'].values())+8*row['stream_kl']['qa']+4*row['stream_kl']['bio']
            require(math.isclose(loss,row['loss'],rel_tol=1e-12,abs_tol=1e-12),'Loss coefficients differ')
            require(math.isclose(row['learning_rate'],learning_rate(count),rel_tol=2e-14,abs_tol=2e-19),'Learning rate differs')
            require(all(math.isfinite(v) and v >= -1e-5 for v in [*row['stream_ce'].values(),*row['stream_kl'].values(),row['loss'],row['grad_norm_before_clip']]),'Invalid training metric')
            require(len(row['lexical_row_norms']) == 2 and all(math.isfinite(v) and v >= 0 for v in row['lexical_row_norms']),'Invalid lexical row norm log')
            if arm == 'frozen_rows':
                require(row['lexical_row_norms'] == [0.,0.],'Frozen rows changed during training')
            chain = hashlib.sha256(chain+bytes.fromhex(row['batch_sha256'])).digest()
            for name,increment in increments.items():
                current = counters.setdefault(name,dict(examples=0,input_tokens=0,target_tokens=0))
                for key,value in increment.items():
                    current[key] += value
            require(row['sample_chain'] == chain.hex() and row['counters'] == counters,'Training log chain/counters differ')
    require(count == FINAL and counters == final['counters'] and chain.hex() == final['sample_chain'],'Final training state/log mismatch')
    require(all(math.isclose(logged,actual,rel_tol=1e-5,abs_tol=1e-7)
                for logged,actual in zip(row['lexical_row_norms'],row_norms)),
            'Final logged lexical rows differ from actual checkpoint')
    report = dict(status='passed',updates=count,independently_replayed_batches=count,actual_model_optimizer_checked=True,
                  parent_exact_at_step0=True,original_backbone_exact=True,all_other_embedding_rows_exact=True,
                  teacher_original_identity=final['teacher_tensor_sha256'],parameter_counts=final['parameter_counts'],
                  lexical_delta_norms=row_norms,sample_chain=chain.hex(),counters=counters,
                  scope='The same two row deltas affect input embeddings and output logits; this is not an output-only mechanism intervention.')
    return report,files


def parent_reference(corpus,sources):
    from experiments.bio_token_repair_spec import PARENT_ROOT,REMOTE_PARENT_ROOT,digest
    from experiments.bio_token_repair_evaluate import task_rows
    from experiments.bio_addition_repair_evaluate import reference_rows
    root = Path(PARENT_ROOT)
    arm = read(root/'audit.json')
    require(arm['technical_passed'] and arm['architecture'] == 'vanilla_6_w384','Parent audit invalid')
    require(sources.get(str(REMOTE_PARENT_ROOT/'audit.json')) == digest(root/'audit.json'),'Parent audit is not frozen')
    result = {}
    for label,directory in (('original','eval_step0'),('parent','eval_step100000')):
        modes = ('qa',) if label == 'original' else ('task','qa','bio')
        result[label] = {}
        for mode in modes:
            path = root/directory/(mode+'_predictions.jsonl')
            require(sources.get(str(REMOTE_PARENT_ROOT/directory/(mode+'_predictions.jsonl'))) == digest(path),'Parent predictions are not frozen')
            gold = task_rows('validation') if mode == 'task' else reference_rows(corpus.tokenizer,mode)
            raw = old.rescore_rows(lines(path),gold,corpus.tokenizer,mode)
            require(old.summarize(raw,mode) == arm['initial' if label == 'original' else 'final'][mode],'Parent summary differs')
            if mode == 'task':
                raw = [{**r,**independent_task_score(r,r['generated_text'],r['finish_reason'])} for r in raw]
            result[label][mode] = raw
    old.verify_initial_qa('vanilla_6_w384',result['original']['qa'])
    return result


def audit_arm(arm,write=True):
    from experiments.bio_token_repair_spec import ARMS,ROOT,INPUTS,FINAL,STOPS,PARENT_SHA256,fingerprints,digest,atomic_json
    from experiments.bio_token_repair_data import Corpus
    require(arm in ARMS,'Unknown repair arm')
    sources = fingerprints()
    root = ROOT/arm
    path = root/'audit.json'
    if path.exists():
        cached = read(path)
        require(cached['status'] == 'completed_and_audited' and cached['source_sha256'] == sources,'Cached audit identity differs')
        require(all(digest(p) == h for p,h in cached['audited_files'].items()),'Cached artifact changed')
        return cached
    files = {}
    for step in STOPS:
        p = root/f'training/checkpoint_step{step}.pt'
        files[str(p)] = digest(p)
    complete = read(root/'complete.json')
    identity = read(root/'identity.json')
    require(set(identity) == {'arm','architecture','input_sha256','parent_sha256','preflight_sha256'}
            and identity['architecture'] == 'vanilla_6_w384'
            and all(complete.get(k) == v for k,v in identity.items()),'Run/completion identity differs')
    require(complete.get('status') == 'complete' and complete.get('arm') == arm and complete.get('step') == FINAL
            and complete.get('parent_sha256') == PARENT_SHA256 and complete.get('input_sha256') == digest(INPUTS)
            and complete.get('test_evaluated') is False,'Completion receipt identity differs')
    require(re.fullmatch('[0-9a-f]{64}',complete.get('preflight_sha256','')) is not None,'Missing preflight identity')
    require(complete.get('checkpoints') == {str(s):files[str(root/f'training/checkpoint_step{s}.pt')] for s in STOPS},'Completion milestone hashes differ')
    files[str(root/'complete.json')] = digest(root/'complete.json')
    files[str(root/'identity.json')] = digest(root/'identity.json')
    training,more = audit_training(arm,sources)
    files.update(more)
    corpus = Corpus()
    parent = parent_reference(corpus,sources)
    stages = {}
    for step in STOPS:
        groups = ('fit','validation','qa','bio') if step == FINAL else ('fit',)
        stages[step] = audit_evaluation(root/f'eval_step{step}',arm,step,groups,sources,corpus)
        require(stages[step]['summary']['checkpoint_sha256'] == files[str(root/f'training/checkpoint_step{step}.pt')],'Wrong milestone evaluation checkpoint')
        require(stages[step]['summary']['parameter_counts'] == training['parameter_counts'],'Evaluation parameter counts differ')
        files.update(stages[step]['files'])
    final = stages[FINAL]['groups']
    retained = old.retention(parent['original']['qa'],final['qa'])
    parent_change = old.retention(parent['parent']['qa'],final['qa'])
    final_summary = stages[FINAL]['summary']['summary']
    checks = gates(final_summary['fit'],final_summary['validation'],retained)
    vectors = {group:{metric:person_vector(final[group],metric) for metric in METRICS} for group in ('fit','validation')}
    vectors['stored_hard'] = person_vector(final['validation'],'numeric_correct',(4,8),'stored')
    require(fingerprints() == sources,'Frozen inputs changed during audit')
    report = dict(status='completed_and_audited',technical_passed=True,arm=arm,source_sha256=sources,
        audited_files=files,training=training,stages={str(s):v['summary']['summary'] for s,v in stages.items()},
        original_retention=retained,change_from_failed_parent=parent_change,gates=checks,
        validation_vectors=vectors,parent_validation=summarize(parent['parent']['task'],'validation'),
        predictions_rescored=sum(len(rows) for stage in stages.values() for rows in stage['groups'].values()),
        parent_predictions_rescored=sum(len(rows) for stage in parent.values() for rows in stage.values()),
        test_evaluated=False,scope='One vanilla parent, same finite fit pool and fresh optimizer in both arms; no looping comparison and no automatic long-run launch.')
    if write:
        atomic_json(path,report)
    return report


def results(write=True):
    from experiments.bio_token_repair_spec import ARMS,ROOT,FINAL,fingerprints,atomic_json
    sources = fingerprints()
    arms = {arm:audit_arm(arm) for arm in ARMS}
    initial = [lines(ROOT/a/'eval_step0/fit_predictions.jsonl') for a in ARMS]
    require(initial[0] == initial[1],'Two arms do not reproduce identical initial fit outputs')
    left,right = arms['trainable_rows']['validation_vectors'],arms['frozen_rows']['validation_vectors']
    comparisons = {group:{metric:old.paired(left[group][metric],right[group][metric]) for metric in METRICS}
                   for group in ('fit','validation')}
    comparisons['stored_hard_numeric'] = old.paired(left['stored_hard'],right['stored_hard'])
    # Every update has already been independently replayed in both audits. Bind
    # the identical semantic sampling chain explicitly as a comparison control.
    require(arms['frozen_rows']['training']['sample_chain'] == arms['trainable_rows']['training']['sample_chain'],'Arms received different training data')
    require(arms['frozen_rows']['training']['counters'] == arms['trainable_rows']['training']['counters'],'Arms received different token budgets')
    report = dict(status='completed_and_audited',source_sha256=sources,arms=arms,
        primary=comparisons['fit']['complete_correct'],
        contrasts_trainable_minus_frozen=comparisons,initial_outputs_exact=True,training_streams_exact=True,
        decision={arm:arms[arm]['gates'] for arm in ARMS},test_evaluated=False,
        automatic_long_training_authorized=False,
        scope='Controlled two-row trainability intervention, not proof that output logits alone cause the result. Fit is intentionally selected and trained; development is unchanged; single seed; person bootstrap is not training-seed uncertainty.')
    require(fingerprints() == sources,'Frozen inputs changed during synthesis')
    if write:
        atomic_json(Path('docs/bio_token_repair_results.json'),report)
    return report


audit = results
