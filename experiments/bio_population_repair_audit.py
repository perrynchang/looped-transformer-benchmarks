"""Independent audit of full-population lexical repair; no architecture claim."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

import torch

from experiments import bio_addition_repair_audit as old
from experiments import bio_token_repair_audit as lexical

METRICS = lexical.METRICS
CONDITIONS = old.CONDITIONS
independent_task_score = lexical.independent_task_score
person_vector = lexical.person_vector


def require(value,message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle]


def rescore_rows(actual,expected,tokenizer,mode):
    require(mode in ('calibration','validation','qa','bio'),'Unknown population evaluation group')
    return lexical.rescore_rows(actual,expected,tokenizer,'validation' if mode == 'calibration' else mode)


def summarize(rows,mode):
    require(mode in ('calibration','validation','qa','bio'),'Unknown population summary group')
    return lexical.summarize(rows,'validation' if mode == 'calibration' else mode)


def gates(validation,original_retention):
    development = old.pilot_gates(validation,original_retention)
    overall = validation['overall']
    format_passed = overall['format_valid'] >= .99*overall['examples']
    usable = development['passed'] and format_passed
    return dict(development=development,development_format_passed=format_passed,
        development_format_accuracy=overall['format_valid']/overall['examples'],
        usable=usable,classification='development_ready' if usable else 'development_incomplete',
        calibration_gate_applied=False,automatic_next_study_authorized=False,
        scope='Six development criteria plus 99% development format; retention anchored to original BIO checkpoint. Calibration is descriptive, not a fit-overfitting gate.')


def accuracy_interval(vector):
    interval = old.paired(vector,{p:0. for p in vector})
    return dict(accuracy=interval['difference'],interval95=interval['interval95'],people=interval['people'],
        draws=interval['draws'],seed=interval['seed'],resampling_unit='person',training_seeds=1,
        scope='Person-cluster interval for one fixed model, not uncertainty across training seeds')


def make_vectors(groups):
    result = {group:{metric:person_vector(groups[group],metric) for metric in METRICS}
              for group in ('calibration','validation')}
    result['stored_hard'] = {metric:old.task_vector(groups['validation'],lengths=(4,8),metric=metric)
                             for metric in ('numeric_correct','complete_correct')}
    result['validation_by_condition_length'] = {
        condition:{str(n):{metric:old.task_vector(groups['validation'],condition,(n,),metric)
            for metric in ('numeric_correct','complete_correct','year_correct','date_correct')}
            for n in old.LENGTHS} for condition in CONDITIONS}
    return result


def audit_evaluation(directory,arm,step,sources,corpus):
    from experiments.bio_population_repair_spec import PARENT_SHA256,digest
    from experiments.bio_population_repair_evaluate import task_rows
    from experiments.bio_addition_repair_evaluate import reference_rows
    from experiments.matched_mixed_model import research_config
    directory = Path(directory)
    summary = read(directory/'summary.json')
    modes = ('calibration','validation','qa','bio')
    expected = dict(status='complete',arm=arm,step=step,groups=list(modes),source_sha256=sources,
                    smoke=False,limit=None,test_evaluated=False,batch_size=16,task_generation_cap=32,
                    qa_generation_cap=32,initial_eos=True,generation_precision='float32',parent_checkpoint_sha256=PARENT_SHA256)
    require(all(summary.get(k) == v for k,v in expected.items()),'Evaluation identity differs')
    require(summary['model_config'] == research_config('vanilla_6_w384').__dict__,'Wrong model configuration')
    runtime = summary['runtime']
    require(runtime['sdpa_backend'] == 'math' and runtime['tf32'] is False and runtime['deterministic_algorithms'] is True,'Wrong inference runtime')
    require(digest(summary['checkpoint_path']) == summary['checkpoint_sha256'],'Evaluated checkpoint changed')
    require(set(summary['prediction_sha256']) == {g+'_predictions.jsonl' for g in modes},'Prediction groups differ')
    outputs,files = {},{str(directory/'summary.json'):digest(directory/'summary.json')}
    for mode in modes:
        gold = task_rows(mode) if mode in ('calibration','validation') else reference_rows(corpus.tokenizer,mode)
        if mode in ('calibration','validation'):
            people = 200 if mode == 'calibration' else 1000
            require(len(gold) == people*39 and len({r['person_id'] for r in gold}) == people,'Wrong task population')
            require(len({r['example_id'] for r in gold}) == len(gold),'Duplicate task example')
            allowed = set(corpus.splits['train' if mode == 'calibration' else 'validation'])
            for row in gold:
                require(row['person_id'] in allowed and row['person_id'] not in corpus.splits['test'],'Forbidden task person')
                old.validate_task_gold(row,corpus.people[row['person_id']])
                if mode == 'calibration' and row['n'] > 1:
                    require((row['person_id'],tuple(sorted(row['offsets']))) in corpus.reserved,'Calibration offsets not reserved')
        path = directory/(mode+'_predictions.jsonl')
        require(digest(path) == summary['prediction_sha256'][path.name],'Prediction hash differs')
        actual = rescore_rows(lines(path),gold,corpus.tokenizer,mode)
        require(summarize(actual,mode) == summary['summary'][mode] and len(actual) == summary['examples'][mode],'Summary differs from independent scores')
        outputs[mode] = actual
        files[str(path)] = digest(path)
    return dict(summary=summary,groups=outputs,files=files)


def audit_training(arm,sources):
    from experiments.bio_population_repair_spec import ROOT,FINAL,INPUTS,parent_path,PARENT_SHA256,digest,learning_rate,canonical
    from experiments.bio_population_repair_train import validate_state
    from experiments.bio_token_repair_model import protected_state,internal_state,SPECIAL_IDS
    from experiments.bio_addition_repair_spec import load_initial
    from experiments.bio_addition_repair_train import state_digest
    from experiments.bio_population_repair_data import Corpus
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
                if count in (1,100,101,2000,2001,5000,5001,9999,10000) and kind in ('stored','supplied'):
                    require(item['person_id'] in corpus.splits['train'],'Held-out person enters task training')
                    old.validate_task_gold(item,corpus.people[item['person_id']])
                    require(item['n'] == 1 or (item['person_id'],tuple(sorted(item['offsets']))) not in corpus.reserved,'Reserved calibration offsets enter training')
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
    from experiments.bio_population_repair_spec import PARENT_ROOT,REMOTE_PARENT_ROOT,digest
    from experiments.bio_population_repair_evaluate import task_rows
    from experiments.bio_addition_repair_evaluate import reference_rows
    root = Path(PARENT_ROOT)
    cached = read(root/'audit.json')
    require(cached['technical_passed'] and cached['architecture'] == 'vanilla_6_w384','Invalid failed-parent audit')
    require(sources.get(str(REMOTE_PARENT_ROOT/'audit.json')) == digest(root/'audit.json'),'Parent audit not frozen')
    result = dict(original={},parent={})
    descriptions = [('original','qa','eval_step0','qa','initial'),
                    ('parent','calibration','calibration_step100000','task','calibration'),
                    ('parent','validation','eval_step100000','task','final'),
                    ('parent','qa','eval_step100000','qa','final'),
                    ('parent','bio','eval_step100000','bio','final')]
    for label,mode,directory,filename,stage in descriptions:
        path = root/directory/(filename+'_predictions.jsonl')
        pinned = str(REMOTE_PARENT_ROOT/directory/path.name)
        require(sources.get(pinned) == digest(path),'Parent raw predictions not frozen')
        gold = task_rows(mode) if filename == 'task' else reference_rows(corpus.tokenizer,mode)
        raw = old.rescore_rows(lines(path),gold,corpus.tokenizer,filename)
        require(old.summarize(raw,filename) == cached[stage][filename],'Parent cached summary differs')
        if filename == 'task':
            raw = [{**row,**independent_task_score(row,row['generated_text'],row['finish_reason'])} for row in raw]
        result[label][mode] = raw
    old.verify_initial_qa('vanilla_6_w384',result['original']['qa'])
    return result


def verify_initial_outputs(initial,parent):
    require(set(initial) == set(parent) == {'calibration','validation','qa','bio'},'Initial comparison groups differ')
    for mode in initial:
        require(initial[mode] == parent[mode],'Initial free generation does not reproduce failed parent: '+mode)


def audit_arm(arm,write=True):
    from experiments.bio_population_repair_spec import ARMS,ROOT,INPUTS,FINAL,STOPS,PARENT_SHA256,fingerprints,digest,atomic_json
    from experiments.bio_population_repair_data import Corpus
    require(arm in ARMS,'Unknown population-repair arm')
    sources = fingerprints()
    root,path = ROOT/arm,ROOT/arm/'audit.json'
    if path.exists():
        cached = read(path)
        require(cached['status'] == 'completed_and_audited' and cached['source_sha256'] == sources,'Cached audit identity differs')
        require(all(digest(p) == h for p,h in cached['audited_files'].items()),'Cached audited artifact changed')
        return cached
    files = {str(root/f'training/checkpoint_step{s}.pt'):digest(root/f'training/checkpoint_step{s}.pt') for s in STOPS}
    identity = read(root/'identity.json')
    complete = read(root/'complete.json')
    require(set(identity) == {'arm','architecture','input_sha256','parent_sha256','preflight_sha256'}
            and identity['architecture'] == 'vanilla_6_w384'
            and all(complete.get(k) == v for k,v in identity.items()),'Run/completion identity mismatch')
    require(complete.get('status') == 'complete' and complete.get('arm') == arm and complete.get('step') == FINAL
            and complete.get('parent_sha256') == PARENT_SHA256 and complete.get('input_sha256') == digest(INPUTS)
            and complete.get('test_evaluated') is False,'Wrong completion identity')
    require(re.fullmatch('[0-9a-f]{64}',complete.get('preflight_sha256','')) is not None,'Missing preflight identity')
    require(complete.get('checkpoints') == {str(s):files[str(root/f'training/checkpoint_step{s}.pt')] for s in STOPS},'Milestone checkpoint hashes differ')
    files.update({str(root/name):digest(root/name) for name in ('identity.json','complete.json')})
    training,more = audit_training(arm,sources)
    files.update(more)
    corpus = Corpus()
    parent = parent_reference(corpus,sources)
    stages = {}
    for step in STOPS:
        stages[step] = audit_evaluation(root/f'eval_step{step}',arm,step,sources,corpus)
        require(stages[step]['summary']['checkpoint_sha256'] == files[str(root/f'training/checkpoint_step{step}.pt')],'Wrong milestone checkpoint evaluated')
        require(stages[step]['summary']['parameter_counts'] == training['parameter_counts'],'Evaluation parameter counts differ')
        files.update(stages[step]['files'])
    verify_initial_outputs(stages[0]['groups'],parent['parent'])
    final = stages[FINAL]['groups']
    retention = old.retention(parent['original']['qa'],final['qa'])
    parent_change = old.retention(parent['parent']['qa'],final['qa'])
    checks = gates(stages[FINAL]['summary']['summary']['validation'],retention)
    vectors = make_vectors(final)
    primary = accuracy_interval(vectors['stored_hard']['numeric_correct'])
    hard_rows = [r for r in final['validation'] if r['condition'] == 'stored' and r['n'] in (4,8)]
    require(len(hard_rows) == 8000 and len(vectors['stored_hard']['numeric_correct']) == 1000,'Primary population differs')
    primary.update(examples=len(hard_rows),correct=sum(r['numeric_correct'] for r in hard_rows),
                   endpoint='Stored numeric sum, equal-weight mean of n4/n8',step=FINAL)
    require(math.isclose(primary['accuracy'],primary['correct']/primary['examples'],rel_tol=1e-12,abs_tol=1e-12),'Primary aggregation differs')
    parent_task = parent['parent']['validation']
    parent_contrasts = {metric:old.paired(vectors['stored_hard'][metric],old.task_vector(parent_task,metric=metric))
                        for metric in ('numeric_correct','complete_correct')}
    secondary = {group:{metric:accuracy_interval(vectors[group][metric])
                        for metric in ('numeric_correct','complete_correct','format_valid')}
                 for group in ('calibration','validation')}
    secondary['stored_hard_complete'] = accuracy_interval(vectors['stored_hard']['complete_correct'])
    shortpath = Path('docs/bio_token_repair_results.json')
    require(sources.get(str(shortpath)) == digest(shortpath),'Short-pool context is not frozen')
    short = read(shortpath)
    require(short['status'] == 'completed_and_audited' and short['test_evaluated'] is False,'Invalid short-pool context')
    short_vector = short['arms']['trainable_rows']['validation_vectors']['stored_hard']
    short_context = dict(stored_hard_numeric=old.paired(vectors['stored_hard']['numeric_correct'],short_vector),
        short_pool_fit_accuracy=short['arms']['trainable_rows']['stages']['2000']['fit']['overall']['complete_correct_accuracy'],
        scope='Descriptive cross-study comparison: training population, problem stream and update budget differ. Not an architecture comparison or isolated causal data-size effect.')
    require(fingerprints() == sources,'Frozen inputs changed during audit')
    report = dict(status='completed_and_audited',technical_passed=True,arm=arm,source_sha256=sources,
        audited_files=files,training=training,stages={str(s):v['summary']['summary'] for s,v in stages.items()},
        original_retention=retention,change_from_failed_parent=parent_change,gates=checks,
        primary=primary,secondary_intervals=secondary,validation_vectors=vectors,
        changes_from_failed_parent=parent_contrasts,short_pool_context=short_context,
        predictions_rescored=sum(len(rows) for stage in stages.values() for rows in stage['groups'].values()),
        parent_predictions_rescored=sum(len(rows) for group in parent.values() for rows in group.values()),
        initial_parent_outputs_exact=True,test_evaluated=False,
        scope='Fixed final endpoint; one vanilla model/seed. Calibration n>1 offset lists held out on training people; n1 shares trained targets. Development biographies were pretrained but task identities were held out.')
    if write:
        atomic_json(path,report)
    return report


def results(write=True):
    from experiments.bio_population_repair_spec import ARMS,fingerprints,atomic_json
    require(tuple(ARMS) == ('trainable_rows',),'Population study must remain a single-arm baseline diagnostic')
    sources = fingerprints()
    report = audit_arm(ARMS[0])
    require(fingerprints() == sources,'Frozen inputs changed during synthesis')
    output = dict(status='completed_and_audited',source_sha256=sources,arms={ARMS[0]:report},
        primary=report['primary'],decision=report['gates'],test_evaluated=False,
        automatic_next_study_authorized=False,
        scope='Full-population adaptation with two trainable tied lexical rows. No loop architecture comparison, no automatic next study, no calibration overfit requirement. Person intervals do not establish training-seed robustness.')
    if write:
        atomic_json(Path('docs/bio_population_repair_results.json'),output)
    return output


audit = results

