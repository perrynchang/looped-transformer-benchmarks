"""Independent audit of matched fresh vanilla and two-pass BIO adaptation."""
from collections import defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

import torch

from experiments import bio_addition_repair_audit as old
from experiments.bio_population_repair_audit import (
    METRICS, CONDITIONS, independent_task_score, rescore_rows, summarize,
    person_vector, accuracy_interval,
)


def require(value,message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle]


def make_vectors(groups):
    vectors = {group:{metric:person_vector(groups[group],metric) for metric in METRICS}
               for group in ('calibration','validation')}
    vectors['hard'] = {condition:{metric:old.task_vector(groups['validation'],condition,(4,8),metric)
        for metric in ('numeric_correct','complete_correct','year_correct','date_correct','format_valid')}
        for condition in CONDITIONS}
    vectors['by_condition_length'] = {condition:{str(n):{
        metric:old.task_vector(groups['validation'],condition,(n,),metric)
        for metric in ('numeric_correct','complete_correct','year_correct','date_correct','format_valid')}
        for n in old.LENGTHS} for condition in CONDITIONS}
    return vectors


def arm_diagnostics(validation,retention):
    hard = {condition:(validation[f'{condition}:4']['numeric_correct_accuracy']+
                       validation[f'{condition}:8']['numeric_correct_accuracy'])/2 for condition in CONDITIONS}
    format_accuracy = validation['overall']['format_valid']/validation['overall']['examples']
    return dict(hard_numeric_accuracies=hard,
        floor_flags={k:v < .20 for k,v in hard.items()},ceiling_flags={k:v > .95 for k,v in hard.items()},
        floor_ceiling_scope='Descriptive hard-task mean below20% or above95%; never suppresses the primary estimate',
        development_format_accuracy=format_accuracy,development_format_passed=format_accuracy >= .99,
        original_qa_retained=retention['passes'],
        stored_n1_year_accuracy=validation['stored:1']['year_correct_accuracy'],retrieval_gate_applied=False,
        supplied_date_copy={condition:{str(n):dict(
            full_date_accuracy=validation[f'{condition}:{n}']['date_correct_accuracy'],
            year_accuracy=validation[f'{condition}:{n}']['year_correct_accuracy']) for n in old.LENGTHS}
            for condition in ('supplied_true','supplied_override')},
        copy_scope='Date/year agreement within an EOS-terminated parseable full response; not an independent standalone copying probe')


def comparison_decision(primary,override,arms):
    flags = dict(primary_interval_above_zero=primary['interval95'][0] > 0,
                 practical_primary_gain=primary['difference'] >= .05,
                 override_same_positive_direction=override['difference'] > 0,
                 both_retain_original_qa=all(a['original_retention']['passes'] for a in arms.values()),
                 both_development_formats_pass=all(a['diagnostics']['development_format_passed'] for a in arms.values()))
    return dict(flags=flags,consistent_manipulation_benefit=all(flags.values()),
        observed_primary_gain=primary['difference'],practical_gain_threshold=.05,
        retrieval_gate_applied=False,automatic_next_study_authorized=False,
        scope='Report the primary estimate regardless of these flags. Override corroboration requires positive point direction, not its own significant interval. Person bootstrap is not training-seed uncertainty.')


def initial_common_subgroup(arms,architectures):
    common = set.intersection(*(set(arms[a]['initial_birth_date_correct_people']) for a in architectures))
    conditions = {}
    for condition in CONDITIONS:
        selected = {a:{p:v for p,v in arms[a]['validation_vectors']['hard'][condition]['numeric_correct'].items() if p in common}
                    for a in architectures}
        conditions[condition] = dict(
            accuracies={a:sum(v.values())/len(v) if v else None for a,v in selected.items()},
            loop_minus_vanilla=old.paired(selected[architectures[1]],selected[architectures[0]]) if common else None)
    return dict(people=len(common),person_ids=sorted(common),conditions=conditions,
        scope='Descriptive subgroup selected by both original models answering standard birth-date QA correctly before adaptation. It does not establish equal retrieval after adaptation or inside arithmetic prompts and is not a causal manipulation control.')


def audit_evaluation(directory,architecture,step,sources,corpus):
    from experiments.bio_loop_comparison_spec import INITIAL,digest
    from experiments.bio_loop_comparison_evaluate import task_rows
    from experiments.bio_addition_repair_evaluate import reference_rows
    from experiments.matched_mixed_model import research_config
    directory = Path(directory)
    summary = read(directory/'summary.json')
    modes = ('calibration','validation','qa','bio')
    metadata = dict(status='complete',architecture=architecture,step=step,groups=list(modes),source_sha256=sources,
        smoke=False,limit=None,test_evaluated=False,batch_size=16,task_generation_cap=32,qa_generation_cap=32,
        initial_eos=True,generation_precision='float32',initial_checkpoint_sha256=INITIAL[architecture][1])
    require(all(summary.get(k) == v for k,v in metadata.items()),'Evaluation identity differs')
    require(summary['model_config'] == research_config(architecture).__dict__,'Wrong architecture/native pass configuration')
    runtime = summary['runtime']
    require(runtime['sdpa_backend'] == 'math' and runtime['tf32'] is False and runtime['deterministic_algorithms'] is True,'Inference runtime differs')
    require(digest(summary['checkpoint_path']) == summary['checkpoint_sha256'],'Evaluated checkpoint changed')
    require(set(summary['prediction_sha256']) == {m+'_predictions.jsonl' for m in modes},'Missing prediction group')
    outputs,files = {},{str(directory/'summary.json'):digest(directory/'summary.json')}
    for mode in modes:
        gold = task_rows(mode) if mode in ('calibration','validation') else reference_rows(corpus.tokenizer,mode)
        if mode in ('calibration','validation'):
            people = 200 if mode == 'calibration' else 1000
            require(len(gold) == people*39 and len({r['person_id'] for r in gold}) == people,'Task population differs')
            require(len({r['example_id'] for r in gold}) == len(gold),'Duplicate task example')
            allowed = set(corpus.splits['train' if mode == 'calibration' else 'validation'])
            for row in gold:
                require(row['person_id'] in allowed and row['person_id'] not in corpus.splits['test'],'Forbidden task identity')
                old.validate_task_gold(row,corpus.people[row['person_id']])
                if mode == 'calibration' and row['n'] > 1:
                    require((row['person_id'],tuple(sorted(row['offsets']))) in corpus.reserved,'Unreserved calibration offsets')
        path = directory/(mode+'_predictions.jsonl')
        require(digest(path) == summary['prediction_sha256'][path.name],'Prediction hash differs')
        actual = rescore_rows(lines(path),gold,corpus.tokenizer,mode)
        require(summarize(actual,mode) == summary['summary'][mode] and len(actual) == summary['examples'][mode],'Independent output summary differs')
        outputs[mode] = actual
        files[str(path)] = digest(path)
    return dict(summary=summary,groups=outputs,files=files)


def audit_training(architecture,sources):
    from experiments.bio_loop_comparison_spec import ROOT,FINAL,INPUTS,INITIAL,initial_path,load_initial,digest,learning_rate,canonical
    from experiments.bio_loop_comparison_train import validate_state
    from experiments.bio_loop_comparison_model import protected_state,internal_state,SPECIAL_IDS,make_model,fresh_adapter_digest,state_digest
    from experiments.bio_population_repair_data import Corpus
    root = ROOT/architecture/'training'
    require(digest(initial_path(architecture)) == INITIAL[architecture][1],'Original BIO checkpoint changed')
    initial = torch.load(root/'checkpoint_step0.pt',map_location='cpu',weights_only=False,mmap=True)
    final = torch.load(root/f'checkpoint_step{FINAL}.pt',map_location='cpu',weights_only=False,mmap=True)
    fresh = make_model(architecture,'cpu')
    fresh_values = fresh.state_dict()
    require(initial['model'].keys() == fresh_values.keys() and all(torch.equal(initial['model'][k],v) for k,v in fresh_values.items()),'Step0 is not the deterministic fresh adapter/row initialization')
    fresh_hash = fresh_adapter_digest(fresh)
    del fresh_values,fresh
    original = load_initial(architecture,'cpu')
    original_values = original.state_dict()
    original_hash = state_digest(original_values)
    for state,step in ((initial,0),(final,FINAL)):
        validate_state(state,architecture,research=True)
        require(state['step'] == step and state['source_sha256'] == sources and state['input_sha256'] == digest(INPUTS),'Checkpoint source/step differs')
        require(state['initial_checkpoint_sha256'] == INITIAL[architecture][1] and state['initial_adapter_tensor_sha256'] == fresh_hash,'Wrong BIO/fresh-adapter provenance')
        protected = protected_state(state['model'])
        require(protected.keys() == original_values.keys() and all(torch.equal(protected[k],v) for k,v in original_values.items()),'Own original backbone changed')
        require(state['teacher_tensor_sha256'] == state['base_tensor_sha256'] == original_hash,'Teacher differs from own original BIO model')
        require(torch.equal(state['model']['row_ids'],torch.tensor(SPECIAL_IDS)),'Vocabulary-row identities differ')
        require(torch.equal(protected['wte.weight'],protected['lm_head.weight']),'Original embedding tie differs')
    require(not bool(initial['model']['row_delta'].count_nonzero()),'Initial lexical rows nonzero')
    require(all(not bool(v.count_nonzero()) for k,v in internal_state(initial['model']).items() if k.endswith('.a')),'Initial internal adapter effect nonzero')
    require(all(bool(row.count_nonzero()) for row in final['model']['row_delta']),'An intended vocabulary row never changed')
    require(all(not torch.equal(initial['model'][k],v) for k,v in internal_state(final['model']).items()),'An intended internal adapter never changed')
    require(not initial['optimizer']['state'],'Initial optimizer has inherited moments')
    row_norms = final['model']['row_delta'].norm(dim=1).tolist()
    del original,original_values,protected,initial
    run = read(root/'run.json')
    require(run['contract'] == final['contract'] and run['source_sha256'] == sources,'Run recipe differs')
    files = {str(p):digest(p) for p in (root/'checkpoint_step0.pt',root/f'checkpoint_step{FINAL}.pt',root/'run.json',root/'metrics.jsonl')}
    corpus = Corpus()
    count,chain,counters = audit_training_logs(root/'metrics.jsonl',corpus,FINAL,learning_rate,canonical)
    require(count == FINAL and chain.hex() == final['sample_chain'] and counters == final['counters'],'Final state/log sampling chain differs')
    with (root/'metrics.jsonl').open() as handle:
        for line in handle:
            last = json.loads(line)
    require(all(math.isclose(a,b,rel_tol=1e-5,abs_tol=1e-7) for a,b in zip(last['lexical_row_norms'],row_norms)),'Logged final row norms differ from actual state')
    return dict(status='passed',updates=count,independently_replayed_batches=count,actual_model_optimizer_checked=True,
        original_backbone_exact=True,all_other_embedding_rows_exact=True,fresh_initial_model_exact=True,
        initial_adapter_tensor_sha256=fresh_hash,initial_checkpoint_sha256=INITIAL[architecture][1],
        teacher_original_identity=original_hash,parameter_counts=final['parameter_counts'],
        lexical_delta_norms=row_norms,sample_chain=chain.hex(),counters=counters,
        scope='Fresh adapters and two trainable tied input/output rows; repeated passes share all trainable weights'),files


def audit_training_logs(path,corpus,final_step,learning_rate,canonical):
    count,chain,counters = 0,bytes(32),{}
    with Path(path).open() as handle:
        for line in handle:
            log = json.loads(line);count += 1
            require(log['step'] == count,'Missing/duplicate training update')
            rows,records = corpus.batch(count)
            require(log['batch_sha256'] == hashlib.sha256(canonical([rows,records])).hexdigest(),'Full independent batch replay differs')
            increments,positions = {},defaultdict(int)
            for row,(ids,start) in zip(rows,records):
                kind = 'supplied' if row['condition'].startswith('supplied_') else row['condition']
                positions[kind] += len(ids)-start
                current = increments.setdefault(f'{row["condition"]}:{row["n"]}',dict(examples=0,input_tokens=0,target_tokens=0))
                current['examples'] += 1;current['input_tokens'] += len(ids);current['target_tokens'] += len(ids)-start
                if count in (1,100,101,2000,2001,5000,5001,9999,10000) and kind in ('stored','supplied'):
                    require(row['person_id'] in corpus.splits['train'],'Held-out task person trained')
                    old.validate_task_gold(row,corpus.people[row['person_id']])
                    require(row['n'] == 1 or (row['person_id'],tuple(sorted(row['offsets']))) not in corpus.reserved,'Calibration offsets trained')
            require(log['increments'] == increments and log['target_positions'] == dict(positions),'Token/target counters differ')
            require(set(log['stream_ce']) == {'stored','supplied','qa','bio'} and set(log['stream_kl']) == {'qa','bio'},'Loss streams differ')
            loss = sum(log['stream_ce'].values())+8*log['stream_kl']['qa']+4*log['stream_kl']['bio']
            require(math.isclose(loss,log['loss'],rel_tol=1e-12,abs_tol=1e-12),'Objective coefficients differ')
            require(math.isclose(log['learning_rate'],learning_rate(count),rel_tol=2e-14,abs_tol=2e-19),'Learning rate differs')
            require(all(math.isfinite(v) and v >= -1e-5 for v in [*log['stream_ce'].values(),*log['stream_kl'].values(),log['loss'],log['grad_norm_before_clip']]),'Nonfinite/invalid optimization metric')
            require(len(log['lexical_row_norms']) == 2 and all(math.isfinite(v) and v >= 0 for v in log['lexical_row_norms']),'Invalid lexical norm')
            chain = hashlib.sha256(chain+bytes.fromhex(log['batch_sha256'])).digest()
            for name,increment in increments.items():
                current = counters.setdefault(name,dict(examples=0,input_tokens=0,target_tokens=0))
                for key,value in increment.items():current[key] += value
            require(log['sample_chain'] == chain.hex() and log['counters'] == counters,'Training hash chain differs')
    require(count == final_step,'Training budget incomplete')
    return count,chain,counters


def compare_training_streams(left_path,right_path,expected_updates):
    count = 0
    with Path(left_path).open() as left,Path(right_path).open() as right:
        for a,b in itertools.zip_longest(left,right):
            require(a is not None and b is not None,'Architecture logs have different lengths')
            first,second = json.loads(a),json.loads(b);count += 1
            require(all(first[k] == second[k] for k in ('step','batch_sha256','sample_chain','increments','counters','target_positions','learning_rate')),'Architectures received different semantic/token/update streams')
    require(count == expected_updates,'Comparison stream budget differs')
    return count


def audit_architecture(architecture,write=True):
    from experiments.bio_loop_comparison_spec import ARCHES,ROOT,INPUTS,FINAL,STOPS,INITIAL,fingerprints,digest,atomic_json
    from experiments.bio_population_repair_data import Corpus
    require(architecture in ARCHES,'Unknown comparison architecture')
    sources = fingerprints()
    root = ROOT/architecture
    auditpath = root/'audit.json'
    if auditpath.exists():
        cached = read(auditpath)
        require(cached['status'] == 'completed_and_audited' and cached['source_sha256'] == sources,'Cached audit identity differs')
        require(all(digest(p) == h for p,h in cached['audited_files'].items()),'Cached audited artifact changed')
        return cached
    files = {str(root/f'training/checkpoint_step{s}.pt'):digest(root/f'training/checkpoint_step{s}.pt') for s in STOPS}
    identity = read(root/'identity.json')
    complete = read(root/'complete.json')
    require(set(identity) == {'architecture','input_sha256','initial_sha256','preflight_sha256'}
            and identity['architecture'] == architecture and identity['input_sha256'] == digest(INPUTS)
            and identity['initial_sha256'] == INITIAL[architecture][1]
            and re.fullmatch('[0-9a-f]{64}',identity['preflight_sha256']) is not None,'Wrong run identity')
    require(all(complete.get(k) == v for k,v in identity.items()) and complete.get('status') == 'complete'
            and complete.get('step') == FINAL and complete.get('test_evaluated') is False,'Completion identity differs')
    require(complete['checkpoints'] == {str(s):files[str(root/f'training/checkpoint_step{s}.pt')] for s in STOPS},'Completed milestone hashes differ')
    files.update({str(root/name):digest(root/name) for name in ('identity.json','complete.json')})
    training,more = audit_training(architecture,sources)
    files.update(more)
    corpus = Corpus()
    stages = {}
    for step in STOPS:
        stages[step] = audit_evaluation(root/f'eval_step{step}',architecture,step,sources,corpus)
        require(stages[step]['summary']['checkpoint_sha256'] == files[str(root/f'training/checkpoint_step{step}.pt')],'Wrong milestone checkpoint evaluated')
        require(stages[step]['summary']['parameter_counts'] == training['parameter_counts'],'Evaluation parameter counts differ')
        files.update(stages[step]['files'])
    old.verify_initial_qa(architecture,stages[0]['groups']['qa'])
    initial_qa = stages[0]['groups']['qa']
    final = stages[FINAL]['groups']
    retained = old.retention(initial_qa,final['qa'])
    vectors = make_vectors(final)
    final_summary = stages[FINAL]['summary']['summary']
    diagnostics = arm_diagnostics(final_summary['validation'],retained)
    hard_intervals = {condition:{metric:accuracy_interval(vector) for metric,vector in values.items()}
                      for condition,values in vectors['hard'].items()}
    overall_intervals = {group:{metric:accuracy_interval(vectors[group][metric])
        for metric in ('numeric_correct','complete_correct','format_valid')} for group in ('calibration','validation')}
    require(all(len(vector) == 1000 for values in vectors['hard'].values() for vector in values.values()),'Wrong final person population')
    initial_correct = sorted(r['person_id'] for r in initial_qa if r['attribute'] == 'birth_date' and r['correct'])
    require(len(initial_correct) == len(set(initial_correct)),'Duplicate initial birthdate person')
    curves = {}
    for step,current in stages.items():
        summary = current['summary']['summary']
        curves[str(step)] = dict(
            hard_numeric={c:(summary['validation'][f'{c}:4']['numeric_correct_accuracy']+
                             summary['validation'][f'{c}:8']['numeric_correct_accuracy'])/2 for c in CONDITIONS},
            hard_complete={c:(summary['validation'][f'{c}:4']['complete_correct_accuracy']+
                              summary['validation'][f'{c}:8']['complete_correct_accuracy'])/2 for c in CONDITIONS},
            development_format=summary['validation']['overall']['format_valid_accuracy'],
            overall_qa=summary['qa']['overall'],birth_date_qa=summary['qa']['birth_date'])
    require(fingerprints() == sources,'Frozen inputs changed during architecture audit')
    report = dict(status='completed_and_audited',technical_passed=True,architecture=architecture,source_sha256=sources,
        audited_files=files,training=training,run_identity=identity,
        stages={str(s):v['summary']['summary'] for s,v in stages.items()},learning_curves=curves,
        original_retention=retained,diagnostics=diagnostics,validation_vectors=vectors,
        hard_intervals=hard_intervals,overall_intervals=overall_intervals,
        initial_birth_date_correct_people=initial_correct,initial_factual_outputs_exact=True,
        predictions_rescored=sum(len(rows) for current in stages.values() for rows in current['groups'].values()),
        test_evaluated=False,
        scope='Own original BIO teacher/baseline; fresh matched adaptation. Supplied-date scores measure arithmetic with facts provided, while stored scores also require fact retrieval. Calibration uses training people and held-out n>1 offset lists; n1 shares trained targets.')
    if write:
        atomic_json(auditpath,report)
    return report


def comparison_contrasts(arms,architectures):
    vanilla,loop = architectures
    left,right = arms[loop]['validation_vectors'],arms[vanilla]['validation_vectors']
    hard = {condition:{metric:old.paired(left['hard'][condition][metric],right['hard'][condition][metric])
                        for metric in left['hard'][condition]} for condition in CONDITIONS}
    length = {condition:{str(n):{metric:old.paired(left['by_condition_length'][condition][str(n)][metric],
                                                 right['by_condition_length'][condition][str(n)][metric])
                               for metric in left['by_condition_length'][condition][str(n)]}
                        for n in old.LENGTHS} for condition in CONDITIONS}
    overall = {group:{metric:old.paired(left[group][metric],right[group][metric]) for metric in METRICS}
               for group in ('calibration','validation')}
    return dict(hard=hard,by_condition_length=length,overall=overall)


def primary_result(contrasts,arms,architectures,step):
    result = dict(contrasts['hard']['supplied_true']['numeric_correct'],
        endpoint='Final loop-minus-vanilla supplied_true numeric sum, equal mean of n4/n8',
        step=step,examples_per_architecture=8000,
        accuracies={a:arms[a]['diagnostics']['hard_numeric_accuracies']['supplied_true'] for a in architectures})
    require(math.isclose(result['difference'],result['accuracies'][architectures[1]]-result['accuracies'][architectures[0]],
                         rel_tol=1e-12,abs_tol=1e-12),'Primary population aggregation differs')
    return result


def results(write=True):
    from experiments.bio_loop_comparison_spec import ARCHES,ROOT,FINAL,fingerprints,atomic_json
    require(tuple(ARCHES) == ('vanilla_6_w384','loop_6x2_w384'),'Comparison architectures changed')
    sources = fingerprints()
    arms = {a:audit_architecture(a) for a in ARCHES}
    vanilla,loop = ARCHES
    require(arms[vanilla]['training']['initial_adapter_tensor_sha256'] == arms[loop]['training']['initial_adapter_tensor_sha256'],'Fresh initial adapters differ between architectures')
    require(arms[vanilla]['training']['parameter_counts'] == arms[loop]['training']['parameter_counts'],'Unique parameter counts are not matched')
    compare_training_streams(ROOT/vanilla/'training/metrics.jsonl',ROOT/loop/'training/metrics.jsonl',FINAL)
    require(arms[vanilla]['training']['sample_chain'] == arms[loop]['training']['sample_chain']
            and arms[vanilla]['training']['counters'] == arms[loop]['training']['counters'],'Training stream aggregate differs')
    contrasts = comparison_contrasts(arms,ARCHES)
    primary = primary_result(contrasts,arms,ARCHES,FINAL)
    override = contrasts['hard']['supplied_override']['numeric_correct']
    decision = comparison_decision(primary,override,arms)
    common = initial_common_subgroup(arms,ARCHES)
    require(fingerprints() == sources,'Frozen inputs changed during comparison synthesis')
    report = dict(status='completed_and_audited',source_sha256=sources,architectures=list(ARCHES),arms=arms,
        primary=primary,mandatory_override_control=override,contrasts_loop_minus_vanilla=contrasts,
        decision=decision,common_initial_birthdate_subgroup=common,
        initial_adapter_tensors_exact=True,training_streams_exact=True,test_evaluated=False,
        automatic_next_study_authorized=False,
        scope='Matched unique parameters, initialization of new adapters, examples, tokens and updates; loop uses more computation. One training seed, reused development benchmark, person bootstrap not seed robustness, unadjusted secondary intervals. Initial knowledge/backbones differ by architecture; no claim of isolated latent manipulation.')
    if write:
        atomic_json(Path('docs/bio_loop_comparison_results.json'),report)
    return report


audit = results

