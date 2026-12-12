"""Independent saved-output, retention, training-stream and comparison audit."""
from collections import Counter, defaultdict
from datetime import date, datetime
import hashlib
import json
import math
from pathlib import Path
import re
import tarfile

import numpy as np
import torch

ATTRIBUTES = ('birth_date', 'birth_city', 'university', 'major', 'employer', 'company_city')
CONDITIONS = ('stored', 'supplied_true', 'supplied_override')
LENGTHS = (1, 2, 4, 8)
METRICS = ('correct', 'numeric_correct', 'date_correct', 'year_correct',
           'joint_correct', 'year_joint_correct', 'operation_consistent', 'format_valid')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def norm(text):
    text = text.strip()
    return (text[:-1].rstrip() if text.endswith('.') else text).casefold()


def independent_task_score(row, text, finish):
    """Reparse without using the evaluator's parser or stored score flags."""
    parts = text.strip().split('\n')
    parsed_date = number = None
    strict = False
    if len(parts) == 2 and parts[0].lower().startswith('birth date: ') and parts[1].lower().startswith('answer: '):
        first = parts[0][12:].rstrip(' \t')
        numeric = parts[1][8:]
        if first.endswith('.') and re.fullmatch('[A-Za-z]+ [0-9]{1,2}, [0-9]{4}', first[:-1]) and re.fullmatch('[0-9 ]+', numeric):
            digits = numeric.replace(' ', '')
            if re.fullmatch('[1-9][0-9]{3}', digits):
                try:
                    parsed_date = datetime.strptime(first[:-1], '%B %d, %Y').date()
                    number = int(digits)
                except ValueError:
                    parsed_date = None
                if parsed_date is not None:
                    rendered_date = f'{parsed_date.strftime("%B")} {parsed_date.day}, {parsed_date.year}'
                    strict = text.strip() == f'Birth date: {rendered_date}.\nAnswer: {" ".join(digits)}'
    usable = parsed_date is not None and finish == 'eos'
    correct_number = bool(usable and number == row['sum'])
    correct_date = bool(usable and norm(rendered_date) == norm(row['birth_date']))
    correct_year = bool(usable and parsed_date.year == row['year'])
    return dict(correct=bool(correct_number and strict), numeric_correct=correct_number,
                date_correct=correct_date, year_correct=correct_year,
                joint_correct=bool(correct_number and correct_date),
                year_joint_correct=bool(correct_number and correct_year),
                operation_consistent=bool(usable and number == parsed_date.year+sum(row['offsets'])),
                format_valid=bool(usable and strict),
                parsed_year=None if parsed_date is None else parsed_date.year, parsed_sum=number)


def validate_task_gold(row, person):
    offsets = row['offsets']
    require(row['condition'] in CONDITIONS and row['n'] in LENGTHS and row['length'] == row['n'], 'Task identity differs')
    require(len(offsets)+1 == row['n'] and all(type(v) is int and 0 <= v <= 99 for v in offsets), 'Invalid arithmetic offsets')
    require(person['person_id'] == row['person_id'] and row['actual_year'] == person['birth_year'], 'Task person/year differs')
    actual_date = date(person['birth_year'], person['birth_month'], person['birth_day'])
    actual = f'{actual_date.strftime("%B")} {actual_date.day}, {actual_date.year}'
    require(actual == person['birth_date'] == row['actual_date'], 'Source birthday differs')
    year = row['year']
    require(type(year) is int and 1900 <= year <= 2099, 'Invalid supplied year')
    require((year != person['birth_year']) == (row['condition'] == 'supplied_override'), 'Override condition differs')
    expected_date = date(year, person['birth_month'], person['birth_day'])
    expected = f'{expected_date.strftime("%B")} {expected_date.day}, {year}'
    total = year+sum(offsets)
    require(row['birth_date'] == expected and row['sum'] == total and row['answer'] == str(total), 'Incorrect date or arithmetic label')
    date_line = 'retrieve from the biography.' if row['condition'] == 'stored' else expected+'. Use this stated birth date.'
    offset_line = ' + '.join(' '.join(f'{n:02d}') for n in offsets) if offsets else 'none'
    prompt = (f'Person: {person["full_name"]}\nBirth date: {date_line}\nOffsets: {offset_line}\n'
              'State the full birth date, then add its year and all offsets. '
              'Write the sum with spaces between digits.\nResponse:')
    completion = f' Birth date: {expected}.\nAnswer: {" ".join(str(total))}'
    require(row['prompt'] == prompt and row['completion'] == completion, 'Prompt/target differs from independent reconstruction')


def rescore_rows(actual, expected, tokenizer, mode):
    require(len(actual) == len(expected) and bool(expected), 'Wrong evaluation population size')
    rescored = []
    for i, (row, gold) in enumerate(zip(actual, expected)):
        public = {k: v for k, v in gold.items() if k not in ('prompt_ids', 'target_ids')}
        require(all(k in row and row[k] == v for k, v in public.items()), 'Prediction metadata differs from source/order')
        if mode == 'bio':
            cap = max(len(r['target_ids']) for r in expected[(i//16)*16:(i//16+1)*16])
            target_count = len(gold['target_ids'])
        elif mode == 'qa':
            cap, target_count = 32, len(gold['target_ids'])+1
        else:
            cap = 32
            prompt = tokenizer.encode(gold['prompt']).ids
            whole = tokenizer.encode(gold['prompt']+gold['completion']).ids
            require(whole[:len(prompt)] == prompt, 'Tokenizer prompt boundary differs')
            target_count = len(whole)-len(prompt)+1
        require(row['generation_cap'] == cap and row['target_tokens'] == target_count, 'Generation cap/target metadata differs')
        ids, finish = row['generated_ids'], row['finish_reason']
        require(isinstance(ids, list) and 0 < len(ids) <= cap and all(type(t) is int and 0 <= t < 50257 for t in ids), 'Invalid generated IDs')
        if finish == 'eos':
            require(ids[-1] == 50256 and 50256 not in ids[:-1], 'Invalid EOS termination')
            body = ids[:-1]
        else:
            require(finish == 'token_limit' and len(ids) == cap and 50256 not in ids, 'Invalid token-limit termination')
            body = ids
        text = tokenizer.decode(body, skip_special_tokens=False)
        require(text == row['generated_text'], 'Saved text does not decode from IDs')
        if mode == 'task':
            metrics = independent_task_score(gold, text, finish)
        elif mode == 'qa':
            metrics = dict(correct=finish == 'eos' and norm(text) == norm(gold['answer']))
        else:
            metrics = dict(correct=ids[:target_count] == gold['target_ids'])
        require(all(row.get(k) == v and (type(row[k]) is bool if type(v) is bool else True)
                    for k, v in metrics.items()), 'Saved scores differ from independent evaluation')
        rescored.append({**row, **metrics})
    return rescored


def summarize(rows, mode):
    groups = defaultdict(list)
    for row in rows:
        if mode == 'task':
            groups[f'{row["condition"]}:{row["n"]}'].append(row)
        elif mode == 'qa':
            groups['overall'].append(row)
            groups[row['attribute']].append(row)
        else:
            groups[row['partition']+':'+row['condition']].append(row)
    output = {}
    for name, group in sorted(groups.items()):
        current = dict(examples=len(group), finishes=dict(sorted(Counter(r['finish_reason'] for r in group).items())))
        if mode == 'task':
            for metric in METRICS:
                current[metric] = sum(r[metric] for r in group)
                current[metric+'_accuracy'] = current[metric]/len(group)
        else:
            current['correct'] = sum(r['correct'] for r in group)
            current['accuracy'] = current['correct']/len(group)
        output[name] = current
    return output


def paired(left, right, draws=5000, seed=5117):
    require(left.keys() == right.keys() and bool(left), 'Paired populations differ or are empty')
    ids = sorted(left)
    delta = np.array([left[p]-right[p] for p in ids], dtype=np.float64)
    require(np.isfinite(delta).all() and all(0 <= v <= 1 for v in [*left.values(), *right.values()]), 'Invalid person scores')
    rng = np.random.default_rng(seed)
    boot = []
    for begin in range(0, draws, 128):
        indices = rng.integers(0, len(ids), size=(min(128, draws-begin), len(ids)))
        boot.extend(delta[indices].mean(1).tolist())
    return dict(difference=float(delta.mean()), interval95=np.quantile(boot, [.025, .975]).tolist(),
                people=len(ids), draws=draws, seed=seed, resampling_unit='person', training_seeds=1,
                scope='Paired person variation for fixed models, not training-seed uncertainty')


def task_vector(rows, condition='stored', lengths=(4, 8), metric='numeric_correct'):
    grouped = defaultdict(list)
    for row in rows:
        if row['condition'] == condition and row['n'] in lengths:
            grouped[row['person_id']].append(int(row[metric]))
    count = sum(1 if n == 1 else 4 for n in lengths)
    require(grouped and all(len(v) == count for v in grouped.values()), 'Incomplete person task cluster')
    return {p: sum(v)/len(v) for p, v in grouped.items()}


def qa_vector(rows, attribute=None):
    grouped = defaultdict(dict)
    for row in rows:
        if attribute is None or row['attribute'] == attribute:
            require(row['attribute'] not in grouped[row['person_id']], 'Duplicate factual QA')
            grouped[row['person_id']][row['attribute']] = int(row['correct'])
    expected = set(ATTRIBUTES) if attribute is None else {attribute}
    require(grouped and all(set(v) == expected for v in grouped.values()), 'Incomplete factual-QA person')
    return {p: sum(v.values())/len(v) for p, v in grouped.items()}


def retention(initial, final):
    before, after = summarize(initial, 'qa'), summarize(final, 'qa')
    report = {}
    for attribute in ('overall', *ATTRIBUTES):
        selected = None if attribute == 'overall' else attribute
        old, new = qa_vector(initial, selected), qa_vector(final, selected)
        require(old.keys() == new.keys(), 'Retention people differ')
        report[attribute] = dict(initial=before[attribute], final=after[attribute], change=paired(new, old),
            passes=after[attribute]['correct'] >= before[attribute]['correct']-.05*before[attribute]['examples'])
    report['passes'] = all(report[k]['passes'] for k in ('overall', 'birth_date'))
    return report


def pilot_gates(task_summary, factual_retention):
    value = lambda c, n, m: task_summary[f'{c}:{n}'][m+'_accuracy']
    supplied = {n: value('supplied_true', n, 'numeric_correct') for n in (4, 8)}
    hard_mean = (value('stored', 4, 'numeric_correct')+value('stored', 8, 'numeric_correct'))/2
    checks = dict(stored_n1_year=value('stored', 1, 'year_correct') >= .90,
                  supplied_n2=value('supplied_true', 2, 'numeric_correct') >= .90,
                  informative_supplied_hard=any(.20 <= v <= .95 for v in supplied.values()),
                  stored_hard_mean=hard_mean >= .10,
                  overall_qa_retained=factual_retention['overall']['passes'],
                  birth_date_qa_retained=factual_retention['birth_date']['passes'])
    return dict(checks=checks, passed=all(checks.values()), stored_hard_mean=hard_mean,
                stored_n1_year=value('stored', 1, 'year_correct'),
                supplied_n2=value('supplied_true', 2, 'numeric_correct'), supplied_hard=supplied,
                scope='Fixed final development gate; training calibration cannot substitute for held-out task-identity performance')


def audit_evaluation(directory, arch, step, partition, include_references, sources):
    from experiments.bio_addition_repair_spec import SOURCE, COUNTS, ADAPTER_COUNTS, PASSES, digest
    from experiments.bio_addition_repair_data import Corpus, load_rows
    from experiments.bio_addition_repair_evaluate import reference_rows
    from experiments.matched_mixed_model import research_config
    directory = Path(directory)
    summary = read(directory/'summary.json')
    expected_meta = dict(status='complete', architecture=arch, step=step, partition=partition,
        include_references=include_references, source_sha256=sources, smoke=False, limit=None,
        test_evaluated=False, parameter_count=COUNTS[arch], adapter_parameter_count=ADAPTER_COUNTS[arch],
        batch_size=16, task_generation_cap=32, qa_generation_cap=32, initial_eos=True, generation_precision='float32')
    require(all(summary.get(k) == v for k, v in expected_meta.items()), 'Evaluation metadata differs')
    runtime = summary['runtime']
    require(runtime.get('sdpa_backend') == 'math' and runtime.get('tf32') is False
            and runtime.get('deterministic_algorithms') is True, 'Evaluation runtime differs')
    require(summary['model_config'] == research_config(arch).__dict__
            and summary['model_config'].get('repetitions', 1) == PASSES[arch], 'Wrong inference model configuration')
    require(digest(summary['checkpoint_path']) == summary['checkpoint_sha256'], 'Evaluated checkpoint changed')
    corpus = Corpus()
    expected = dict(task=load_rows(partition))
    entities = {r['person_id']: r for r in lines(SOURCE/'entities.jsonl')}
    splits = read(SOURCE/'splits.json')
    allowed = set(splits['validation'] if partition == 'validation' else splits['train'])
    for row in expected['task']:
        require(row['person_id'] in allowed and row['person_id'] not in splits['test'], 'Forbidden task person')
        validate_task_gold(row, entities[row['person_id']])
    expected_people = 1000 if partition == 'validation' else 200
    require(len(expected['task']) == expected_people*39 and len({r['person_id'] for r in expected['task']}) == expected_people,
            'Wrong task population')
    require(len({r['example_id'] for r in expected['task']}) == len(expected['task']), 'Duplicate task IDs')
    if include_references:
        expected.update({mode: reference_rows(corpus.tokenizer, mode) for mode in ('qa', 'bio')})
    require(set(summary['prediction_sha256']) == {m+'_predictions.jsonl' for m in expected}, 'Missing/unexpected prediction group')
    groups, files = {}, {str(directory/'summary.json'): digest(directory/'summary.json')}
    for mode, gold in expected.items():
        path = directory/(mode+'_predictions.jsonl')
        require(digest(path) == summary['prediction_sha256'][path.name], 'Predictions hash differs')
        actual = rescore_rows(lines(path), gold, corpus.tokenizer, mode)
        require(summarize(actual, mode) == summary['summary'][mode], 'Summary differs from independent scores')
        require(summary['examples'][mode] == len(actual), 'Summary count differs')
        groups[mode] = actual
        files[str(path)] = digest(path)
    return dict(summary=summary, groups=groups, files=files)


def audit_training(arch, sources):
    from experiments.bio_addition_repair_spec import ROOT, FINAL, INPUTS, load_initial, digest, learning_rate, canonical
    from experiments.bio_addition_repair_train import validate_state, protected_state, state_digest
    from experiments.bio_addition_repair_data import Corpus
    root = ROOT/arch/'training'
    checkpoint = root/f'checkpoint_step{FINAL}.pt'
    initial_path = root/'checkpoint_step0.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    initial = torch.load(initial_path, map_location='cpu', weights_only=False, mmap=True)
    for current, step in ((initial, 0), (state, FINAL)):
        validate_state(current, arch, research=True)
        require(current['step'] == step and current['source_sha256'] == sources and current['input_sha256'] == digest(INPUTS), 'Training state identity differs')
    original = load_initial(arch, 'cpu')
    original_values = original.state_dict()
    require(state_digest(original_values) == state['base_tensor_sha256'] == initial['base_tensor_sha256'], 'Original pretrained base differs')
    for current in (initial, state):
        protected = protected_state(current['model'])
        require(protected.keys() == original_values.keys() and all(torch.equal(protected[k], v) for k, v in original_values.items()), 'Frozen original tensor changed')
        require(torch.equal(protected['wte.weight'], protected['lm_head.weight']), 'Embedding tie values differ')
    adapters = [k for k in state['model'] if '.delta.' in k]
    require(all(torch.count_nonzero(initial['model'][k]) == 0 for k in adapters if k.endswith('.delta.a')), 'Initial adapter output not zero')
    require(all(not torch.equal(initial['model'][k], state['model'][k]) for k in adapters), 'An intended adapter tensor never changed')
    del original, original_values, protected, initial
    files = {str(p): digest(p) for p in (checkpoint, initial_path, root/'run.json', root/'metrics.jsonl')}
    run = read(root/'run.json')
    require(run['contract'] == state['contract'] and run['source_sha256'] == sources, 'Run contract differs')
    # The first arm independently regenerates all token batches. Later arms must
    # exactly match that audited stream, with fresh boundary/random token checks.
    baseline = ROOT/'vanilla_6_w384'
    baseline_log = None
    if arch != 'vanilla_6_w384':
        prior = read(baseline/'audit.json')
        require(prior['technical_passed'] and prior['source_sha256'] == sources, 'Audited vanilla stream unavailable')
        path = baseline/'training/metrics.jsonl'
        require(digest(path) == prior['audited_files'][str(path)], 'Audited baseline stream changed')
        baseline_log = path.open()
    selected = {1, 2, 999, 1000, 1001, 9999, 10000, 10001, 49999, 50000, 89999, 90000, 90001, 99999, 100000}
    selected.update(np.random.default_rng(5118).integers(1, FINAL+1, size=32).tolist())
    corpus = Corpus()
    chain, counters, count = bytes(32), {}, 0
    with (root/'metrics.jsonl').open() as handle:
        log_lines = (json.loads(line) for line in handle)
        # Process this stream below while its file is open.
        log_records = _audit_training_logs(log_lines, baseline_log, corpus, selected, FINAL,
                                          learning_rate, canonical, arch)
    count, chain, counters = log_records
    if baseline_log is not None:
        require(baseline_log.readline() == '', 'Baseline has extra updates')
        baseline_log.close()
    require(count == FINAL and chain.hex() == state['sample_chain'] and counters == state['counters'], 'Final training state/log differs')
    report = dict(status='passed', updates=count, original_base_exact=True, frozen_embedding_exact=True,
                  actual_model_optimizer_checked=True, teacher_original_identity=state['teacher_tensor_sha256'],
                  independently_token_replayed_updates=FINAL if arch == 'vanilla_6_w384' else len(selected),
                  audited_baseline_all_update_match=arch != 'vanilla_6_w384', sample_chain=chain.hex(), counters=counters,
                  parameter_counts=state['parameter_counts'])
    del state
    return report, files


def _audit_training_logs(log_lines, baseline_log, corpus, selected, final_step, learning_rate, canonical, arch):
    chain, counters, count = bytes(32), {}, 0
    train_ids, validation_ids = set(corpus.splits['train']), set(corpus.splits['validation'])
    for log in log_lines:
        count += 1
        require(log['step'] == count, 'Missing/duplicated training step')
        if baseline_log is not None:
            reference = json.loads(next(baseline_log))
            require(all(log[k] == reference[k] for k in ('step', 'batch_sha256', 'sample_chain', 'increments', 'counters', 'target_positions')),
                    'Architectures received different semantic/token streams')
        if baseline_log is None or count in selected:
            rows, records = corpus.batch(count)
            batch_hash = hashlib.sha256(canonical([rows, records])).hexdigest()
            increments = {}
            positions = defaultdict(int)
            for row, (ids, start) in zip(rows, records):
                kind = 'supplied' if row['condition'].startswith('supplied_') else row['condition']
                positions[kind] += len(ids)-start
                key = f'{row["condition"]}:{row["n"]}'
                increment = increments.setdefault(key, dict(examples=0, input_tokens=0, target_tokens=0))
                increment['examples'] += 1
                increment['input_tokens'] += len(ids)
                increment['target_tokens'] += len(ids)-start
                if count in selected:
                    require(row['person_id'] in train_ids | validation_ids, 'Training uses a reserved person')
                    if kind in ('stored', 'supplied'):
                        require(row['person_id'] in train_ids and row['partition'] == 'train', 'Task training includes held-out identities')
                        validate_task_gold(row, corpus.people[row['person_id']])
                        canonical_key = (row['person_id'], tuple(sorted(row['offsets'])))
                        require(row['n'] == 1 or canonical_key not in corpus.reserved, 'Calibration problem entered training')
                    elif kind == 'qa':
                        require(row['person_id'] in train_ids and row['partition'] == 'train', 'Held-out QA enters training/teacher')
                        original = corpus.qa['train'][row['source_record_index']]
                        require(all(row[k] == original[k] for k in ('person_id', 'attribute', 'prompt', 'completion', 'answer'))
                                and row['source_example_id'] == original['example_id'], 'QA replay source differs')
                    else:
                        original = corpus.bio[row['replay_record_index']]
                        require(all(row[k] == original[k] for k in ('person_id', 'variant', 'source_record_index', 'completion'))
                                and row['source_example_id'] == original['example_id'], 'BIO replay source differs')
            require(log['batch_sha256'] == batch_hash and log['increments'] == increments and log['target_positions'] == dict(positions),
                    'Independent token/target replay differs')
        require(math.isclose(log['learning_rate'], learning_rate(count), rel_tol=2e-14, abs_tol=2e-19), 'Learning rate differs')
        require(set(log['stream_ce']) == {'stored', 'supplied', 'qa', 'bio'} and set(log['stream_kl']) == {'qa', 'bio'}, 'Loss streams differ')
        loss = sum(log['stream_ce'].values())+8*log['stream_kl']['qa']+4*log['stream_kl']['bio']
        require(math.isclose(log['loss'], loss, rel_tol=1e-12, abs_tol=1e-12), 'Loss weighting differs')
        require(all(math.isfinite(v) and v >= -1e-5 for v in [*log['stream_ce'].values(), *log['stream_kl'].values(), log['loss'], log['grad_norm_before_clip']]), 'Nonfinite/invalid optimization metric')
        chain = hashlib.sha256(chain+bytes.fromhex(log['batch_sha256'])).digest()
        for name, increment in log['increments'].items():
            running = counters.setdefault(name, dict(examples=0, input_tokens=0, target_tokens=0))
            for metric, value in increment.items():
                require(type(value) is int and value >= 0, 'Invalid stream counter')
                running[metric] += value
        require(log['sample_chain'] == chain.hex() and log['counters'] == counters, 'Training hash chain/counters differ')
        if count % 10000 == 0:
            print(json.dumps(dict(audited_training=arch, updates=count, replay='full' if baseline_log is None else 'matched_audited_baseline')), flush=True)
    require(count == final_step, 'Training log is incomplete')
    return count, chain, counters


def verify_initial_qa(arch, actual):
    from experiments.bio_addition_repair_spec import digest
    reference = read('docs/completion_suite_inputs.json')['pretraining_references'][arch]
    require(digest(reference['archive']) == reference['archive_sha256'], 'Original factual reference archive changed')
    with tarfile.open(reference['archive']) as archive:
        rows = [json.loads(line) for line in archive.extractfile(reference['root']+'/qa_step37384/predictions.jsonl').read().splitlines()]
    rows = [r for r in rows if r['partition'] == 'validation']
    require(len(rows) == len(actual) == 6000, 'Original factual-QA population differs')
    for row, old in zip(actual, rows):
        require(all(row[k] == old[k] for k in ('person_id', 'attribute', 'prompt', 'answer', 'generated_ids', 'generated_text', 'finish_reason', 'correct')),
                'Initial factual outputs do not reproduce original checkpoint')


def audit_completion(root, arch, input_sha256, stops, segments, digest):
    """Bind every completed segment and frozen milestone to its run identity."""
    root = Path(root)
    identity = read(root/'identity.json')
    require(set(identity) == {'architecture', 'input_sha256', 'preflight_sha256'}
            and identity['architecture'] == arch and identity['input_sha256'] == input_sha256,
            'Run identity differs from frozen protocol')
    require(isinstance(identity['preflight_sha256'], str) and re.fullmatch('[0-9a-f]{64}', identity['preflight_sha256']), 'Invalid preflight identity')
    complete = read(root/'complete.json')
    require(complete.get('status') == 'complete' and complete.get('step') == 100000
            and complete.get('test_evaluated') is False and all(complete.get(k) == v for k, v in identity.items()),
            'Run completion differs from frozen identity')
    files = {str(root/name): digest(root/name) for name in ('identity.json', 'complete.json')}
    checkpoints = {str(step): digest(root/f'training/checkpoint_step{step}.pt') for step in stops}
    require(complete['checkpoints'] == checkpoints, 'Fixed milestone hashes differ from completion')
    files.update({str(root/f'training/checkpoint_step{step}.pt'): h for step, h in checkpoints.items()})
    for index, step in enumerate(segments):
        path = root/f'segment_{index}.json'
        receipt = read(path)
        checkpoint = root/f'training/checkpoint_step{step}.pt'
        require(receipt.get('status') == 'complete' and receipt.get('segment') == index
                and receipt.get('step') == step and receipt.get('test_evaluated') is False
                and all(receipt.get(k) == v for k, v in identity.items()), 'Segment receipt differs from run identity')
        require(receipt['checkpoint_sha256'] == digest(checkpoint), 'Segment checkpoint changed')
        files[str(path)], files[str(checkpoint)] = digest(path), digest(checkpoint)
    return identity, files


def audit_architecture(arch, write=True):
    from experiments.bio_addition_repair_spec import ARCHES, ROOT, FINAL, STOPS, SEGMENTS, INPUTS, fingerprints, digest, atomic_json
    require(arch in ARCHES, 'Unknown architecture')
    sources = fingerprints()
    root = ROOT/arch
    auditpath = root/'audit.json'
    if auditpath.exists():
        cached = read(auditpath)
        require(cached['status'] == 'completed_and_audited' and cached['source_sha256'] == sources, 'Cached audit identity differs')
        for name, value in cached['audited_files'].items():
            require(digest(name) == value, 'Cached audit artifact changed: '+name)
        return cached
    identity, files = audit_completion(root, arch, digest(INPUTS), STOPS, SEGMENTS, digest)
    training, training_files = audit_training(arch, sources)
    files.update(training_files)
    stages = {}
    for step in (0, FINAL):
        stages[step] = audit_evaluation(root/f'eval_step{step}', arch, step, 'validation', True, sources)
        require(stages[step]['summary']['checkpoint_sha256'] == files[str(root/f'training/checkpoint_step{step}.pt')], 'Evaluation used wrong training checkpoint')
        files.update(stages[step]['files'])
    calibration = audit_evaluation(root/f'calibration_step{FINAL}', arch, FINAL, 'calibration', False, sources)
    require(calibration['summary']['checkpoint_sha256'] == stages[FINAL]['summary']['checkpoint_sha256'], 'Calibration used another checkpoint')
    files.update(calibration['files'])
    verify_initial_qa(arch, stages[0]['groups']['qa'])
    final = stages[FINAL]['groups']
    retained = retention(stages[0]['groups']['qa'], final['qa'])
    gates = pilot_gates(stages[FINAL]['summary']['summary']['task'], retained)
    vectors = {condition: {str(n): {metric: task_vector(final['task'], condition, (n,), metric)
                 for metric in ('correct', 'numeric_correct', 'year_correct', 'date_correct', 'joint_correct')}
                 for n in LENGTHS} for condition in CONDITIONS}
    vectors['stored_hard'] = {metric: task_vector(final['task'], metric=metric) for metric in ('correct', 'numeric_correct')}
    require(fingerprints() == sources, 'Frozen inputs changed during audit')
    report = dict(status='completed_and_audited', technical_passed=True, architecture=arch,
                  source_sha256=sources, training=training, audited_files=files,
                  initial=stages[0]['summary']['summary'], final=stages[FINAL]['summary']['summary'],
                  calibration=calibration['summary']['summary'], retention=retained,
                  run_identity=identity,
                  gates=gates['checks'], pilot_gate_passed=gates['passed'], gate_details=gates,
                  validation_vectors=vectors,
                  predictions_rescored=sum(len(v) for x in stages.values() for v in x['groups'].values())+len(calibration['groups']['task']),
                  test_evaluated=False, initial_factual_outputs_exact=True,
                  scope='Single-seed development; explicit full-date output precedes the sum. Not evidence that looping replaces fact generation or isolates internal manipulation.')
    if write:
        atomic_json(auditpath, report)
    return report


def results(arches=None, write=True):
    from experiments.bio_addition_repair_spec import ARCHES, fingerprints, atomic_json
    arches = tuple(ARCHES if arches is None else arches)
    require(arches in (ARCHES, ARCHES[:1]), 'Only the vanilla pilot or complete comparison may be summarized')
    sources = fingerprints()
    arms = {arch: audit_architecture(arch) for arch in arches}
    contrasts, primary, conditional = {}, None, None
    decision = dict(pilot_passed=arms[ARCHES[0]]['pilot_gate_passed'], useful_loop_gain=None,
                    pure_manipulation_causally_isolated=False, training_seed_robustness_established=False)
    if len(arches) == 3:
        a, b, c = ARCHES
        for left, right in ((b, a), (c, a), (b, c)):
            lvec, rvec = arms[left]['validation_vectors'], arms[right]['validation_vectors']
            current = dict(primary=paired(lvec['stored_hard']['numeric_correct'], rvec['stored_hard']['numeric_correct']),
                           strict=paired(lvec['stored_hard']['correct'], rvec['stored_hard']['correct']), conditions={})
            for condition in CONDITIONS:
                current['conditions'][condition] = {str(n): paired(lvec[condition][str(n)]['numeric_correct'], rvec[condition][str(n)]['numeric_correct']) for n in LENGTHS}
            contrasts[left+'_minus_'+right] = current
        primary = contrasts[b+'_minus_'+a]['primary']
        retained = all(arms[arch]['retention']['passes'] for arch in (a, b))
        decision.update(useful_loop_gain=primary['difference'] >= .05 and primary['interval95'][0] > 0 and retained,
                        compared_models_retain_qa=retained)
        sets = [{pid for pid, value in arms[arch]['validation_vectors']['stored']['1']['year_correct'].items() if value == 1} for arch in ARCHES]
        common = set.intersection(*sets)
        selected = {arch: {p: v for p, v in arms[arch]['validation_vectors']['stored_hard']['numeric_correct'].items() if p in common} for arch in ARCHES}
        conditional = dict(people=len(common), person_ids=sorted(common),
                           accuracies={arch: sum(v.values())/len(v) if v else None for arch, v in selected.items()},
                           loop_minus_vanilla=paired(selected[b], selected[a]) if common else None,
                           scope='Outcome-conditioned common final n1-year-correct people; standalone emitted year does not prove equal retrieval inside longer problems')
    require(fingerprints() == sources, 'Frozen inputs changed during synthesis')
    report = dict(status='completed_and_audited' if len(arches) == 3 else 'pilot_completed_and_audited',
                  source_sha256=sources, architectures=list(arches), arms=arms, primary=primary,
                  contrasts=contrasts, conditional_retrieval=conditional, decision=decision,
                  test_evaluated=False, primary_endpoint='Stored numeric sum, equal-weight mean of n4/n8',
                  scope='Fixed final checkpoint; one seed; development data; unadjusted secondary intervals; parameter matched is not compute matched; fact-first intermediates are supervised')
    if write:
        atomic_json(Path('docs/bio_addition_repair_results.json'), report)
    return report


audit = results
