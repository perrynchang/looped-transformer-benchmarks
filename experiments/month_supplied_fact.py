"""Fixed evaluation-only supplied-month controls for three direct adapters."""
from collections import Counter
import json
import os
from pathlib import Path
import time
import torch
from tokenizers import Tokenizer
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json
from experiments.evaluate import greedy_generate, normalize_answer, score_completion
from experiments.manipulation_pilot_data import TaskRecords
from experiments.manipulation_pilot_scoring import metadata
from experiments.month_architecture_runtime import SOURCE, TOKENS, fingerprints
from experiments.month_architecture_spec import digest, training_sample_ids

ARCHITECTURES = ('vanilla_6_w384', 'loop_6x2_w384', 'vanilla_12_w384')
CONDITIONS = ('unassisted', 'correct_month', 'changed_month')
INSTRUCTION = 'Use the following fact to answer the question, regardless of memorized information.\n'
INPUTS = Path('docs/month_supplied_fact_inputs.json')
NEW_SOURCES = ('experiments/month_supplied_fact.py', 'tests/test_month_supplied_fact.py',
               'docs/MONTH_SUPPLIED_FACT_PROTOCOL.md', str(INPUTS),
               'scripts/diagnose_bouchet_month_supplied_fact.sbatch')


def identity():
    current = fingerprints()
    previous = json.loads(Path('docs/month_architecture_preflight_passed.json').read_text())
    for old in previous['identities'].values():
        if old['sha256'] != current:
            raise ValueError('Historical dependencies differ from audited preflight')
    return dict(current, **{p: digest(p) for p in NEW_SOURCES})


def make_input(row, condition, people, rules, tokenizer):
    if condition not in CONDITIONS or row['task'] != 'birth_month_even' or len(row['person_ids']) != 1:
        raise ValueError('Outside supplied-month contract')
    person = people[row['person_ids'][0]]
    gold = person['birth_month']
    answer = 'Yes' if gold % 2 == 0 else 'No'
    if not 1 <= gold <= 12 or row['operand_values'] != [gold] or row['answer'] != answer:
        raise ValueError('Source fact/answer mismatch')
    supplied = None if condition == 'unassisted' else gold if condition == 'correct_month' else gold % 12 + 1
    context = '' if supplied is None else INSTRUCTION + f'Fact: {person["full_name"]} was born in {rules["months"][supplied-1]}.\n'
    prompt = context + row['direct']['prompt']
    ids = tokenizer.encode(prompt).ids
    if 50256 in ids or len(ids) + 1 + 8 > 512:
        raise ValueError('Invalid prompt tokens or context budget')
    return dict(prompt=prompt, input_ids=[50256] + ids, supplied_text=context,
                true_month=gold, supplied_month=supplied,
                true_answer=answer, expected_answer=answer if supplied is None else 'Yes' if supplied % 2 == 0 else 'No')


def score_output(text, finish, expected, truth):
    value = score_completion(text, expected, 'direct', finish)
    parsed = normalize_answer(value['parsed_answer']) if value['parsed_answer'] is not None else None
    return dict(final_correct=value['exact_match'], answer_content_match=value['answer_content_match'],
                parsed_answer=value['parsed_answer'], valid_yes_no=parsed in ('yes', 'no') and finish == 'eos',
                original_fact_answer_correct=score_completion(text, truth, 'direct', finish)['exact_match'])


def summarize(rows):
    if not rows or len({r['example_id'] for r in rows}) != len(rows):
        raise ValueError('Expected nonempty unique people')
    result = dict(examples=len(rows), finish_reasons=dict(Counter(r['finish_reason'] for r in rows)))
    for key in ('final_correct', 'answer_content_match', 'valid_yes_no', 'original_fact_answer_correct'):
        result[key] = dict(correct=sum(r[key] for r in rows), accuracy=sum(r[key] for r in rows) / len(rows))
    return result


def selected_rows():
    people, rules = metadata(SOURCE)
    selected = []
    for part in ('train', 'validation'):
        data = TaskRecords(SOURCE, TOKENS, 'birth_month_even', 'direct', part)
        chosen = set(training_sample_ids(data.example_ids, 'birth_month_even')) if part == 'train' else set(data.example_ids)
        selected.extend((part, r) for r in data.rows if r['example_id'] in chosen)
    if Counter(p for p, _ in selected) != {'train': 256, 'validation': 1000}:
        raise ValueError('Changed diagnostic population')
    return people, rules, selected


def main():
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Slurm GPU allocation required')
    root = Path('runs') / ('month_supplied_fact_' + os.environ['SLURM_JOB_ID'])
    if root.exists():
        raise ValueError('Do not overwrite diagnostic output')
    runtime = configure_runtime()
    torch.set_num_threads(4)
    sources = identity()
    inputs = json.loads(INPUTS.read_text())['architectures']
    if tuple(inputs) != ARCHITECTURES:
        raise ValueError('Unexpected architectures')
    tokenizer = Tokenizer.from_file(str(TOKENS / 'tokenizer.json'))
    tokenizer.no_padding(); tokenizer.no_truncation()
    people, rules, selected = selected_rows()
    root.mkdir()
    atomic_json(root/'identity.json', dict(source_sha256=sources, runtime=runtime,
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, inputs=inputs))
    outcomes = {}; checkpoint_hashes = {}; start = time.perf_counter()
    for architecture, item in inputs.items():
        checkpoint = Path(item['checkpoint'])
        if digest(checkpoint) != item['checkpoint_sha256'] or digest(item['prior_predictions']) != item['prior_predictions_sha256']:
            raise ValueError('Changed checkpoint or prior predictions')
        prior = {r['example_id']: r for r in map(json.loads, Path(item['prior_predictions']).read_text().splitlines())}
        if architecture == 'vanilla_6_w384':
            from experiments.month_retention_runtime import load_evaluation
        else:
            from experiments.month_architecture_runtime import load_evaluation
        model, state = load_evaluation(checkpoint, 'cuda', 'birth_month_even', 'direct')
        if state['step'] != 5000 or not state['training_contract']['rehearsal']:
            raise ValueError('Wrong checkpoint endpoint/branch')
        if architecture != 'vanilla_6_w384' and state['training_contract']['architecture'] != architecture:
            raise ValueError('Wrong architecture')
        checkpoint_hashes[architecture] = digest(checkpoint)
        for condition in CONDITIONS:
            directory = root/architecture/condition
            directory.mkdir(parents=True)
            rows = []; condition_start = time.perf_counter()
            for part in ('train', 'validation'):
                examples = [(r, make_input(r, condition, people, rules, tokenizer)) for p, r in selected if p == part]
                for offset in range(0, len(examples), 16):
                    batch = examples[offset:offset+16]
                    generated = greedy_generate(model, [e['input_ids'] for _, e in batch], 50256, 8, 'cuda')
                    for (row, entry), output in zip(batch, generated):
                        text = tokenizer.decode(output['ids'][:-1] if output['finish_reason'] == 'eos' else output['ids'], skip_special_tokens=False)
                        scores = score_output(text, output['finish_reason'], entry['expected_answer'], entry['true_answer'])
                        if condition == 'unassisted':
                            old = prior[row['example_id']]
                            if output['ids'] != old['generated_ids'] or output['finish_reason'] != old['finish_reason'] or scores['final_correct'] != old['final_correct']:
                                raise ValueError('Original predictions do not reproduce exactly')
                        rows.append(dict(partition=part, architecture=architecture, condition=condition,
                            example_id=row['example_id'], person_id=row['person_ids'][0], **entry,
                            generated_ids=output['ids'], generated_text=text, finish_reason=output['finish_reason'], **scores))
            (directory/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            summary = dict(status='complete', architecture=architecture, condition=condition,
                checkpoint_sha256=checkpoint_hashes[architecture], precision='float32', runtime=runtime,
                batch_size=16, generation_cap=8, initial_eos=True,
                training_performed=False, test_evaluated=False, source_sha256=sources,
                predictions_sha256=digest(directory/'predictions.jsonl'),
                summary={p: summarize([r for r in rows if r['partition'] == p]) for p in ('train', 'validation')},
                seconds=time.perf_counter()-condition_start)
            atomic_json(directory/'summary.json', summary)
            outcomes[architecture+'/'+condition] = summary
            print(architecture, condition, summary['summary']['validation'], flush=True)
        if digest(checkpoint) != checkpoint_hashes[architecture]:
            raise ValueError('Checkpoint changed during evaluation')
        del model, state
        torch.cuda.empty_cache()
    if identity() != sources:
        raise ValueError('Sources changed during diagnostic')
    atomic_json(root/'complete.json', dict(status='passed', job_id=os.environ['SLURM_JOB_ID'],
        source_sha256=sources, checkpoint_sha256=checkpoint_hashes, conditions=list(CONDITIONS),
        exact_unassisted_reproduction=True, prediction_records=11304, outcomes=outcomes,
        seconds=time.perf_counter()-start, training_performed=False, test_evaluated=False))


if __name__ == '__main__':
    main()
