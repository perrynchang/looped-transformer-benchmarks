"""Evaluate the individual components of the inverse-control adapter."""
from pathlib import Path
import gc
import json
import os
import torch

from bios.qa_adapter import LoRAExtraction
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json
from experiments.completion_suite_spec import load_initial, digest
from experiments.completion_suite_retention import probes
from experiments.inverse_confirmation_data import rows, fingerprints
from experiments.inverse_calibration_data import tokenizer
from experiments.evaluate import greedy_generate, normalize_answer


def run():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.device_count() == 1
    configure_runtime()
    torch.set_num_threads(4)
    frozen = fingerprints()
    source = Path('runs/inverse_confirmation_vanilla_6_w384_seed101')
    complete = json.loads((source / 'complete.json').read_text())
    checkpoint = source / 'training/checkpoint.pt'
    expected = complete['checkpoint_sha256'][str(checkpoint)]
    assert digest(checkpoint) == expected
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert state['step'] == 40000 and state['phase'] == 'inverse_confirmation'
    assert not complete['control_passed'] and complete['implementation_sha256'] == frozen
    data = [r for r in rows() if r['partition'] == 'validation' or r['training_probe']]
    tok = tokenizer()
    _, factual = probes('qa', tok)
    factual = [r for r in factual if r['partition'] == 'validation']
    groups = {k: [dict(person_id=r['person_id'], partition=r['partition'], **r[k]) for r in data]
              for k in ('qa', 'record')}
    groups['factual_qa'] = [dict(person_id=r['person_id'], partition='validation',
                                attribute=r['attribute'], prompt=r['prompt'],
                                input_ids=r['prompt_ids'], answer=r['answer']) for r in factual]
    assert len(data) == 1256 and len(factual) == 6000
    root = Path('runs') / ('inverse_repair_diagnostic_' + os.environ['SLURM_JOB_ID'])
    root.mkdir(exist_ok=False)
    native = {}
    for stop in (0, 40000):
        path = source / f'eval_step{stop}/predictions.jsonl'
        summary = json.loads(path.with_name('summary.json').read_text())
        assert digest(path) == summary['predictions_sha256']
        native[stop] = {(r['kind'], r['person_id'], r.get('attribute')): r
                        for r in map(json.loads, path.read_text().splitlines())}
    outcomes = {}
    base, initial = load_initial('vanilla_6_w384', 'cuda')
    model = LoRAExtraction(base).cuda().eval()
    protected = set()
    for name, value in state['model'].items():
        original = name.removeprefix('base.').replace('.qkv.base.', '.qkv.')
        if name.startswith('base.') and original in initial['model']:
            assert torch.equal(value, initial['model'][original])
            protected.add(original)
    assert protected == set(initial['model'])
    del initial
    for treatment in ('original', 'embedding_only', 'qv_only', 'full'):
        model.load_state_dict(state['model'], strict=True)
        with torch.no_grad():
            if treatment in ('original', 'qv_only'):
                model.embedding.a.zero_()
            if treatment in ('original', 'embedding_only'):
                for block in model.base.blocks:
                    block.attn.qkv.q.a.zero_()
                    block.attn.qkv.v.a.zero_()
        exported = model.merged()
        directory = root / treatment
        directory.mkdir()
        allrows = []
        with (directory / 'predictions.jsonl').open('w') as stream:
            for kind, cases in groups.items():
                for start in range(0, len(cases), 16):
                    batch = cases[start:start + 16]
                    generated = greedy_generate(exported, [r['input_ids'] for r in batch], 50256, 32, 'cuda')
                    for case, g in zip(batch, generated):
                        text = tok.decode(g['ids'][:-1] if g['finish_reason'] == 'eos' else g['ids'], skip_special_tokens=False)
                        row = dict(kind=kind, person_id=case['person_id'], partition=case['partition'],
                                   prompt=case['prompt'], answer=case['answer'], generated_ids=g['ids'],
                                   generated_text=text, finish_reason=g['finish_reason'],
                                   correct=g['finish_reason'] == 'eos' and normalize_answer(text) == normalize_answer(case['answer']))
                        if kind == 'factual_qa':
                            row['attribute'] = case['attribute']
                        if treatment in ('original', 'full'):
                            old = native[0 if treatment == 'original' else 40000][(kind, row['person_id'], row.get('attribute'))]
                            for key in ('generated_ids', 'generated_text', 'finish_reason', 'correct'):
                                assert row[key] == old[key], (treatment, kind, key)
                        stream.write(json.dumps(row) + '\n')
                        allrows.append(row)
        summaries = {}
        for kind in groups:
            for part in ('train', 'validation') if kind != 'factual_qa' else ('validation',):
                selected = [r for r in allrows if r['kind'] == kind and r['partition'] == part]
                summaries[kind + '_' + part] = dict(examples=len(selected), correct=sum(r['correct'] for r in selected))
        outcomes[treatment] = summaries
        atomic_json(directory / 'summary.json', dict(summary=summaries,
                    predictions_sha256=digest(directory / 'predictions.jsonl')))
        print(json.dumps(dict(treatment=treatment, summary=summaries)), flush=True)
        del exported
        gc.collect()
        torch.cuda.empty_cache()
    assert fingerprints() == frozen and digest(checkpoint) == expected
    result = dict(status='passed', purpose='component_ablation_not_a_repaired_control',
                  job_id=os.environ['SLURM_JOB_ID'], outcomes=outcomes, source_checkpoint_sha256=expected,
                  implementation_sha256=frozen, endpoint_predictions_exact=True,
                  training_performed=False, test_evaluated=False)
    atomic_json(root / 'complete.json', result)


if __name__ == '__main__':
    run()
