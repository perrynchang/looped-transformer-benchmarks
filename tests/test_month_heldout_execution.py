"""Execution guards using synthetic rows and mocked generation, never test inference."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from experiments import month_heldout_evaluate as ev


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4))
        self.config = SimpleNamespace(n_layers=6, repetitions=1, context_length=512)


class ExecutionTests(unittest.TestCase):
    @contextlib.contextmanager
    def evaluation_fixture(self, root, stage):
        """Run the orchestration only; replace every CUDA/model-generation call."""
        manifest = root/'inputs.json'; manifest.write_text('{"scope":"unit"}')
        checkpoint = root/'model.pt'; checkpoint.write_text('immutable unit checkpoint')
        model = TinyModel()
        mode = 'task' if stage == 'task_final' else 'qa'
        rows = [dict(example_id=f'unit:{i}', person_id=f'person:{i}', partition='validation',
                     mode=mode, attribute='birth_month_even' if mode == 'task' else 'birth_date',
                     prompt='Unit question only', answer='Yes', prompt_ids=[50256,40,41],
                     target_ids=[32000,50256]) for i in range(17)]
        pin = dict(path=str(checkpoint), sha256=ev.digest(checkpoint), step=0 if stage == 'qa_initial' else 5000)
        state = dict(step=pin['step'], model_config=model.config.__dict__)
        calls = []
        def generate(passed_model, prompts, eos, cap, device):
            self.assertIs(passed_model, model)
            calls.append(copy.deepcopy(dict(prompts=prompts,eos=eos,cap=cap,device=device)))
            self.assertTrue(all(p == [50256,40,41] for p in prompts))
            self.assertTrue(all(32000 not in p for p in prompts), 'Gold target leaked to generation')
            return [dict(ids=[21,22,50256],finish_reason='eos') for _ in prompts]
        tokenizer = SimpleNamespace(no_padding=lambda:None, no_truncation=lambda:None,
                                    decode=lambda ids,skip_special_tokens=False:'No.')
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ,{'SLURM_JOB_ID':'unit-test'}))
            stack.enter_context(patch.object(ev,'INPUTS',manifest))
            stack.enter_context(patch.object(ev,'fingerprints',return_value={'unit':'identity'}))
            stack.enter_context(patch.object(ev,'configure_runtime',return_value={'device':'mock'}))
            stack.enter_context(patch.object(ev,'checkpoint',return_value=pin))
            model_loader=stack.enter_context(patch.object(ev,'load_model',return_value=(model,state,pin)))
            row_loader=stack.enter_context(patch.object(ev,'load_rows',return_value=rows))
            generation=stack.enter_context(patch.object(ev,'greedy_generate',side_effect=generate))
            stack.enter_context(patch.object(ev,'Tokenizer',SimpleNamespace(from_file=lambda path:tokenizer)))
            for name in ('reset_peak_memory_stats','synchronize','empty_cache'):
                stack.enter_context(patch.object(ev.torch.cuda,name,return_value=None))
            stack.enter_context(patch.object(ev.torch.cuda,'is_available',return_value=True))
            stack.enter_context(patch.object(ev.torch.cuda,'max_memory_allocated',return_value=0))
            stack.enter_context(patch.object(ev.torch.cuda,'get_device_name',return_value='mock GPU'))
            stack.enter_context(patch.object(ev.torch,'set_num_threads',return_value=None))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            yield dict(rows=rows,calls=calls,manifest=manifest,checkpoint=checkpoint,
                       model_loader=model_loader,row_loader=row_loader,generation=generation)

    def test_question_only_generation_caps_batches_and_original_checkpoint_choice(self):
        for stage in ('task_final','qa_initial','qa_final'):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as td:
                root=Path(td)
                with self.evaluation_fixture(root,stage) as f:
                    result=ev.evaluate('vanilla_6_w384',stage,'validation',root/'evaluation')
                    self.assertEqual([len(c['prompts']) for c in f['calls']],[16,1])
                    self.assertEqual({c['cap'] for c in f['calls']},{8 if stage=='task_final' else 32})
                    self.assertEqual({c['eos'] for c in f['calls']},{50256})
                    self.assertEqual({c['device'] for c in f['calls']},{'cuda'})
                    f['model_loader'].assert_called_once_with('vanilla_6_w384','initial' if stage=='qa_initial' else 'final')
                    self.assertEqual(result['examples'],17)
                    self.assertEqual(result['correct'],0)
                    self.assertFalse(result['test_evaluated'])
                    saved=[json.loads(x) for x in (root/'evaluation/predictions.jsonl').read_text().splitlines()]
                    self.assertEqual(len(saved),17)
                    self.assertTrue(all(not r['correct'] and r['target_ids']==[32000,50256] for r in saved))
                    self.assertEqual(f['checkpoint'].read_text(),'immutable unit checkpoint')

    def test_completed_evaluation_reuse_requires_unchanged_contract_and_predictions(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            with self.evaluation_fixture(root,'task_final') as f:
                directory=root/'evaluation'
                first=ev.evaluate('vanilla_6_w384','task_final','validation',directory)
                f['generation'].reset_mock();f['row_loader'].reset_mock();f['model_loader'].reset_mock()
                self.assertEqual(first,ev.evaluate('vanilla_6_w384','task_final','validation',directory))
                f['generation'].assert_not_called();f['row_loader'].assert_not_called();f['model_loader'].assert_not_called()
                with self.assertRaises(AssertionError):ev.evaluate('vanilla_6_w384','qa_final','validation',directory)
                f['manifest'].write_text('{"scope":"changed"}')
                with self.assertRaises(AssertionError):ev.evaluate('vanilla_6_w384','task_final','validation',directory)
                f['manifest'].write_text('{"scope":"unit"}')
                with (directory/'predictions.jsonl').open('a') as out:out.write('{}\n')
                with self.assertRaises(AssertionError):ev.evaluate('vanilla_6_w384','task_final','validation',directory)

    def test_evaluation_rejects_unknown_scope_and_unallocated_execution(self):
        with patch.object(ev,'load_model',side_effect=AssertionError('Must not load model')):
            for arch,stage,part in [('bad','task_final','test'),('vanilla_6_w384','bad','test'),('vanilla_6_w384','task_final','train')]:
                with self.assertRaises(ValueError):ev.evaluate(arch,stage,part,Path('never-created'))
            with patch.dict(os.environ,{},clear=True),patch.object(ev.torch.cuda,'is_available',return_value=True):
                with self.assertRaisesRegex(ValueError,'Allocated GPU'):ev.evaluate('vanilla_6_w384','task_final','test',Path('never-created'))
            with patch.dict(os.environ,{'SLURM_JOB_ID':'unit-test'}),patch.object(ev.torch.cuda,'is_available',return_value=False):
                with self.assertRaisesRegex(ValueError,'Allocated GPU'):ev.evaluate('vanilla_6_w384','task_final','test',Path('never-created'))

    def test_incomplete_generation_batch_cannot_be_marked_complete(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            with self.evaluation_fixture(root,'task_final') as f:
                f['generation'].side_effect=lambda *args:[]
                with self.assertRaisesRegex(AssertionError,'Incomplete generation batch'):
                    ev.evaluate('vanilla_6_w384','task_final','validation',root/'evaluation')
                self.assertFalse((root/'evaluation/summary.json').exists())

    def test_checkpoint_hash_architecture_passes_step_and_finite_weights_are_guarded(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'checkpoint.pt';path.write_text('unchanged')
            pin=dict(path=str(path),sha256=ev.digest(path),step=5000)
            model=TinyModel();state=dict(step=5000,training_contract=dict(architecture='vanilla_6_w384'))
            loader=Mock(return_value=(model,state));module=SimpleNamespace(load_evaluation=loader)
            with patch.object(ev,'checkpoint',return_value=pin),patch.object(ev.importlib,'import_module',return_value=module),patch.dict(ev.COUNTS,{'vanilla_6_w384':4}):
                loaded,_,_=ev.load_model('vanilla_6_w384','final','cpu')
                self.assertIs(loaded,model);self.assertFalse(model.training)
                self.assertTrue(all(not p.requires_grad for p in model.parameters()))
                loader.assert_called_once_with(path,'cpu','birth_month_even','direct',False)
                path.write_text('changed');loader.reset_mock()
                with self.assertRaisesRegex(ValueError,'Checkpoint hash changed'):ev.load_model('vanilla_6_w384','final','cpu')
                loader.assert_not_called();path.write_text('unchanged')
                for target,key,value in ((state,'step',0),(state['training_contract'],'architecture','loop_6x2_w384'),
                                          (model.config.__dict__,'n_layers',12),(model.config.__dict__,'repetitions',2)):
                    original=target[key];target[key]=value
                    with self.assertRaises(AssertionError):ev.load_model('vanilla_6_w384','final','cpu')
                    target[key]=original
                model.weight.fill_(float('nan'))
                with self.assertRaises(AssertionError):ev.load_model('vanilla_6_w384','final','cpu')


class SubmissionTests(unittest.TestCase):
    def test_preflight_reference_requires_every_original_output_and_score(self):
        from experiments.month_heldout_workflow import verify_reference
        reference=[dict(example_id=f'unit:{i}',generated_ids=[i+10,50256],generated_text=str(i),
                        finish_reason='eos',correct=bool(i%2)) for i in range(3)]
        rows=[dict(r,prompt='extra audit field') for r in reversed(reference)]
        self.assertEqual(verify_reference(rows,reference),3)
        variants=[rows[:-1],rows+[rows[0]]]
        for field,value in (('generated_ids',[33,50256]),('generated_text','wrong'),
                             ('finish_reason','token_limit'),('correct',not rows[0]['correct'])):
            bad=copy.deepcopy(rows);bad[0][field]=value;variants.append(bad)
        for bad in variants:
            with self.assertRaises(AssertionError):verify_reference(bad,reference)

    def test_missing_preflight_never_submits_heldout_evaluation(self):
        from experiments import month_heldout_workflow as workflow
        previous=Path.cwd()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'artifacts').mkdir();status=root/'status.json'
            try:
                os.chdir(root)
                with patch.object(workflow,'STATUS',status),patch.object(workflow,'fingerprints',return_value={}),patch.object(workflow,'submit') as submit:
                    workflow.controller('evaluate',root/'missing-preflight.json')
                    submit.assert_not_called()
                    self.assertEqual(json.loads(status.read_text())['status'],'preflight_failed_or_incomplete')
                    self.assertFalse(json.loads(status.read_text())['test_evaluated'])
            finally:os.chdir(previous)

    def test_submission_is_idempotent_and_ambiguous_intent_never_retries(self):
        from experiments import month_heldout_workflow as workflow
        previous=Path.cwd()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'artifacts').mkdir();manifest=root/'inputs.json';manifest.write_text('{}')
            try:
                os.chdir(root)
                responses=[subprocess.CompletedProcess(['sbatch'],0),subprocess.CompletedProcess(['sbatch'],0,'12345;bouchet\n','')]
                with patch.object(workflow,'INPUTS',manifest),patch.object(workflow.subprocess,'run',side_effect=responses) as run:
                    receipt=workflow.submit('unit','script.sbatch',['one'],['--time=01:00:00'])
                    self.assertEqual(receipt['job_id'],12345)
                    self.assertEqual(run.call_count,2)
                    self.assertEqual(receipt,workflow.submit('unit','script.sbatch',['one'],['--time=01:00:00']))
                    self.assertEqual(run.call_count,2)
                    with self.assertRaises(AssertionError):workflow.submit('unit','script.sbatch',['different'],['--time=01:00:00'])
                    manifest.write_text('{"changed":true}')
                    with self.assertRaises(AssertionError):workflow.submit('unit','script.sbatch',['one'],['--time=01:00:00'])
                intent=root/'artifacts/month_heldout_unknown_intent.json';intent.write_text('{}')
                with patch.object(workflow,'INPUTS',manifest),patch.object(workflow.subprocess,'run') as run:
                    with self.assertRaises(RuntimeError):workflow.submit('unknown','script.sbatch')
                    run.assert_not_called()
            finally:os.chdir(previous)

    def test_failed_scheduler_response_leaves_intent_and_no_receipt(self):
        from experiments import month_heldout_workflow as workflow
        previous=Path.cwd()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'artifacts').mkdir();manifest=root/'inputs.json';manifest.write_text('{}')
            try:
                os.chdir(root)
                responses=[subprocess.CompletedProcess(['sbatch'],0),subprocess.CompletedProcess(['sbatch'],1,'','connection lost')]
                with patch.object(workflow,'INPUTS',manifest),patch.object(workflow.subprocess,'run',side_effect=responses):
                    with self.assertRaises(subprocess.CalledProcessError):workflow.submit('failed','script.sbatch')
                    self.assertTrue((root/'artifacts/month_heldout_failed_intent.json').exists())
                    self.assertFalse((root/'artifacts/month_heldout_failed_submission.json').exists())
            finally:os.chdir(previous)


if __name__=='__main__':unittest.main()
