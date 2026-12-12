"""Launcher recovery must preserve milestone identity and reject substitutions."""
import json
from pathlib import Path
import tempfile
import unittest
import torch
from bios.dataset import sha256
from experiments.architecture_study import ensure_identity, milestone, checked_evaluation


class ArchitectureStudyTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.current=self.root/'bio/checkpoint.pt';self.current.parent.mkdir()
        self.history=self.current.with_name('checkpoint_step10.pt')
        self.calls=[]

    def validate(self,state,step):
        if state['architecture']!='loop_4x2':raise ValueError('architecture changed')
        if step is not None and state['step']!=step:raise ValueError('step changed')

    def train(self,resume):
        self.calls.append(resume)
        self.current.parent.mkdir(exist_ok=True)
        torch.save(dict(step=10,architecture='loop_4x2'),self.current)

    def execute(self):milestone(self.current,self.history,10,self.validate,self.train)

    def test_fresh_and_idempotent_completed_milestone(self):
        self.execute();self.assertEqual(self.calls,[False]);digest=sha256(self.history)
        self.execute();self.assertEqual(self.calls,[False]);self.assertEqual(digest,sha256(self.history))

    def test_resume_preserves_and_trims_unsaved_metric_tail(self):
        torch.save(dict(step=5,architecture='loop_4x2'),self.current)
        metrics=self.current.parent/'metrics.csv';metrics.write_text('step,loss\n1,3\n5,2\n6,1\n')
        self.execute();self.assertEqual(self.calls,[True])
        self.assertNotIn('6,1',metrics.read_text())
        copies=list(self.current.parent.glob('metrics.interrupted-*.csv'))
        self.assertEqual(len(copies),1);self.assertIn('6,1',copies[0].read_text())

    def test_crash_after_milestone_save_needs_no_training(self):
        self.train(False);self.calls.clear();self.execute();self.assertEqual(self.calls,[])
        self.assertEqual(sha256(self.current),sha256(self.history))

    def test_later_or_wrong_checkpoint_cannot_replace_milestone(self):
        for state in (dict(step=11,architecture='loop_4x2'),dict(step=5,architecture='vanilla_4')):
            torch.save(state,self.current);digest=sha256(self.current)
            with self.assertRaises(ValueError):self.execute()
            self.assertEqual(sha256(self.current),digest);self.assertFalse(self.history.exists())
        self.assertEqual(self.calls,[])

    def test_uncheckpointed_partial_run_is_preserved(self):
        (self.current.parent/'metrics.csv').write_text('partial')
        self.execute();self.assertEqual(self.calls,[False])
        self.assertEqual(len(list(self.root.glob('bio.incomplete-*'))),1)

    def test_run_identity_guard(self):
        path=self.root/'run';ensure_identity(path,{'seed':101});ensure_identity(path,{'seed':101})
        with self.assertRaises(ValueError):ensure_identity(path,{'seed':102})
        unrelated=self.root/'other';unrelated.mkdir();(unrelated/'file').write_text('existing')
        with self.assertRaises(ValueError):ensure_identity(unrelated,{'seed':101})

    def test_evaluation_checkpoint_binding_and_incomplete_recovery(self):
        path=self.root/'eval';path.mkdir();pred=path/'predictions.jsonl';pred.write_text('{}\n')
        selected={'train':['p1'],'validation':['p2']}
        s=dict(predictions_sha256=sha256(pred),checkpoint_sha256='abc',mode='qa',architecture='loop_4x2',
               selected_people=selected,initial_eos=False,context_supplied=False,test_evaluated=False,
               full_validation=True,batch_size=32,implementation_sha256={})
        (path/'summary.json').write_text(json.dumps(s))
        self.assertTrue(checked_evaluation(path,'abc','qa','loop_4x2',selected))
        with self.assertRaises(ValueError):checked_evaluation(path,'other','qa','loop_4x2',selected)
        pred.write_text('interrupted')
        self.assertFalse(checked_evaluation(path,'abc','qa','loop_4x2',selected))
        self.assertFalse(path.exists());self.assertEqual(len(list(self.root.glob('eval.incomplete-*'))),1)
