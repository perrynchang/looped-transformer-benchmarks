"""Audit invariants using synthetic people only; no reserved-test inference."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from experiments.month_heldout_audit import (
    ATTRIBUTES,EOS,audit_completion,audit_stage,month_number,paired,qa_vectors,rescore_prediction,
    retention,retrieval_subsets)


class TinyTokenizer:
    def __init__(self,values):self.values=values
    def decode(self,ids,skip_special_tokens=False):return ''.join(self.values[i] for i in ids)


def gold(mode='task',pid='person0',attribute=None,answer='Yes'):
    return dict(example_id=pid+':'+(attribute or 'task'),person_id=pid,partition='validation',
        mode=mode,attribute=attribute,prompt='Synthetic question:',answer=answer,prompt_ids=[10],target_ids=[11,EOS])


def prediction(g,ids,text,finish='eos',correct=True):
    return {**g,'generated_ids':ids,'generated_text':text,'finish_reason':finish,'correct':correct}


def qa_rows(people=2,correct=True):
    return [dict(person_id=f'p{i:02d}',attribute=a,correct=correct,finish_reason='eos')
        for i in range(people) for a in ATTRIBUTES]


class AuditTests(unittest.TestCase):
    def test_independent_score_normalization_termination_and_month(self):
        g=gold();tok=TinyTokenizer({1:' YES. ',2:'No',3:'Yes'})
        r=prediction(g,[1,EOS],' YES. ')
        self.assertTrue(rescore_prediction(g,r,tok)['correct'])
        r=prediction(g,[2,EOS],'No',correct=False)
        self.assertFalse(rescore_prediction(g,r,tok)['correct'])
        tok=TinyTokenizer({1:'Yes',2:''})
        r=prediction(g,[1]+[2]*7,'Yes',finish='token_limit',correct=False)
        scored=rescore_prediction(g,r,tok)
        self.assertTrue(scored['answer_content_match']);self.assertFalse(scored['correct'])
        g=gold('qa',attribute='birth_date',answer='February 2, 2001')
        tok=TinyTokenizer({1:'february 99, 9999',2:''})
        r=prediction(g,[1]+[2]*31,'february 99, 9999',finish='token_limit',correct=False)
        scored=rescore_prediction(g,r,tok)
        self.assertTrue(scored['month_correct']);self.assertFalse(scored['correct'])
        self.assertIsNone(month_number('Feb 2, 2001'))
        self.assertIsNone(month_number('Februaryish'))
        self.assertEqual(month_number(' \nFEBRUARY 2'),2)

    def test_score_rejects_wrong_flags_tokens_text_and_gold(self):
        g=gold();tok=TinyTokenizer({1:'Yes',2:''})
        valid=prediction(g,[1,EOS],'Yes')
        mutations=[{'correct':False},{'correct':1},{'generated_text':'No'},
            {'generated_ids':[1,EOS,EOS]}, {'generated_ids':[]},
            {'generated_ids':[1]*8+[EOS]}, {'generated_ids':[True,EOS]},
            {'generated_ids':[50257,EOS]}, {'finish_reason':'token_limit'},
            {'generated_ids':[1,2],'finish_reason':'token_limit'},
            {'answer':'No'}, {'person_id':'another'}]
        for change in mutations:
            with self.subTest(change=change),self.assertRaises(ValueError):
                rescore_prediction(g,{**valid,**change},tok)

    def test_paired_bootstrap_matches_direct_reference_and_preserves_pairing(self):
        a={'b':1,'a':0,'c':1,'d':.5};b={'a':1,'b':0,'c':1,'d':0}
        result=paired(a,b,draws=259,seed=7)
        d=np.array([a[p]-b[p] for p in sorted(a)])
        rng=np.random.default_rng(7)
        means=d[rng.integers(0,len(d),size=(259,len(d)))].mean(axis=1)
        self.assertEqual(result['difference'],d.mean())
        self.assertEqual(result['interval95'],np.quantile(means,[.025,.975]).tolist())
        self.assertEqual(result,paired(dict(reversed(list(a.items()))),b,draws=259,seed=7))
        self.assertEqual(paired(a,a,draws=10)['interval95'],[0.,0.])
        for left,right in (({},{}),({'a':1},{'b':1}),({'a':float('nan')},{'a':0}),({'a':2},{'a':0})):
            with self.assertRaises(ValueError):paired(left,right,draws=10)

    def test_qa_retention_resamples_whole_people_and_both_gates(self):
        before=qa_rows();after=qa_rows()
        for r in before:r['correct']=r['person_id']=='p00'
        for r in after:r['correct']=r['person_id']=='p01'
        result=retention(before,after,draws=500)
        self.assertEqual(qa_vectors(before),{'p00':1.,'p01':0.})
        self.assertEqual(result['overall']['change']['interval95'],[-1.,1.])
        self.assertEqual(result['overall']['change']['people'],2)
        self.assertTrue(result['passes_both_retention_criteria'])
        before=qa_rows(20);after=copy.deepcopy(before)
        for r in after:
            if r['person_id']=='p00':r['correct']=False
        self.assertTrue(retention(before,after,draws=20)['passes_both_retention_criteria'])
        next(r for r in after if r['person_id']=='p01' and r['attribute']=='birth_date')['correct']=False
        result=retention(before,after,draws=20)
        self.assertFalse(result['passes_both_retention_criteria'])
        self.assertFalse(result['birth_date']['drop_within_five_points'])
        with self.assertRaises(ValueError):qa_vectors(before[:-1])
        with self.assertRaises(ValueError):qa_vectors(before+[before[0]])

    def test_common_final_retrieval_cohorts_and_empty_case(self):
        arches=('v','l2','l4','deep')
        task={a:{'p0':1,'p1':0,'p2':1} for a in arches}
        qa={a:[dict(person_id=p,attribute='birth_date',correct=True,month_correct=True)
            for p in ('p0','p1','p2')] for a in arches}
        qa['l4'][1]['correct']=False
        qa['l4'][2].update(correct=False,month_correct=False)
        cohort=retrieval_subsets(task,qa,arches,draws=20)
        self.assertEqual(cohort['all_four']['full_date']['person_ids'],['p0'])
        self.assertEqual(cohort['all_four']['month']['person_ids'],['p0','p1'])
        self.assertEqual(cohort['original_three']['full_date']['people'],3)
        self.assertEqual(cohort['all_four']['month']['contrasts']['l2_minus_v']['difference'],0)
        for r in qa['v']:r.update(correct=False,month_correct=False)
        empty=retrieval_subsets(task,qa,arches,draws=20)
        self.assertEqual(empty['all_four']['month']['people'],0)
        self.assertIsNone(empty['all_four']['month']['contrasts'])

    def test_stage_audit_rejects_forged_aggregate_hash_consistent_scores_and_cap(self):
        from experiments.month_heldout_spec import COUNTS
        arch='vanilla_6_w384';tok=TinyTokenizer({1:'Yes',2:'No'})
        rows=[gold(pid='p0'),gold(pid='p1',answer='No')]
        predictions=[prediction(rows[0],[1,EOS],'Yes'),prediction(rows[1],[2,EOS],'No')]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);predpath=root/'predictions.jsonl'
            config=dict(vocab_size=50257,d_model=384,n_heads=6,n_layers=6,mlp_ratio=4,
                context_length=512,rope_theta=10000.0,layer_norm_eps=1e-5,tie_word_embeddings=True,dropout=0.0,repetitions=1)
            summary=dict(status='complete',architecture=arch,stage='task_final',partition='validation',
                test_evaluated=False,checkpoint_sha256='a'*64,input_sha256='b'*64,checkpoint_step=5000,
                examples=2,correct=2,accuracy=1.,parameter_count=COUNTS[arch],batch_size=16,generation_cap=8,
                initial_eos=True,generation_precision='float32',context_supplied=False,seconds=.1,model_config=config,
                runtime=dict(deterministic_algorithms=True,sdpa_backend='math',tf32=False,cudnn_benchmark=False,cublas_workspace_config=':4096:8'))
            def save(preds,changes=None):
                predpath.write_text(''.join(json.dumps(r)+'\n' for r in preds))
                s={**summary,'predictions_sha256':hashlib.sha256(predpath.read_bytes()).hexdigest(),**(changes or {})}
                (root/'summary.json').write_text(json.dumps(s))
            def audit():return audit_stage(root,arch,'task_final','validation','a'*64,'b'*64,
                rows=rows,tokenizer=tok,expected_people=2)
            save(predictions);self.assertEqual(audit()['aggregate']['correct'],2)
            for changes in ({'correct':1,'accuracy':.5},{'generation_cap':4},{'test_evaluated':True},
                            {'checkpoint_sha256':'c'*64},{'checkpoint_step':1000}):
                save(predictions,changes)
                with self.subTest(changes=changes),self.assertRaises(ValueError):audit()
            wrong=copy.deepcopy(predictions);wrong[0]['correct']=False
            save(wrong,{'correct':1,'accuracy':.5})
            with self.assertRaises(ValueError):audit()
            save([predictions[0],predictions[0]])
            with self.assertRaises(ValueError):audit()

    def test_completion_binds_stage_hashes_identity_and_attempts(self):
        from experiments.month_heldout_spec import STAGES,digest
        arch='vanilla_6_w384';input_sha='a'*64;preflight='b'*64
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);stages={}
            for stage in STAGES:
                path=root/stage/'summary.json';path.parent.mkdir()
                path.write_text(json.dumps({'stage':stage}));stages[stage]=digest(path)
            identity=dict(architecture=arch,input_sha256=input_sha,preflight_sha256=preflight)
            (root/'identity.json').write_text(json.dumps(identity))
            (root/'complete.json').write_text(json.dumps(dict(status='complete',test_evaluated=True,**identity,stages=stages)))
            attempts=[dict(job_id='123',array_job='120',array_index='0',utc='2026-11-18T00:00:00Z',input_sha256=input_sha)]
            def write_attempts(values):(root/'attempts.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in values))
            write_attempts(attempts)
            self.assertEqual(audit_completion(root,arch,input_sha)['identity'],identity)
            with self.assertRaises(ValueError):audit_completion(root,arch,input_sha,'c'*64)
            write_attempts([{**attempts[0],'array_index':'1'}])
            with self.assertRaises(ValueError):audit_completion(root,arch,input_sha)
            write_attempts([])
            with self.assertRaises(ValueError):audit_completion(root,arch,input_sha)
            write_attempts(attempts)
            (root/'task_final/summary.json').write_text('{}')
            with self.assertRaises(ValueError):audit_completion(root,arch,input_sha)


if __name__=='__main__':unittest.main()
