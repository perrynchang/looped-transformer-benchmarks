import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch,Mock
import numpy as np
import torch
from bios.loop_model import LoopConfig,LoopGPT2RoPE
from experiments.bio_year_workflow import equal
from experiments.arithmetic_cooldown_spec import Corpus,ARCHES,START,FINAL,TAIL,SCHEDULES,PEAK,FLOOR,learning_rate
from experiments.arithmetic_duration_spec import Corpus as PreviousCorpus
from experiments.number_format_audit import independent_batch


class ScheduleDataTests(unittest.TestCase):
    def test_inclusive_schedule_endpoints_and_fixed_budget(self):
        self.assertEqual((FINAL-START)*256,2560000)
        self.assertEqual(learning_rate(START,'cooldown'),PEAK)
        self.assertEqual(learning_rate(START+1,'cooldown'),PEAK)
        self.assertEqual(learning_rate(FINAL,'cooldown'),FLOOR)
        values=[learning_rate(u,'cooldown') for u in range(START+1,FINAL+1)]
        self.assertTrue(all(a>b for a,b in zip(values,values[1:])))
        for u,v in zip(range(START+1,FINAL+1),values):
            expected=1e-7 if u==210000 else 1e-5-(1e-5-1e-7)*(u-200001)/9999
            self.assertLessEqual(abs(v-expected),1e-20)
        self.assertTrue(all(learning_rate(u,'constant')==PEAK for u in range(START,FINAL+1)))
        for u,s in [(START-1,'constant'),(FINAL+1,'cooldown'),(True,'constant'),(START,'unknown')]:
            with self.assertRaises(ValueError):learning_rate(u,s)

    def test_historical_stream_and_extension_match_independent_sampler(self):
        data=Corpus();old=PreviousCorpus()
        for u in (1,10000,10001,50000,50001,199999,200000):self.assertEqual(data.batch(u),old.batch(u))
        for u in (200001,200002,201000,205000,206000,209999,210000):
            raw,rows,recs=data.batch(u)
            self.assertEqual((raw,rows,recs),independent_batch(data,u))
            self.assertEqual(len(rows),256);self.assertEqual(set(r['n'] for r in raw),{2,4,8})
            self.assertTrue(all((r['numbers'][0],tuple(sorted(r['numbers'][1:]))) not in data.reserved for r in raw))
        for u in (0,210001,True):
            with self.assertRaises(ValueError):data.batch(u)


class NumericalTests(unittest.TestCase):
    def test_historical_constant_update_is_bit_identical(self):
        from experiments.bio_year_train import update as historical,make_optimizer
        from experiments.arithmetic_cooldown_train import update
        from experiments.architecture_runtime import configure_runtime
        configure_runtime();torch.set_num_threads(1);torch.manual_seed(9)
        cfg=LoopConfig(d_model=8,n_heads=1,n_layers=1,repetitions=2)
        first=LoopGPT2RoPE(cfg);models=[first,copy.deepcopy(first),copy.deepcopy(first)]
        opts=[make_optimizer(m) for m in models]
        rows=[dict(condition='digits') for _ in range(32)];records=[([11,12,13,50256],2) for _ in rows]
        a=historical(models[0],opts[0],rows,records,16,'cpu',50000)
        b=update(models[1],opts[1],rows,records,16,'cpu',START+1,'constant')
        c=update(models[2],opts[2],rows,records,16,'cpu',START+1,'cooldown')
        self.assertEqual(a,b);self.assertEqual(b,c)
        for m,o in zip(models[1:],opts[1:]):
            self.assertTrue(equal(models[0].state_dict(),m.state_dict()))
            self.assertTrue(equal(opts[0].state_dict(),o.state_dict()))

    def test_both_branches_preserve_parent_and_resume_exactly(self):
        from experiments import arithmetic_cooldown_train as tr
        from experiments.architecture_runtime import configure_runtime
        from experiments.bio_year_train import make_optimizer,update
        cfg=LoopConfig(d_model=8,n_heads=1,n_layers=1,repetitions=2)
        class TinyCorpus:
            def batch(self,u):
                raw=[dict(n=2,numbers=[1900,u],answer=str(1900+u),example_id=f'{u}:{i}') for i in range(256)]
                return raw,[dict(r,condition='digits') for r in raw],[([11,(u-START)%7+3,50256],1) for _ in raw]
        def contract(a,s,smoke,r):return dict(architecture=a,schedule=s,smoke=smoke,runtime=r)
        with tempfile.TemporaryDirectory() as td,contextlib.ExitStack() as stack:
            root=Path(td);manifest=root/'inputs.json';manifest.write_text('{"sample_batches":{}}')
            runtime=configure_runtime();runtime.update(device='cpu',torch=str(torch.__version__),numpy=str(np.__version__))
            random.seed(5);np.random.seed(5);torch.manual_seed(5)
            model=LoopGPT2RoPE(cfg);opt=make_optimizer(model)
            _,rows,recs=TinyCorpus().batch(START);update(model,opt,rows,recs,16,'cpu',50000)
            for v in opt.state.values():v['step'].fill_(START)
            source=root/'source.pt'
            initial=dict(phase='old',contract=dict(runtime=runtime),step=START,model=model.state_dict(),
                model_config=cfg.__dict__,optimizer=opt.state_dict(),
                counters={'digits:2':dict(examples=START*256,input_tokens=START*256*3,target_tokens=START*256*2)},
                sample_chain=bytes(32).hex(),semantic_chain=bytes(32).hex(),
                torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),cuda_rng=None)
            torch.save(initial,source);parent=dict(path=str(source),sha256=tr.digest(source))
            for name,value in dict(Corpus=TinyCorpus,INPUTS=manifest,fingerprints=lambda:{},contract=contract,
                parent=lambda a:parent,validate_parent=lambda s,a:None).items():stack.enter_context(patch.object(tr,name,value))
            stack.enter_context(patch('experiments.matched_mixed_model.research_config',lambda a:cfg))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            for schedule in SCHEDULES:
                def run(name,step,resume=False):
                    tr.train(SimpleNamespace(output=root/schedule/name,architecture=ARCHES[1],schedule=schedule,
                        stop_at=step,smoke=True,device='cpu',resume=resume))
                run('zero',START)
                zero=torch.load(root/schedule/'zero/checkpoint.pt',weights_only=False)
                stable=lambda s:{k:v for k,v in s.items() if k not in ('phase','contract')}
                self.assertTrue(equal(stable(initial),stable(zero)))
                run('whole',START+4);run('split',START+2)
                log=root/schedule/'split/metrics.jsonl'
                with log.open('a') as f:f.write(json.dumps(dict(step=START+3))+'\n')
                run('split',START+4,True)
                a=torch.load(root/schedule/'whole/checkpoint.pt',weights_only=False)
                b=torch.load(root/schedule/'split/checkpoint.pt',weights_only=False)
                self.assertTrue(equal(a,b))
                self.assertTrue(all(int(v['step'])==START+4 for v in a['optimizer']['state'].values()))
                self.assertEqual(a['optimizer']['param_groups'][0]['lr'],learning_rate(START+4,schedule))
                self.assertEqual(sum(x['examples'] for x in a['counters'].values()),(START+4)*256)
                self.assertEqual(len(list((root/schedule/'split').glob('metrics.interrupted-*.jsonl'))),1)
                with self.assertRaises(ValueError):run('whole',START+4)
                with self.assertRaises(AssertionError):run('split',START+3,True)
                with self.assertRaises(AssertionError):tr.validate_state(a,ARCHES[1],SCHEDULES[1-SCHEDULES.index(schedule)],research=False)
            self.assertEqual(tr.digest(source),parent['sha256'])


class AuditTests(unittest.TestCase):
    def test_prediction_changes_are_distinct_from_correctness_changes(self):
        from experiments.arithmetic_cooldown_audit import stability
        by={u:{str(n):dict(n=n,generated_ids=[(i%2)*n] if n!=2 else [7],
            finish_reason='eos',correct=True if n==2 else bool(i%2) if n==4 else False)
            for n in (2,4,8)} for i,u in enumerate(TAIL)}
        s=stability(by)
        self.assertEqual(s['hard_macro']['mean_prediction_change_rate'],1)
        self.assertEqual(s['hard_macro']['mean_correctness_change_rate'],.5)
        self.assertEqual(s['hard_macro']['accuracy'],[0,.5,0,.5,0])
        self.assertEqual(s['hard_macro']['accuracy_range'],.5)
        self.assertAlmostEqual(s['hard_macro']['accuracy_population_std'],np.std([0,.5,0,.5,0]))
        frozen={u:copy.deepcopy(by[TAIL[0]]) for u in TAIL}
        s=stability(frozen)['hard_macro']
        self.assertEqual(s['mean_prediction_change_rate'],0);self.assertEqual(s['accuracy'],[0]*5)

    def test_independent_replay_detects_a_corrupted_schedule_or_batch(self):
        from experiments import arithmetic_cooldown_audit as audit
        from experiments.bio_year_data import batch_digest,batch_statistics,add_counts
        from experiments.number_format_data import semantic_digest
        origin=dict(counters={},sample_chain=bytes(32).hex(),semantic_chain=bytes(32).hex())
        counters={};chain=bytes(32);semantic=bytes(32);logs=[];data=Corpus()
        for u in (START+1,START+2):
            raw,rows,recs=data.batch(u);h=batch_digest(rows,recs);sh=semantic_digest(raw)
            chain=hashlib.sha256(chain+bytes.fromhex(h)).digest();semantic=hashlib.sha256(semantic+bytes.fromhex(sh)).digest()
            increments=batch_statistics(rows,recs);add_counts(counters,increments)
            logs.append(dict(step=u,batch_sha256=h,semantic_batch_sha256=sh,sample_chain=chain.hex(),
                semantic_chain=semantic.hex(),increments=increments,loss=.5,condition_losses={'digits':.5},grad_norm_before_clip=1.,seconds=.1))
        states={a+'/'+s:dict(counters=counters,sample_chain=chain.hex(),semantic_chain=semantic.hex()) for a in ARCHES for s in SCHEDULES}
        with tempfile.TemporaryDirectory() as td,patch.object(audit,'ROOT',Path(td)),patch.object(audit,'FINAL',START+2):
            for a in ARCHES:
                for s in SCHEDULES:
                    root=Path(td)/a/s/'training';root.mkdir(parents=True)
                    rows=[dict(r,learning_rate=learning_rate(r['step'],s)) for r in logs]
                    (root/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            self.assertEqual(audit.replay(states,origin)['paired_branch_log_rows'],12)
            path=Path(td)/ARCHES[1]/'cooldown/training/metrics.jsonl'
            rows=[dict(r,learning_rate=learning_rate(r['step'],'cooldown')) for r in logs]
            for field,value in [('batch_sha256','bad'),('learning_rate',PEAK)]:
                damaged=copy.deepcopy(rows);damaged[1][field]=value
                path.write_text(''.join(json.dumps(r)+'\n' for r in damaged))
                with self.assertRaises(AssertionError):audit.replay(states,origin)

    def test_prediction_audit_rejects_consistently_misreported_accuracy(self):
        from experiments import arithmetic_cooldown_audit as audit
        from experiments.number_format_data import render
        from experiments.number_format_evaluate import score,summarize
        data=Corpus();row=render(data.development[0],'digits')
        ids=data.tokenizer.encode(row['completion']).ids+[50256]
        r=dict(row,generated_ids=ids,generated_text=row['completion'],finish_reason='eos')
        r.update(score(row,r['generated_text'],'eos'))
        with tempfile.TemporaryDirectory() as td,patch.object(audit,'load_rows',lambda *args:[row]):
            directory=Path(td);p=directory/'development.jsonl'
            def write():
                p.write_text(json.dumps(r)+'\n')
                (directory/'summary.json').write_text(json.dumps(dict(status='complete',checkpoint_sha256='test',
                    groups=['development'],architecture=ARCHES[0],schedule='constant',step=START,format='digits',
                    smoke=False,limit=None,test_evaluated=False,prediction_sha256={p.name:audit.digest(p)},
                    summary={'development':summarize([r])})))
            write();self.assertEqual(audit.audit_predictions(directory,ARCHES[0],'constant',START,'test'),1)
            r['correct']=False;write()
            with self.assertRaises(AssertionError):audit.audit_predictions(directory,ARCHES[0],'constant',START,'test')


class SubmissionTests(unittest.TestCase):
    def test_submission_is_idempotent_and_uncertainty_blocks_retries(self):
        from experiments import arithmetic_cooldown_workflow as wf
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'artifacts').mkdir();(root/'inputs.json').write_text('{}')
            old=Path.cwd();os.chdir(root)
            try:
                reply=Mock(stdout='12345\n',stderr='');reply.check_returncode.return_value=None
                with patch.object(wf,'INPUTS',root/'inputs.json'),patch.object(wf.subprocess,'run',return_value=reply) as call:
                    a=wf.submit('test','script',options=['--array=0-2%3']);self.assertEqual(a['job_id'],12345)
                    self.assertEqual(call.call_count,2);self.assertEqual(wf.submit('test','script',options=['--array=0-2%3']),a)
                    self.assertEqual(call.call_count,2)
                    (root/'artifacts/arithmetic_cooldown_uncertain_intent.json').write_text('{}')
                    with self.assertRaises(RuntimeError):wf.submit('uncertain','script')
                    with self.assertRaises(AssertionError):wf.submit('test','script',options=['--array=0'])
            finally:os.chdir(old)


if __name__=='__main__':unittest.main()
