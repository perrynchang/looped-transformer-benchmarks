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
from experiments.arithmetic_duration_spec import Corpus,ARCHES,START,FINAL,LR
from experiments.number_format_data import Corpus as OriginalCorpus
from experiments.number_format_audit import independent_batch


class DataTests(unittest.TestCase):
    def test_historical_stream_and_extension_match_independent_sampler(self):
        data=Corpus();old=OriginalCorpus('digits')
        for u in (1,10000,10001,49999,50000):self.assertEqual(data.batch(u),old.batch(u))
        for u in (50001,50002,75000,100000,150000,200000):
            raw,rows,recs=data.batch(u)
            self.assertEqual((raw,rows,recs),independent_batch(data,u))
            self.assertEqual(len(rows),256)
            self.assertEqual(set(r['n'] for r in raw),{2,4,8})
            self.assertTrue(all((r['numbers'][0],tuple(sorted(r['numbers'][1:]))) not in data.reserved for r in raw))
        for u in (0,200001,True):
            with self.assertRaises(ValueError):data.batch(u)
        self.assertEqual((FINAL-START)*256,38400000)
        self.assertEqual(LR,1e-5)


class DriverTests(unittest.TestCase):
    def test_parent_optimizer_rng_and_exact_recovery(self):
        from experiments import arithmetic_duration_train as tr
        from experiments.architecture_runtime import configure_runtime
        from experiments.bio_year_train import make_optimizer,update
        cfg=LoopConfig(d_model=8,n_heads=1,n_layers=1,repetitions=2)
        class TinyCorpus:
            def batch(self,u):
                raw=[dict(n=2,numbers=[1900,u],answer=str(1900+u),example_id=f'{u}:{i}') for i in range(256)]
                return raw,[dict(r,condition='digits') for r in raw],[([11,(u-START)%7+3,50256],1) for _ in raw]
        def contract(a,s,r):return dict(architecture=a,smoke=s,runtime=r)
        with tempfile.TemporaryDirectory() as td,contextlib.ExitStack() as stack:
            root=Path(td);manifest=root/'inputs.json';manifest.write_text('{"sample_batches":{}}')
            runtime=configure_runtime();runtime.update(device='cpu',torch=str(torch.__version__),numpy=str(np.__version__))
            random.seed(5);np.random.seed(5);torch.manual_seed(5)
            model=LoopGPT2RoPE(cfg);opt=make_optimizer(model)
            _,rows,recs=TinyCorpus().batch(START);update(model,opt,rows,recs,16,'cpu',START)
            for v in opt.state.values():v['step'].fill_(START)
            source=root/'source.pt'
            initial=dict(phase='old',contract=dict(runtime=runtime),step=START,model=model.state_dict(),
                model_config=cfg.__dict__,optimizer=opt.state_dict(),
                counters={'digits:2':dict(examples=START*256,input_tokens=START*256*3,target_tokens=START*256*2)},
                sample_chain=bytes(32).hex(),semantic_chain=bytes(32).hex(),
                torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),cuda_rng=None)
            torch.save(initial,source)
            parent=dict(path=str(source),sha256=tr.digest(source))
            for name,value in dict(Corpus=TinyCorpus,INPUTS=manifest,fingerprints=lambda:{},contract=contract,
                parent=lambda a:parent,validate_parent=lambda s,a:None).items():stack.enter_context(patch.object(tr,name,value))
            stack.enter_context(patch('experiments.matched_mixed_model.research_config',lambda a:cfg))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            def run(name,step,resume=False):
                tr.train(SimpleNamespace(output=root/name,architecture=ARCHES[1],stop_at=step,smoke=True,device='cpu',resume=resume))
            run('zero',START)
            zero=torch.load(root/'zero/checkpoint.pt',weights_only=False)
            stable=lambda s:{k:v for k,v in s.items() if k not in ('phase','contract')}
            self.assertTrue(equal(stable(initial),stable(zero)))
            run('whole',START+4);run('split',START+2)
            log=root/'split/metrics.jsonl'
            with log.open('a') as f:f.write(json.dumps(dict(step=START+3))+'\n')
            run('split',START+4,True)
            a=torch.load(root/'whole/checkpoint.pt',weights_only=False);b=torch.load(root/'split/checkpoint.pt',weights_only=False)
            self.assertTrue(equal(a,b))
            self.assertTrue(all(int(v['step'])==START+4 for v in a['optimizer']['state'].values()))
            self.assertTrue(all(v['lr']==LR for v in a['optimizer']['param_groups']))
            self.assertEqual(sum(x['examples'] for x in a['counters'].values()),(START+4)*256)
            self.assertEqual(len(list((root/'split').glob('metrics.interrupted-*.jsonl'))),1)
            with self.assertRaises(ValueError):run('whole',START+4)
            with self.assertRaises(AssertionError):run('split',START+3,True)
            self.assertEqual(tr.digest(source),parent['sha256'])

    def test_submission_is_idempotent_and_uncertainty_blocks_retries(self):
        from experiments import arithmetic_duration_workflow as wf
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'artifacts').mkdir();(root/'inputs.json').write_text('{}')
            old=Path.cwd();os.chdir(root)
            try:
                reply=Mock(stdout='12345\n',stderr='');reply.check_returncode.return_value=None
                with patch.object(wf,'INPUTS',root/'inputs.json'),patch.object(wf.subprocess,'run',return_value=reply) as call:
                    a=wf.submit('test','script',options=['--array=0-2%3']);self.assertEqual(a['job_id'],12345)
                    self.assertEqual(call.call_count,2)
                    self.assertEqual(wf.submit('test','script',options=['--array=0-2%3']),a)
                    self.assertEqual(call.call_count,2)
                    (root/'artifacts/arithmetic_duration_uncertain_intent.json').write_text('{}')
                    with self.assertRaises(RuntimeError):wf.submit('uncertain','script')
                    with self.assertRaises(AssertionError):wf.submit('test','script',options=['--array=0'])
            finally:os.chdir(old)


class AuditTests(unittest.TestCase):
    def test_independent_replay_detects_a_single_corrupted_model_batch(self):
        from experiments import arithmetic_duration_audit as audit
        from experiments.bio_year_data import batch_digest,batch_statistics,add_counts
        from experiments.number_format_data import semantic_digest
        origin=dict(counters={},sample_chain=bytes(32).hex(),semantic_chain=bytes(32).hex())
        counters={};chain=bytes(32);semantic=bytes(32);logs=[];data=Corpus()
        for u in (START+1,START+2):
            raw,rows,recs=data.batch(u);h=batch_digest(rows,recs);sh=semantic_digest(raw)
            chain=hashlib.sha256(chain+bytes.fromhex(h)).digest();semantic=hashlib.sha256(semantic+bytes.fromhex(sh)).digest()
            increments=batch_statistics(rows,recs);add_counts(counters,increments)
            logs.append(dict(step=u,batch_sha256=h,semantic_batch_sha256=sh,sample_chain=chain.hex(),
                semantic_chain=semantic.hex(),increments=increments,learning_rate=LR,loss=.5,
                condition_losses={'digits':.5},grad_norm_before_clip=1.,seconds=.1))
        states={a:dict(counters=counters,sample_chain=chain.hex(),semantic_chain=semantic.hex()) for a in ARCHES}
        with tempfile.TemporaryDirectory() as td,patch.object(audit,'ROOT',Path(td)),patch.object(audit,'FINAL',START+2):
            for a in ARCHES:
                root=Path(td)/a/'training';root.mkdir(parents=True)
                (root/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in logs))
            result=audit.replay(states,origin)
            self.assertEqual(result['paired_model_log_rows'],6)
            damaged=copy.deepcopy(logs);damaged[1]['batch_sha256']='bad'
            (Path(td)/ARCHES[1]/'training/metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in damaged))
            with self.assertRaises(AssertionError):audit.replay(states,origin)


if __name__=='__main__':unittest.main()
