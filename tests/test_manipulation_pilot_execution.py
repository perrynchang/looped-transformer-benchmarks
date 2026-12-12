"""Real-checkpoint recovery, lineage, and generation-boundary checks."""
import copy
import csv
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from tests.archive_fixtures import requires_files
from unittest.mock import patch
import numpy as np
import torch
from tokenizers import Tokenizer
from bios.dataset import read_jsonl
from bios.loop_model import load_model
from experiments.manipulation_pilot_train import train
from experiments.manipulation_pilot_runtime import (INIT,SOURCE,TOKENS,atomic_save,export,
    load_evaluation,adapter_from_state,validate,fingerprints)
from experiments.manipulation_pilot_data import TaskRecords
from experiments import manipulation_pilot_evaluate as evaluation
from experiments import manipulation_pilot_retention as retention
from experiments.manipulation_pilot_study import gate

DEVICE=os.environ.get('MANIP_TEST_DEVICE','cpu')
INITIAL=INIT if INIT.exists() else Path('artifacts/fresh_mixed_archive04_step37384.pt')
TIMING={'update_seconds','peak_cuda_allocated_bytes','peak_cuda_reserved_bytes'}


def equal_nested(a,b):
    if isinstance(a,torch.Tensor): return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray): return np.array_equal(a,b)
    if isinstance(a,dict): return a.keys()==b.keys() and all(equal_nested(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)): return len(a)==len(b) and all(equal_nested(x,y) for x,y in zip(a,b))
    return a==b


def read_state(path): return torch.load(path,map_location='cpu',weights_only=False)


def metrics(path):
    with Path(path).open() as f: return list(csv.DictReader(f))


def stable_metrics(path): return [{k:v for k,v in r.items() if k not in TIMING} for r in metrics(path)]


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def args(self,stop=0):
        return SimpleNamespace(task='birth_month_even',fmt='direct',output=self.root/'training',
            init_from=INITIAL,stop_at=stop,batch_size=2,device=DEVICE,smoke=True,resume=False)

    def zero(self):
        args=self.args();path=train(args);return args,path,read_state(path)

    @requires_files(INITIAL)
    def test_exact_resume_and_crash_metric_preservation(self):
        args=self.args(3);continuous=train(args);a=read_state(continuous)
        original_metrics=stable_metrics(args.output/'metrics.csv')
        args.output=self.root/'resumed';args.stop_at=1;train(args)
        path=args.output/'metrics.csv';rows=path.read_text().splitlines()
        path.write_text(path.read_text()+rows[-1].replace('1,','2,',1)+'\n')
        args.resume=True;args.stop_at=3;b=read_state(train(args))
        self.assertTrue(equal_nested(a,b))
        self.assertEqual(original_metrics,stable_metrics(path))
        self.assertEqual(len(list(args.output.glob('metrics.interrupted-*.csv'))),1)
        self.assertEqual(b['counters']['examples'],6)

    @requires_files(INITIAL)
    def test_corrupt_ledger_metrics_and_contract_rejected(self):
        args=self.args(1);path=train(args);original=read_state(path);args.resume=True
        for key in ('examples','supervised_tokens','input_tokens'):
            s=copy.deepcopy(original);s['counters'][key]+=1;atomic_save(path,s)
            with self.assertRaisesRegex(ValueError,'counters'): train(args)
        s=copy.deepcopy(original);s['training_contract']['actual_batch_size']=3;atomic_save(path,s)
        with self.assertRaisesRegex(ValueError,'contract'): train(args)
        atomic_save(path,original);log=args.output/'metrics.csv';text=log.read_text()
        log.write_text(text.splitlines()[0]+'\n')
        with self.assertRaisesRegex(ValueError,'metrics'): train(args)
        log.write_text(text+text.splitlines()[-1]+'\n')
        with self.assertRaisesRegex(ValueError,'metrics'): train(args)

    @requires_files(INITIAL)
    def test_zero_adapter_and_merged_export_match(self):
        args,path,state=self.zero();out=self.root/'merged.pt';export(path,out)
        merged,_=load_evaluation(out,DEVICE,smoke=True)
        base,_=load_model(INITIAL,DEVICE)
        d=TaskRecords(SOURCE,TOKENS,args.task,args.fmt);x,_,mask=d.training_batch([0,1],DEVICE)
        with torch.no_grad(): self.assertTrue(torch.equal(base(x,mask),merged(x,mask)))
        with self.assertRaisesRegex(ValueError,'overwrite'): export(path,out)
        with self.assertRaisesRegex(ValueError,'Smoke'): load_evaluation(out,DEVICE,smoke=False)
        with self.assertRaisesRegex(ValueError,'mismatch'): load_evaluation(out,DEVICE,fmt='cot',smoke=True)
        args.resume=True;atomic_save(path,read_state(out))
        with self.assertRaisesRegex(ValueError,'merged'): train(args)

    @requires_files(INITIAL)
    def test_frozen_base_and_nonzero_merge(self):
        args=self.args(1);state=read_state(train(args));model=adapter_from_state(state,DEVICE).eval()
        original=read_state(INITIAL)['model']
        for name,p in model.named_parameters():
            if not p.requires_grad:
                key=name.removeprefix('base.').replace('.qkv.base.','.qkv.')
                self.assertTrue(torch.equal(p.detach().cpu(),original[key]),name)
        self.assertGreater(int(torch.count_nonzero(model.embedding.a)),0)
        d=TaskRecords(SOURCE,TOKENS,args.task,args.fmt);x,_,mask=d.training_batch([0,1],DEVICE)
        with torch.no_grad(): self.assertTrue(torch.allclose(model(x,mask),model.merged()(x,mask),atol=1e-5,rtol=1e-5))

    def test_research_and_budget_guards(self):
        args=self.args();args.smoke=False;args.device='cpu'
        with self.assertRaisesRegex(ValueError,'Research requires'): train(args)
        args = self.args(stop=5001)
        with self.assertRaisesRegex(ValueError,'budget'): train(args)

    @requires_files(INITIAL)
    def test_changed_checkpoint_sources_are_rejected(self):
        _, _, state = self.zero()
        state['training_contract']['implementation_sha256'] = {}
        with self.assertRaisesRegex(ValueError,'source mismatch'): validate(state)

    @requires_files(INITIAL)
    def test_generation_prompts_exclude_gold_and_targets_have_one_eos(self):
        args,path,_=self.zero();merged=self.root/'merged.pt';export(path,merged)
        captured=[];likelihood=[]
        def gen(model,prompts,eos,cap,device):
            captured.extend(copy.deepcopy(prompts));return [dict(ids=[eos],finish_reason='eos') for _ in prompts]
        def losses(model,sequences,eos,device):
            likelihood.extend(copy.deepcopy(sequences));return [[0.]*len(s) for s in sequences]
        ea=SimpleNamespace(checkpoint=merged,output=self.root/'task',task=args.task,fmt=args.fmt,
                           device=DEVICE,batch_size=16,smoke=True,limit=2)
        with patch.object(evaluation,'greedy_generate',gen),patch.object(evaluation,'token_losses',losses): evaluation.run(ea)
        tok=Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
        rows=list(read_jsonl(ea.output/'predictions.jsonl'));self.assertEqual(len(rows),4)
        for row,p,s in zip(rows,captured,likelihood):
            self.assertEqual(p,[50256]+tok.encode(row['prompt']).ids)
            self.assertEqual(s[len(p):],tok.encode(row['prompt']+' '+row['answer']+'.').ids[len(p)-1:]+[50256])
        for mode in ('qa','bio'):
            captured.clear();likelihood.clear()
            ra=SimpleNamespace(checkpoint=merged,output=self.root/mode,mode=mode,people=2,
                subset_validation=True,device=DEVICE,batch_size=16,smoke=True)
            _,expected=retention.probes(mode,tok,2,True)
            with patch.object(retention,'greedy_generate',gen),patch.object(retention,'token_losses',losses): retention.run(ra)
            for r,p,s in zip(expected,captured,likelihood):
                self.assertEqual(p,r['prompt_ids'])
                self.assertEqual(s[len(p):],r['target_ids']+([50256] if mode=='qa' else []))
            self.assertEqual(len(expected),len(captured))

    def test_research_population_limits_rejected(self):
        a=SimpleNamespace(output=self.root/'out',smoke=False,limit=1,batch_size=16)
        with self.assertRaisesRegex(ValueError,'full populations'): evaluation.run(a)
        a=SimpleNamespace(output=self.root/'out',smoke=False,people=2,subset_validation=True,batch_size=16)
        with self.assertRaisesRegex(ValueError,'population'): retention.run(a)

    def test_preflight_gate_requires_exact_identity(self):
        path=self.root/'passed.json';current={'sha256':{'example.py': 'test-source-identity'}}
        doc=dict(status='passed',identity=current,all_eight_branches_verified=True)
        path.write_text(json.dumps(doc));gate(path,current)
        for key,value in [('status','running'),('all_eight_branches_verified',False),('identity',{})]:
            bad=dict(doc);bad[key]=value;path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError,'preflight'): gate(path,current)


if __name__=='__main__': unittest.main()
