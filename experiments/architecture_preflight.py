"""Bounded Slurm GPU software validation, not the research architecture sweep."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from experiments.architecture_runtime import configure_runtime
from torch.nn import functional as F
from bios.dataset import sha256
from bios.loop_model import ARCHITECTURES, LoopConfig, LoopGPT2RoPE, architecture_counts
from experiments.data import BioTokenStream
from experiments.verify_training import identical


def main():
    runtime = configure_runtime()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise SystemExit('Requires Slurm GPU allocation')
    torch.set_num_threads(4)
    root=Path('runs')/('architecture_preflight_'+os.environ['SLURM_JOB_ID'])
    root.mkdir(parents=True,exist_ok=False)
    sources=['bios/model.py','bios/loop_model.py','experiments/architecture_train.py',
             'experiments/architecture_evaluate.py','experiments/architecture_preflight.py','experiments/architecture_runtime.py',
             'experiments/data.py','experiments/evaluate.py','experiments/diagnose_storage.py',
             'experiments/context_train.py','experiments/verify_training.py',
             'docs/ARCHITECTURE_COMPARISON_PROTOCOL.md','scripts/submit_bouchet_architecture_preflight.sbatch',
             'data/generated/tokenized_pilot/report.json','data/generated/tokenized_pilot/manifest.json',
             'data/generated/bios_pilot/manifest.json','configs/scaling_plan.json']
    identity=dict(runtime=runtime,job_id=os.environ['SLURM_JOB_ID'],torch=str(torch.__version__),python=sys.version,
                  gpu=torch.cuda.get_device_name(),bf16=torch.cuda.is_bf16_supported(),
                  sha256={p:sha256(Path(p)) for p in sources})
    (root/'identity.json').write_text(json.dumps(identity,indent=2)+'\n')
    if not identity['bf16']:raise RuntimeError('Expected BF16 GPU')
    commands=[];checks={}
    def run(label,module,args):
        cmd=[sys.executable,'-m',module]+list(map(str,args));start=time.monotonic()
        with (root/(label+'.log')).open('w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
        record=dict(label=label,command=cmd,returncode=r.returncode,elapsed_seconds=time.monotonic()-start)
        commands.append(record)
        with (root/'commands.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
        if r.returncode:raise RuntimeError('Stage failed: '+label)
    def train(arch,phase,name,stop,resume=False,init=None):
        dest=root/arch/name
        args=['--architecture',arch,'--phase',phase,'--output',dest,'--device','cuda',
              '--steps',30 if phase=='bio' else 4,'--stop-at',stop,'--batch-size',4 if phase=='bio' else 64,
              '--grad-accumulation',8 if phase=='bio' else 1,'--sequence-length',512,
              '--learning-rate',0.001 if phase=='bio' else 0.0003,'--seed',101,'--save-every',10]
        if resume:args+=['--resume']
        if init:args+=['--init-from',init]
        run(arch+'_'+name+'_'+str(stop),'experiments.architecture_train',args)
        return dest/'checkpoint.pt'
    def compare(a,b):
        x=torch.load(a,map_location='cpu',weights_only=False);y=torch.load(b,map_location='cpu',weights_only=False)
        fields=('step','model','optimizer','numpy_rng','torch_rng','cuda_rng','python_rng','training_contract')
        result={key:identical(x[key],y[key]) for key in fields}
        if not all(result.values()):raise AssertionError(result)
        return result
    bio=BioTokenStream('data/generated/tokenized_pilot')
    for arch,(layers,reps) in ARCHITECTURES.items():
        full=train(arch,'bio','bio_full',30)
        split=train(arch,'bio','bio_split',10);train(arch,'bio','bio_split',30,True)
        item=dict(bio_resume=compare(full,split))
        qa=train(arch,'qa','qa_full',4,init=full)
        qs=train(arch,'qa','qa_split',2,init=full);train(arch,'qa','qa_split',4,True)
        item['qa_resume']=compare(qa,qs)
        for label,checkpoint,mode,extra in [('bio',full,'bio',[]),('qa',qa,'qa',[]),('context',qa,'qa',['--context'])]:
            run(arch+'_eval_'+label,'experiments.architecture_evaluate',
                ['--checkpoint',checkpoint,'--output',root/arch/('eval_'+label),'--mode',mode,
                 '--people',16,'--subset-validation','--device','cuda']+extra)
        torch.manual_seed(101)
        config=LoopConfig(n_layers=layers,repetitions=reps)
        model=LoopGPT2RoPE(config).cuda().train()
        opt=torch.optim.AdamW(model.parameters(),lr=0.001,betas=(0.9,0.95),weight_decay=0.02)
        x,y=bio.batch(4,512,'cuda',np.random.default_rng(101))
        def step():
            opt.zero_grad(set_to_none=True)
            for _ in range(8):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss=F.cross_entropy(model(x).flatten(0,1),y.flatten())/8
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
        for _ in range(5):step()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        for _ in range(20):step()
        torch.cuda.synchronize();seconds=time.monotonic()-start
        item['benchmark']=dict(updates=20,tokens_per_update=16384,seconds=seconds,
            tokens_per_second=20*16384/seconds,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            estimated_training_seconds_without_io=37384*seconds/20)
        item['parameter_counts']=architecture_counts(config,1177)
        checks[arch]=item
        del model,opt,x,y;torch.cuda.empty_cache()
        print(json.dumps({arch:item}),flush=True)
    (root/'checkpoint_hashes.json').write_text(json.dumps({str(p):sha256(p) for p in root.glob('*/*/checkpoint.pt')},indent=2)+'\n')
    (root/'complete.json').write_text(json.dumps(dict(status='passed',software_only=True,
        test_evaluated=False,checks=checks,stages=len(commands)),indent=2)+'\n')


if __name__=='__main__':main()
