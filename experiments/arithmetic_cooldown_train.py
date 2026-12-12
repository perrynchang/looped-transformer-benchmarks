"""Continue actual model, AdamW and RNG state; preserve all historical files."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from bios.loop_model import LoopConfig,LoopGPT2RoPE
from experiments.architecture_runtime import configure_runtime
from experiments.bio_year_train import make_optimizer,example_losses
from experiments.manipulation_pilot_data import collate
from contextlib import nullcontext
from experiments.bio_year_data import batch_digest,batch_statistics,add_counts
from experiments.number_format_data import semantic_digest
from experiments.arithmetic_cooldown_spec import (ARCHES,COUNTS,START,FINAL,PEAK,SCHEDULES,learning_rate,BATCH,INPUTS,Corpus,
    atomic_json,atomic_save,digest,fingerprints,parent,contract,validate_parent)


def update(model,optimizer,rows,records,microbatch,device,step,schedule):
    """Historical update rule with only the explicit learning-rate rule replaced."""
    if len(rows)!=len(records):raise ValueError('Mismatched batch')
    order=sorted(range(len(records)),key=lambda i:(len(records[i][0]),i))
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:group['lr']=learning_rate(step,schedule)
    losses=np.zeros(len(records),dtype=np.float64);model.train()
    for start in range(0,len(order),microbatch):
        selected=order[start:start+microbatch]
        x,y,mask=collate([records[i] for i in selected],50256,512,device)
        amp=torch.autocast('cuda',dtype=torch.bfloat16) if device=='cuda' else nullcontext()
        with amp:
            logits=model(x,mask);per_example=example_losses(logits,y)
            loss=per_example.sum()/len(records)
        if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
        loss.backward();losses[selected]=per_example.detach().double().cpu().numpy()
        del logits,per_example,loss
    norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
    optimizer.step()
    means={c:float(np.mean([losses[i] for i,r in enumerate(rows) if r['condition']==c]))
        for c in sorted({r['condition'] for r in rows})}
    return float(losses.mean()),means,norm


def validate_state(state,arch,schedule,research=True):
    from experiments.matched_mixed_model import research_config
    c=state['contract']
    assert state['phase']=='arithmetic_cooldown' and c==contract(arch,schedule,c['smoke'],c['runtime'])
    assert state['model_config']==research_config(arch).__dict__
    assert START<=state['step']<=FINAL
    assert sum(v['examples'] for v in state['counters'].values())==state['step']*BATCH
    assert all(len(bytes.fromhex(state[k]))==32 for k in ('sample_chain','semantic_chain'))
    assert state['optimizer']['param_groups'][0]['lr']==learning_rate(state['step'],schedule)
    if research:assert not c['smoke'] and c['runtime']['device']=='cuda'
    return c


def train(args):
    if not START<=args.stop_at<=FINAL or (not args.smoke and args.device!='cuda'):
        raise ValueError('Invalid continuation budget/device')
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _train(args)


def _train(args):
    runtime=configure_runtime();torch.set_num_threads(4)
    runtime.update(device=args.device,torch=str(torch.__version__),numpy=str(np.__version__))
    if args.device=='cuda' and not torch.cuda.is_bf16_supported():raise ValueError('BF16 required')
    fingerprints();c=contract(args.architecture,args.schedule,args.smoke,runtime)
    checkpoint=args.output/'checkpoint.pt';logpath=args.output/'metrics.jsonl'
    if not args.resume and any(p.name!='run.lock' for p in args.output.iterdir()):
        raise ValueError('Fresh continuation needs an empty output')
    source=parent(args.architecture)
    if args.resume:
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        validate_state(state,args.architecture,args.schedule,research=not args.smoke)
        assert state['contract']==c
    else:
        assert digest(source['path'])==source['sha256']
        state=torch.load(source['path'],map_location='cpu',weights_only=False)
        validate_parent(state,args.architecture)
        assert state['contract']['runtime']==runtime,'Continuation runtime differs from parent'
    step=state['step'];assert step<=args.stop_at
    model=LoopGPT2RoPE(LoopConfig(**state['model_config'])).to(args.device)
    model.load_state_dict(state['model'],strict=True)
    optimizer=make_optimizer(model);optimizer.load_state_dict(state['optimizer'])
    chain=bytes.fromhex(state['sample_chain']);semantic=bytes.fromhex(state['semantic_chain'])
    counters=state['counters']
    torch.set_rng_state(state['torch_rng'].cpu());random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
    if args.device=='cuda':torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
    del state
    if args.resume:
        logs=[json.loads(x) for x in logpath.read_text().splitlines()]
        kept=[r for r in logs if r['step']<=step]
        assert [r['step'] for r in kept]==list(range(START+1,step+1))
        if kept:assert (kept[-1]['sample_chain'],kept[-1]['semantic_chain'])==(chain.hex(),semantic.hex())
        if len(kept)!=len(logs):
            logpath.rename(args.output/f'metrics.interrupted-{time.time_ns()}.jsonl')
            logpath.write_text(''.join(json.dumps(r)+'\n' for r in kept))
    data=Corpus();report=json.loads(INPUTS.read_text())
    for u,h in report['sample_batches'].items():
        raw,rows,recs=data.batch(int(u))
        assert dict(tokens=batch_digest(rows,recs),semantic=semantic_digest(raw))==h
    atomic_json(args.output/'run.json',dict(contract=c,model_config=model.config.__dict__,parameters=COUNTS[args.architecture]))
    def save():
        atomic_save(checkpoint,dict(phase='arithmetic_cooldown',contract=c,step=step,model=model.state_dict(),
            model_config=model.config.__dict__,optimizer=optimizer.state_dict(),counters=counters,
            sample_chain=chain.hex(),semantic_chain=semantic.hex(),torch_rng=torch.get_rng_state(),
            python_rng=random.getstate(),numpy_rng=np.random.get_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if args.device=='cuda' else None))
    if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
    with logpath.open('a') as log:
        for u in range(step+1,args.stop_at+1):
            if args.device=='cuda':torch.cuda.synchronize()
            begin=time.perf_counter();raw,rows,recs=data.batch(u)
            loss,means,norm=update(model,optimizer,rows,recs,16,args.device,u,args.schedule)
            assert all(g['lr']==learning_rate(u,args.schedule) for g in optimizer.param_groups)
            counts=batch_statistics(rows,recs);add_counts(counters,counts)
            h=batch_digest(rows,recs);sh=semantic_digest(raw)
            chain=hashlib.sha256(chain+bytes.fromhex(h)).digest()
            semantic=hashlib.sha256(semantic+bytes.fromhex(sh)).digest()
            if args.device=='cuda':torch.cuda.synchronize()
            step=u;r=dict(step=u,loss=loss,condition_losses=means,grad_norm_before_clip=norm,
                learning_rate=learning_rate(u,args.schedule),batch_sha256=h,semantic_batch_sha256=sh,sample_chain=chain.hex(),
                semantic_chain=semantic.hex(),increments=counts,seconds=time.perf_counter()-begin,
                peak_cuda_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else 0)
            log.write(json.dumps(r,allow_nan=False)+'\n');log.flush()
            if u%100==0 or u==args.stop_at:print(json.dumps(r),flush=True)
            if u%1000==0:save()
    save();return checkpoint


def parser():
    p=argparse.ArgumentParser();p.add_argument('--architecture',choices=ARCHES,required=True)
    p.add_argument('--schedule',choices=SCHEDULES,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--stop-at',type=int,default=FINAL)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true')
    return p


if __name__=='__main__':train(parser().parse_args())
