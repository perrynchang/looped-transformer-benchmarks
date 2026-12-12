"""Architecture treatments on the frozen digit arithmetic stream."""
import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from experiments.architecture_runtime import configure_runtime
from experiments.manipulation_pilot_data import collate
from experiments.digit_depth_spec import (ARCHES, COUNTS, REFERENCE, BATCH, DATA, INPUTS, comparable, reference_contract,
    atomic_json, atomic_save, contract, digest, fingerprints, learning_rate)
from experiments.bio_year_spec import load_initial
from experiments.bio_year_train import update, make_optimizer
from experiments.bio_year_data import batch_digest, batch_statistics, add_counts
from experiments.number_format_data import Corpus, semantic_digest


def validate_state(state, arch, research=True):
    from experiments.matched_mixed_model import research_config
    c=state['contract']
    if state['phase']!='digit_depth' or c['architecture']!=arch or c['format']!='digits':
        raise ValueError('Wrong state identity')
    expected=contract(arch,c['microbatch'],c['smoke'],c['runtime'])
    if c!=expected or state['model_config']!=research_config(arch).__dict__:
        raise ValueError('Changed state contract')
    if research and (c['smoke'] or c['runtime']['device']!='cuda'):
        raise ValueError('Smoke checkpoint is not research')
    if not 0<=state['step']<=50000 or any(len(bytes.fromhex(state[k]))!=32 for k in ('sample_chain','semantic_chain')):
        raise ValueError('Invalid counters')
    if sum(v['examples'] for v in state['counters'].values())!=state['step']*BATCH:
        raise ValueError('Invalid total examples')
    return c


def train(args):
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _train(args)


def _train(args):
    if not 0<=args.stop_at<=50000 or (not args.smoke and args.device!='cuda'):
        raise ValueError('Invalid research budget/device')
    if args.architecture==REFERENCE and not args.smoke:raise ValueError('Reuse the audited reference; do not retrain it')
    runtime=configure_runtime();torch.set_num_threads(4)
    runtime.update(device=args.device,torch=str(torch.__version__),numpy=str(np.__version__))
    if args.device=='cuda' and not torch.cuda.is_bf16_supported():raise ValueError('BF16 required')
    fingerprints()
    data=Corpus('digits')
    report=json.loads((DATA/'report.json').read_text())
    for k,h in report['formats']['digits']['sample_batches'].items():
        raw,rows,recs=data.batch(int(k))
        assert batch_digest(rows,recs)==h['tokens'] and semantic_digest(raw)==h['semantic'],'Cross-platform stream differs'
    c=contract(args.architecture,args.microbatch,args.smoke,runtime)
    if not args.smoke and comparable(c)!=comparable(reference_contract()):raise ValueError('Research recipe/runtime differs from reference')
    checkpoint=args.output/'checkpoint.pt'
    existing=[p for p in args.output.iterdir() if p.name!='run.lock']
    if not args.resume and existing:raise ValueError('Use fresh output or explicit resume')
    model=load_initial(args.architecture,args.device)
    random.seed(101);np.random.seed(101);torch.manual_seed(101)
    optimizer=make_optimizer(model)
    step=0;chain=bytes(32);semantic=bytes(32);counters={}
    logpath=args.output/'metrics.jsonl'
    if args.resume:
        state=torch.load(checkpoint,map_location=args.device,weights_only=False)
        validate_state(state,args.architecture,research=not args.smoke)
        if state['contract']!=c or state['step']>args.stop_at:raise ValueError('Resume contract or budget differs')
        model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer'])
        step=state['step'];chain=bytes.fromhex(state['sample_chain']);counters=state['counters'];semantic=bytes.fromhex(state['semantic_chain'])
        torch.set_rng_state(state['torch_rng'].cpu());random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        if args.device=='cuda':torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
        lines=logpath.read_text().splitlines() if logpath.exists() else []
        logs=[json.loads(x) for x in lines]
        kept=[r for r in logs if r['step']<=step]
        if [r['step'] for r in kept]!=list(range(1,step+1)):raise ValueError('Missing checkpoint metrics')
        if kept and (kept[-1]['sample_chain']!=chain.hex() or kept[-1]['semantic_chain']!=semantic.hex()):raise ValueError('Checkpoint and log disagree')
        if len(kept)!=len(logs):
            backup=args.output/f'metrics.interrupted-{time.time_ns()}.jsonl'
            logpath.rename(backup)
            logpath.write_text(''.join(json.dumps(x)+'\n' for x in kept))
        del state
    atomic_json(args.output/'run.json',dict(contract=c,model_config=model.config.__dict__,parameters=COUNTS[args.architecture]))
    def save():
        state=dict(phase='digit_depth',contract=c,step=step,model=model.state_dict(),
                   model_config=model.config.__dict__,optimizer=optimizer.state_dict(),counters=counters,
                   sample_chain=chain.hex(),semantic_chain=semantic.hex(),torch_rng=torch.get_rng_state(),python_rng=random.getstate(),
                   numpy_rng=np.random.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if args.device=='cuda' else None)
        atomic_save(checkpoint,state)
    if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
    with logpath.open('a') as log:
        for u in range(step+1,args.stop_at+1):
            if args.device=='cuda':torch.cuda.synchronize()
            start=time.perf_counter()
            raw,rows,records=data.batch(u)
            loss,means,norm=update(model,optimizer,rows,records,args.microbatch,args.device,u)
            increments=batch_statistics(rows,records);add_counts(counters,increments)
            h=batch_digest(rows,records);chain=hashlib.sha256(chain+bytes.fromhex(h)).digest()
            sh=semantic_digest(raw);semantic=hashlib.sha256(semantic+bytes.fromhex(sh)).digest()
            if args.device=='cuda':torch.cuda.synchronize()
            step=u
            record=dict(step=u,loss=loss,condition_losses=means,grad_norm_before_clip=norm,
                        learning_rate=learning_rate(u),batch_sha256=h,sample_chain=chain.hex(),
                        semantic_batch_sha256=sh,semantic_chain=semantic.hex(),increments=increments,seconds=time.perf_counter()-start,
                        peak_cuda_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else 0)
            log.write(json.dumps(record,allow_nan=False)+'\n');log.flush()
            if u==1 or u%100==0 or u==args.stop_at:print(json.dumps(record),flush=True)
            if u%1000==0:save()
    save()
    return checkpoint


def parser():
    p=argparse.ArgumentParser()
    p.add_argument('--architecture',choices=ARCHES,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stop-at',type=int,default=50000)
    p.add_argument('--microbatch',type=int,choices=(16,),default=16)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true')
    return p


if __name__=='__main__':train(parser().parse_args())
