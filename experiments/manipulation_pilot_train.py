"""Fixed-budget LoRA task adaptation with exact, atomic recovery."""
import argparse
from contextlib import nullcontext
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from bios.loop_model import load_model
from bios.qa_adapter import LoRAExtraction, parameter_counts
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json, reconcile_metrics
from experiments.manipulation_pilot_spec import (TASKS, FORMATS, contract, digest,
    learning_rate, validate_initial_state)
from experiments.manipulation_pilot_data import TaskRecords, EpochSampler
from experiments.manipulation_pilot_runtime import (INIT, SOURCE, TOKENS, fingerprints,
    atomic_save, validate)


def train(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _train(args)


def _train(args):
    runtime = configure_runtime()
    torch.set_num_threads(4)
    if not 0 <= args.stop_at <= 5000 or args.batch_size < 1:
        raise ValueError('Invalid update/batch budget')
    if not args.smoke and (args.device != 'cuda' or args.batch_size != 48):
        raise ValueError('Research requires CUDA and batch 48')
    if args.device == 'cuda' and not torch.cuda.is_bf16_supported():
        raise ValueError('BF16 CUDA required')
    data = TaskRecords(SOURCE, TOKENS, args.task, args.fmt)
    c = contract(args.task, args.fmt)
    c.update(runtime=runtime, device_type=args.device, torch_version=str(torch.__version__),
        smoke=args.smoke, actual_batch_size=args.batch_size,
        data_hashes=dict(data.hashes), implementation_sha256=fingerprints())
    checkpoint = args.output/'checkpoint.pt'
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Choose fresh output or explicit resume')
    random.seed(101)
    base, initial = load_model(args.init_from, args.device)
    validate_initial_state(initial, digest(args.init_from))
    if initial['token_report_sha256'] != digest(TOKENS/'report.json'):
        raise ValueError('Wrong initialization tokenizer')
    torch.manual_seed(101)  # Reset after base construction: identical adapters in every branch.
    model = LoRAExtraction(base).to(args.device)
    counts = parameter_counts(model)
    if counts['trainable'] != 1628704:
        raise ValueError('Unexpected adapter parameters')
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=.0003, betas=(.9,.95), eps=1e-6, weight_decay=.01)
    sampler = EpochSampler(data.count)
    exposures = np.zeros(data.count,dtype=np.int64)
    counters = dict(examples=0,supervised_tokens=0,input_tokens=0,padded_input_tokens=0)
    step, chain = 0, bytes(32)
    target_lengths = np.array([len(data.target_ids(i)) for i in range(data.count)])
    input_lengths = np.array([len(data.record(i)[0]) for i in range(data.count)])
    if args.resume:
        state = torch.load(checkpoint,map_location=args.device,weights_only=False)
        validate(state,args.task,args.fmt,research=not args.smoke)
        if state['training_contract'] != c or state.get('evaluation_only'):
            raise ValueError('Resume contract changed or checkpoint is merged')
        step = state['step']
        if not 0 <= step <= args.stop_at:
            raise ValueError('Cannot rewind or extend schedule')
        sampler.load_state_dict(state['sampler'])
        exposures = state['exposures'].cpu().numpy().copy()
        counters = dict(state['counters'])
        if (exposures.shape!=(data.count,) or np.any(exposures<0)
                or int(exposures.sum()) != step*args.batch_size
                or sampler.consumed != step*args.batch_size
                or counters['examples'] != step*args.batch_size
                or counters['supervised_tokens'] != int(exposures @ target_lengths)
                or counters['input_tokens'] != int(exposures @ input_lengths)):
            raise ValueError('Corrupt exposure/token counters')
        chain = bytes.fromhex(state['sample_chain_sha256'])
        if len(chain)!=32: raise ValueError('Invalid sample chain')
        model.load_state_dict(state['model'],strict=True)
        optimizer.load_state_dict(state['optimizer'])
        random.setstate(state['python_rng'])
        torch.set_rng_state(state['torch_rng'].cpu())
        if args.device=='cuda': torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
        reconcile_metrics(args.output,step)
        logpath=args.output/'metrics.csv'
        if not logpath.exists(): raise ValueError('Missing checkpoint metrics')
        with logpath.open() as file: rows=list(csv.DictReader(file))
        if [int(r['step']) for r in rows] != list(range(1,step+1)):
            raise ValueError('Missing or duplicated checkpoint metrics')
        if rows and (rows[-1]['sample_chain_sha256']!=chain.hex() or any(
                int(rows[-1][k+'_seen'])!=v for k,v in counters.items())):
            raise ValueError('Metrics disagree with checkpoint counters')
    args.output.mkdir(parents=True,exist_ok=True)
    atomic_json(args.output/'run.json',dict(training_contract=c,parameter_counts=counts,model_config=model.config.__dict__))
    def save():
        atomic_save(checkpoint,dict(phase='manipulation_pilot',step=step,model=model.state_dict(),
            optimizer=optimizer.state_dict(),model_config=model.config.__dict__,training_contract=c,
            token_report_sha256=digest(TOKENS/'report.json'),parameter_counts=counts,
            sampler=sampler.state_dict(),exposures=torch.from_numpy(exposures.copy()),
            counters=counters, sample_chain_sha256=chain.hex(),python_rng=random.getstate(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if args.device=='cuda' else None))
    fields=['step','learning_rate','loss','examples','supervised_tokens','input_tokens','padded_input_tokens',
            'examples_seen','supervised_tokens_seen','input_tokens_seen','padded_input_tokens_seen',
            'sample_chain_sha256','update_seconds','peak_cuda_allocated_bytes','peak_cuda_reserved_bytes']
    logpath=args.output/'metrics.csv'; new=not logpath.exists()
    model.train()
    if args.device=='cuda': torch.cuda.reset_peak_memory_stats()
    with logpath.open('a',newline='') as log:
        writer=csv.DictWriter(log,fieldnames=fields)
        if new: writer.writeheader()
        for next_step in range(step+1,args.stop_at+1):
            if args.device=='cuda': torch.cuda.synchronize()
            start=time.perf_counter()
            indices=sampler.draw(args.batch_size)
            x,y,mask=data.training_batch(indices,args.device)
            lr=learning_rate(step)
            for group in optimizer.param_groups: group['lr']=lr
            optimizer.zero_grad(set_to_none=True)
            amp=torch.autocast('cuda',dtype=torch.bfloat16) if args.device=='cuda' else nullcontext()
            with amp:
                logits=model(x,mask)
                loss=F.cross_entropy(logits.reshape(-1,50257),y.reshape(-1),ignore_index=-100)
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            chain=hashlib.sha256(chain+indices.astype('<i8').tobytes()).digest()
            np.add.at(exposures,indices,1)
            increments=dict(examples=len(indices),supervised_tokens=int((y!=-100).sum()),
                            input_tokens=int(mask.sum()),padded_input_tokens=x.numel())
            for key,value in increments.items(): counters[key]+=value
            step=next_step
            if args.device=='cuda': torch.cuda.synchronize()
            record=dict(step=step,learning_rate=lr,loss=float(loss.detach()),**increments,
                **{k+'_seen':v for k,v in counters.items()},sample_chain_sha256=chain.hex(),
                update_seconds=time.perf_counter()-start,
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else 0,
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved() if args.device=='cuda' else 0)
            writer.writerow(record);log.flush()
            if step==1 or step%100==0 or step==args.stop_at: print(json.dumps(record),flush=True)
            if step%100==0: save()
    save()
    return checkpoint


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=TASKS,required=True)
    p.add_argument('--format',dest='fmt',choices=FORMATS,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--init-from',type=Path,default=INIT)
    p.add_argument('--stop-at',type=int,default=5000)
    p.add_argument('--batch-size',type=int,default=48)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true')
    return p


if __name__=='__main__': train(parser().parse_args())
