"""Fixed extraction adaptation trainer with unmerged, resumable checkpoints."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
from torch.nn import functional as F
from bios.dataset import sha256
from bios.loop_model import load_model
from bios.qa_adapter import LoRAExtraction, parameter_counts
from experiments.data import QARecords
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json, reconcile_metrics

SOURCES = ('bios/model.py', 'bios/loop_model.py', 'bios/qa_adapter.py',
           'experiments/data.py', 'experiments/architecture_runtime.py',
           'experiments/architecture_study.py', 'experiments/run_state.py',
           'experiments/qa_adaptation_train.py', 'docs/QA_ADAPTATION_PROTOCOL.md')
INIT = Path('runs/architecture_study_vanilla_4_seed101/bio/checkpoint_step37384.pt')
INIT_HASH = 'd578b4ebfac433e59e39699b3c650ee5be40fb25e21f186439ffd149ffad8076'
TOKENS = Path('data/generated/tokenized_pilot')


def atomic_save(path, value):
    temp = path.with_suffix('.tmp')
    torch.save(value, temp)
    temp.replace(path)


def learning_rate(completed, steps):
    return .00003 + .5 * (.0003 - .00003) * (1 + math.cos(math.pi * completed / steps))


def train(args):
    runtime = configure_runtime()
    torch.set_num_threads(4)
    if args.arm not in ('full', 'lora') or not 0 <= args.stop_at <= args.steps:
        raise ValueError('Invalid arm or stop')
    if min(args.steps, args.batch_size) < 1:
        raise ValueError('Invalid budget')
    if args.device == 'cuda' and not torch.cuda.is_bf16_supported():
        raise ValueError('Protocol requires BF16 training')
    if not args.smoke and (args.init_from != INIT or sha256(args.init_from) != INIT_HASH
            or args.steps != 5000 or args.batch_size != 48 or args.device != 'cuda'
            or args.tokens != TOKENS):
        raise ValueError('Research run differs from fixed protocol')
    files = [args.tokens/'report.json'] + [args.tokens/f'qa_train.{s}.bin' for s in ('tokens','offsets','loss_start')]
    contract = dict(arm=args.arm, steps=args.steps, batch_size=args.batch_size, seed=101,
        architecture='vanilla_4', group='qa_train', phase='qa', runtime=runtime,
        device_type=args.device, torch_version=str(torch.__version__), smoke=args.smoke,
        init_sha256=sha256(args.init_from), data_hashes={p.name:sha256(p) for p in files},
        implementation_sha256={p:sha256(Path(p)) for p in SOURCES},
        optimizer=dict(lr=.0003, min_lr=.00003, warmup=0, weight_decay=.01,
                       betas=[.9,.95], eps=1e-6, clip=1.),
        adapter=dict(qv_rank=8, embedding_rank=32, multiplier=4, gaussian_std=.02) if args.arm=='lora' else None)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output/'checkpoint.pt'
    if not args.resume and any(args.output.iterdir()):
        raise ValueError('Choose fresh output or resume')
    torch.manual_seed(101)
    model, initial = load_model(args.init_from, args.device)
    if initial['phase'] != 'bio' or initial['training_contract']['architecture'] != 'vanilla_4':
        raise ValueError('Expected untouched vanilla_4 BIO initialization')
    if initial['token_report_sha256'] != sha256(args.tokens/'report.json'):
        raise ValueError('Initialization token report differs')
    model = LoRAExtraction(model) if args.arm == 'lora' else model
    model.to(args.device)
    counts = parameter_counts(model)
    d = model.config.d_model
    counts['adapter_matrix_product_flops_per_forward'] = (
        2 * model.config.vocab_size * d * 32 + model.config.n_layers * 2 * 2 * d * d * 8
        if args.arm == 'lora' else 0)
    counts['adapter_flops_note'] = 'Dense delta formation only, two FLOPs per multiply-add; excludes elementwise additions and backward.'
    if not args.smoke and counts['trainable'] != (1628704 if args.arm=='lora' else 7226240):
        raise ValueError('Unexpected trainable count')
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=.0003, betas=(.9,.95), eps=1e-6, weight_decay=.01)
    rng = np.random.default_rng(101)
    step = 0
    sample_hash = bytes(32)
    if args.resume:
        state = torch.load(checkpoint, map_location=args.device, weights_only=False)
        if state['training_contract'] != contract:
            raise ValueError('Resume contract changed')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        step = state['step']; rng.bit_generator.state = state['numpy_rng']
        sample_hash = bytes.fromhex(state['sample_chain_sha256'])
        torch.set_rng_state(state['torch_rng'].cpu())
        if args.device == 'cuda':
            torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
        if step > args.stop_at:
            raise ValueError('Cannot rewind checkpoint')
        reconcile_metrics(args.output, step)
    atomic_json(args.output/'run.json', dict(training_contract=contract, parameter_counts=counts,
                                           model_config=model.config.__dict__))
    def save():
        atomic_save(checkpoint, dict(phase='qa', step=step, model=model.state_dict(),
            model_config=model.config.__dict__, optimizer=optimizer.state_dict(),
            training_contract=contract, token_report_sha256=sha256(args.tokens/'report.json'),
            parameter_counts=counts, numpy_rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if args.device=='cuda' else None,
            sample_chain_sha256=sample_hash.hex(), adapter_config=getattr(model,'adapter_config',None)))
    data = QARecords(args.tokens, 'qa_train')
    model.train()
    logpath = args.output/'metrics.csv'
    header = not logpath.exists()
    with logpath.open('a', newline='') as log:
        writer = csv.DictWriter(log, fieldnames=['step','learning_rate','loss','supervised_tokens','sample_chain_sha256'])
        if header: writer.writeheader()
        for target in range(step+1, args.stop_at+1):
            indices = rng.integers(0, data.count, size=args.batch_size)
            sample_hash = hashlib.sha256(sample_hash + indices.astype('<i8').tobytes()).digest()
            x,y,mask = data.batch(indices, model.config.context_length, model.config.vocab_size-1, args.device)
            lr = learning_rate(step,args.steps)
            for group in optimizer.param_groups: group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            amp = torch.autocast('cuda',dtype=torch.bfloat16) if args.device=='cuda' else nullcontext()
            with amp:
                logits = model(x,key_mask=mask)
                loss = F.cross_entropy(logits.reshape(-1,model.config.vocab_size),y.reshape(-1),ignore_index=-100)
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step();step=target
            record = dict(step=step,learning_rate=lr,loss=float(loss.detach()),
                          supervised_tokens=int((y!=-100).sum()),sample_chain_sha256=sample_hash.hex())
            writer.writerow(record);log.flush()
            if step==1 or step%100==0 or step==args.stop_at: print(json.dumps(record),flush=True)
            if step%500==0: save()
    save()
    return checkpoint


def export(checkpoint, output):
    """Never replace resumable adapter states with evaluation-only merged weights."""
    from bios.loop_model import LoopGPT2RoPE, LoopConfig
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    for name,digest in state['training_contract']['implementation_sha256'].items():
        if sha256(Path(name)) != digest: raise ValueError('Export source mismatch: '+name)
    base = LoopGPT2RoPE(LoopConfig(**state['model_config']))
    model = LoRAExtraction(base) if state['training_contract']['arm']=='lora' else base
    model.load_state_dict(state['model'],strict=True)
    # Match the evaluation device's FP32 matrix-product rounding when merging.
    device = state['training_contract']['device_type']
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA-trained adapter export requires CUDA for verified merge arithmetic')
    model.to(device)
    merged = model.merged() if isinstance(model,LoRAExtraction) else model
    payload = {key:state[key] for key in ('phase','step','model_config','training_contract','token_report_sha256','parameter_counts','adapter_config','sample_chain_sha256')}
    payload.update(model=merged.state_dict(),evaluation_only=True,unmerged_checkpoint_sha256=sha256(checkpoint))
    atomic_save(output,payload)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=('full','lora'),required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--init-from',type=Path,default=INIT)
    p.add_argument('--tokens',type=Path,default=TOKENS)
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--stop-at',type=int,default=5000)
    p.add_argument('--batch-size',type=int,default=48)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--smoke',action='store_true')
    train(p.parse_args())
