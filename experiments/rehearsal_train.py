"""QA adaptation with per-update BIO rehearsal and independently normalized losses.

Fork of the established trainer; the original implementation remains unchanged.
"""
import argparse
import csv
import hashlib
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bios.model import GPT2RoPE, ModelConfig, count_parameters
from bios.dataset import sha256
from .data import BioTokenStream, QARecords, random_qa_batch


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('bio', 'qa'), required=True)
    p.add_argument('--tokens', type=Path, default=Path('data/generated/tokenized_pilot'))
    p.add_argument('--group', default='qa_train', help='QA format/split group, for example qa_train or classification_train_direct')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, required=True, help='Total planned optimizer steps; fixes the learning-rate schedule')
    p.add_argument('--stop-at', type=int, help='Stop and checkpoint at this step, then resume toward --steps')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--grad-accumulation', type=int, default=1)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--sequence-length', type=int, default=512)
    p.add_argument('--learning-rate', type=float, default=0.001)
    p.add_argument('--weight-decay', type=float, default=0.02)
    p.add_argument('--warmup-fraction', type=float, default=0.05)
    p.add_argument('--minimum-lr-fraction', type=float, default=0.1)
    p.add_argument('--save-every', type=int, default=1000)
    p.add_argument('--seed', type=int, default=101)
    p.add_argument('--device', default='auto')
    p.add_argument('--config', type=Path, default=Path('configs/scaling_plan.json'))
    p.add_argument('--init-from', type=Path, help='Initialize model weights from a prior phase checkpoint')
    p.add_argument('--resume', action='store_true', help='Resume optimizer, RNG, step, and model from output/checkpoint.pt')
    p.add_argument('--bio-weight', type=float, default=1.0)
    p.add_argument('--bio-batch-size', type=int, default=4)
    p.add_argument('--bio-sequence-length', type=int, default=512)
    p.add_argument('--bio-seed', type=int, default=4921)
    return p.parse_args()


def device_for(value):
    if value != 'auto':
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def validate_resume(state, model_config, contract):
    if state.get('model_config') != model_config.__dict__:
        raise ValueError('Resume model configuration differs from checkpoint')
    old = state.get('training_contract')
    if old is None:
        raise ValueError('Checkpoint lacks a resume contract; use --init-from for a new run')
    changed = [key for key, value in contract.items() if old.get(key) != value]
    if changed:
        raise ValueError('Resume would change training settings/data: ' + ', '.join(changed))


def main():
    args = parse_args()
    if args.phase != 'qa' or args.group != 'qa_train':
        raise SystemExit('Rehearsal is restricted to qa_train adaptation')
    if not math.isfinite(args.bio_weight) or args.bio_weight < 0 or args.bio_batch_size < 1 or args.bio_sequence_length < 2:
        raise SystemExit('Invalid rehearsal settings')
    if min(args.steps, args.batch_size, args.grad_accumulation, args.save_every) < 1 or args.sequence_length < 2:
        raise SystemExit('steps, batch size, and sequence length must be positive')
    if not 0 <= args.warmup_fraction < 1 or not 0 <= args.minimum_lr_fraction <= 1:
        raise SystemExit('Invalid warmup/minimum LR fractions')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise SystemExit('Invalid learning rate or weight decay')
    if args.resume and args.init_from:
        raise SystemExit('Use either --resume or --init-from')
    if args.phase == 'qa' and 'train' not in args.group.split('_'):
        raise SystemExit('QA adaptation requires a training split group')
    if args.phase == 'qa' and not (args.init_from or args.resume):
        raise SystemExit('QA adaptation requires --init-from or --resume')
    if args.stop_at is None:
        args.stop_at = args.steps
    if not 1 <= args.stop_at <= args.steps:
        raise SystemExit('--stop-at must be between 1 and --steps')
    config_json = json.loads(args.config.read_text())
    model_data = config_json['model']
    expected = {'architecture': 'gpt2_style_rope', 'activation': 'gelu_new',
                'normalization': 'pre_layer_norm', 'linear_bias': True,
                'layer_norm_bias': True, 'output_bias': False}
    if any(model_data.get(key) != value for key, value in expected.items()):
        raise SystemExit('Configuration requests an unsupported architecture variant')
    model_config = ModelConfig(vocab_size=model_data['vocab_size'], d_model=model_data['d_model'],
        n_heads=model_data['n_heads'], n_layers=args.layers, mlp_ratio=model_data['mlp_ratio'],
        context_length=model_data['context_length'], rope_theta=model_data['rope_theta'],
        layer_norm_eps=model_data['layer_norm_eps'], tie_word_embeddings=model_data['tie_word_embeddings'],
        dropout=model_data['dropout'])
    if args.bio_sequence_length > model_config.context_length:
        raise SystemExit('BIO rehearsal sequence exceeds context')
    if args.sequence_length > model_config.context_length:
        raise SystemExit(f'sequence length exceeds model context {model_config.context_length}')
    model_config.validate()
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        raise SystemExit('Output directory is not empty; use a new directory or --resume')
    report_path = args.tokens / 'report.json'
    report = json.loads(report_path.read_text())
    if model_config.vocab_size != report['vocab_size']:
        raise SystemExit('Model vocabulary differs from tokenized data')
    group_name = 'biographies' if args.phase == 'bio' else args.group
    data_paths = [report_path] + [args.tokens / f'{group_name}.{suffix}.bin'
        for suffix in ('tokens', 'offsets', 'loss_start')]
    data_paths += [args.tokens / f'biographies.{suffix}.bin' for suffix in ('tokens', 'offsets', 'loss_start')]
    data_hashes = {p.name: sha256(p) for p in data_paths}
    args.output.mkdir(parents=True, exist_ok=True)
    device = device_for(args.device)
    contract = {key: getattr(args, key) for key in ('phase', 'steps', 'batch_size',
        'grad_accumulation', 'sequence_length', 'learning_rate', 'weight_decay',
        'warmup_fraction', 'minimum_lr_fraction', 'seed', 'bio_weight',
        'bio_batch_size', 'bio_sequence_length', 'bio_seed')}
    contract.update(group=group_name, data_hashes=data_hashes, device_type=device.type,
                    torch_version=str(torch.__version__))
    project_root = Path(__file__).resolve().parent.parent
    contract['implementation_sha256'] = {name: sha256(project_root / name)
        for name in ('bios/model.py', 'experiments/data.py', 'experiments/rehearsal_train.py')}
    torch.manual_seed(args.seed)
    np_rng = np.random.default_rng(args.seed)
    bio_rng = np.random.default_rng(args.bio_seed)
    py_rng = random.Random(args.seed)
    model = GPT2RoPE(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay,
                                  betas=(0.9, 0.95))
    step = 0
    checkpoint_path = args.output / 'checkpoint.pt'
    if args.init_from:
        state = torch.load(args.init_from, map_location=device, weights_only=False)
        if state['model_config'] != model_config.__dict__:
            raise SystemExit('Initialization model configuration differs from checkpoint')
        if state.get('token_report_sha256') != sha256(report_path):
            raise SystemExit('Initialization dataset differs')
        if state['training_contract']['implementation_sha256']['bios/model.py'] != sha256(project_root/'bios/model.py'):
            raise SystemExit('Initialization model implementation differs')
        model.load_state_dict(state['model'])
    if args.resume:
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        validate_resume(state, model_config, contract)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        step = state['step']
        np_rng.bit_generator.state = state['numpy_rng']
        bio_rng.bit_generator.state = state['bio_numpy_rng']
        py_rng.setstate(state['python_rng'])
        torch.set_rng_state(state['torch_rng'].cpu())
        if device.type == 'cuda' and state.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
    if args.stop_at <= step:
        raise SystemExit(f'Current step {step} already meets requested stop step {args.stop_at}')
    used_vocab = report['groups']['biographies']['observed_token_ids']
    counts = count_parameters(model_config, used_vocab)
    if counts['total'] != sum(p.numel() for p in model.parameters()):
        raise RuntimeError('Analytical parameter count differs from instantiated model')
    (args.output / 'run.json').write_text(json.dumps({'model': model_config.__dict__,
        'parameter_counts': counts, 'training_contract': contract}, indent=2) + '\n')
    print(json.dumps({'model': model_config.__dict__, 'parameter_counts': counts,
                      'bio_tokens_per_optimizer_step': args.batch_size * args.sequence_length * args.grad_accumulation if args.phase == 'bio' else None,
                      'device': str(device)}), flush=True)
    model.train()
    data = BioTokenStream(args.tokens) if args.phase == 'bio' else QARecords(args.tokens, args.group)
    bio_data = BioTokenStream(args.tokens) if args.bio_weight else None
    log_path = args.output / 'metrics.csv'
    write_header = not log_path.exists() or not args.resume
    with log_path.open('a' if args.resume else 'w', newline='') as log:
        writer = csv.DictWriter(log, fieldnames=['phase', 'step', 'learning_rate', 'loss', 'supervised_tokens', 'qa_loss', 'bio_loss', 'bio_tokens'])
        if write_header:
            writer.writeheader()
        for target_step in range(step + 1, args.stop_at + 1):
            if target_step <= max(1, int(args.steps * args.warmup_fraction)):
                lr_scale = target_step / max(1, int(args.steps * args.warmup_fraction))
            else:
                progress = (target_step - args.steps * args.warmup_fraction) / max(1, args.steps * (1-args.warmup_fraction))
                lr_scale = args.minimum_lr_fraction + (1-args.minimum_lr_fraction) * 0.5 * (1+math.cos(math.pi*min(progress, 1)))
            lr = args.learning_rate * lr_scale
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            use_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
            microbatches = []
            for _microstep in range(args.grad_accumulation):
                if args.phase == 'bio':
                    x, y = data.batch(args.batch_size, args.sequence_length, device, np_rng)
                    labels = y
                    key_mask = None
                else:
                    x, labels, key_mask = random_qa_batch(data, args.batch_size, model_config.context_length,
                                                           model_config.vocab_size-1, device, np_rng)
                microbatches.append((x, labels, key_mask))
            supervised = sum(int((labels != -100).sum().item()) for _, labels, _ in microbatches)
            loss_total = 0.0
            for x, labels, key_mask in microbatches:
                amp_context = torch.autocast(device_type='cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext()
                with amp_context:
                    logits = model(x, key_mask=key_mask)
                    loss_sum = F.cross_entropy(logits.reshape(-1, model_config.vocab_size),
                        labels.reshape(-1), ignore_index=-100, reduction='sum')
                (loss_sum / supervised).backward()
                loss_total += float(loss_sum.detach()) / supervised
            qa_loss = loss_total
            bio_loss = 0.0
            bio_tokens = 0
            if bio_data is not None:
                bx, by = bio_data.batch(args.bio_batch_size, args.bio_sequence_length, device, bio_rng)
                bio_tokens = by.numel()
                amp_context = torch.autocast(device_type='cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext()
                with amp_context:
                    logits = model(bx)
                    mean_bio_loss = F.cross_entropy(logits.reshape(-1, model_config.vocab_size), by.reshape(-1), reduction='mean')
                (args.bio_weight * mean_bio_loss).backward()
                bio_loss = float(mean_bio_loss.detach())
                loss_total += args.bio_weight * bio_loss
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step = target_step
            if step % 10 == 0 or step == 1 or step == args.stop_at:
                record = {'phase': args.phase, 'step': step, 'learning_rate': lr,
                          'loss': loss_total, 'supervised_tokens': supervised,
                          'qa_loss': qa_loss, 'bio_loss': bio_loss, 'bio_tokens': bio_tokens}
                writer.writerow(record); log.flush()
                print(json.dumps({**record, 'grad_norm': float(grad_norm), 'device': str(device)}), flush=True)
            if step % args.save_every == 0 or step == args.stop_at:
                payload = {'phase': args.phase, 'step': step, 'model_config': model_config.__dict__,
                    'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'numpy_rng': np_rng.bit_generator.state, 'bio_numpy_rng': bio_rng.bit_generator.state,
                    'python_rng': py_rng.getstate(),
                    'torch_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
                    'seed': args.seed, 'arguments': vars(args),
                    'training_contract': contract,
                    'token_report_sha256': hashlib.sha256(report_path.read_bytes()).hexdigest(),
                    'parameter_counts': counts}
                temp = checkpoint_path.with_suffix('.tmp')
                torch.save(payload, temp)
                temp.replace(checkpoint_path)


if __name__ == '__main__':
    main()
