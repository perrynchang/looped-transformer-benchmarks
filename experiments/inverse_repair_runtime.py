"""One fixed inverse repair: internal adapters, BIO protection and curriculum."""
from pathlib import Path
import gc
import hashlib
import json
import math
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from bios.inverse_adapter import InverseAdapter
from bios.qa_adapter import parameter_counts
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json
from experiments.completion_suite_spec import load_initial, digest
from experiments.completion_suite_runtime import atomic_save
from experiments.completion_suite_retention import probes
from experiments.evaluate import greedy_generate, normalize_answer
from experiments.inverse_calibration_data import tokenizer
from experiments.inverse_confirmation_data import rows
from experiments.inverse_confirmation_runtime import forward_kl
from experiments.inverse_repair_data import streams, fingerprints, select_records, variant_exposures, collate_bio
from experiments.manipulation_pilot_data import EpochSampler, collate
from experiments.month_loop_sweep import tensor_digest

SEEDS = dict(record=4973, qa=4971, rehearsal=4919, bio=4987)
BATCHES = dict(record=32, qa=32, rehearsal=32, bio=8)
STOPS = (0, 100000, 200000, 300000)


def contract(smoke=False, architecture='vanilla_6_w384'):
    assert architecture in ('vanilla_6_w384', 'loop_6x2_w384', 'loop_6x4_w384', 'vanilla_12_w384')
    return dict(phase='inverse_repair', smoke=smoke, architecture=architecture, seed=101,
                steps=256 if smoke else 300000, record_only_steps=6 if smoke else 100000,
                adapter=dict(rank=32, multiplier=4, embedding='frozen_tied',
                             targets=['attn.qkv', 'attn.proj', 'mlp.0', 'mlp.2']),
                batches=BATCHES, sampler_seeds=SEEDS, record_variants=6,
                factual_teacher_kl=dict(coefficient=8., positions='answer_tokens_only', temperature=1.),
                bio_teacher_kl=dict(coefficient=4., positions='all_nonpadding_tokens', temperature=1.),
                loss='sum_active_stream_mean_CE_plus_two_teacher_KLs',
                optimizer=dict(name='AdamW', lr=.0001, lr_min=.00001, betas=[.9, .95],
                               eps=1e-6, weight_decay=.01, clip=1.),
                generation=dict(dtype='float32', batch=16, cap=32, eos=50256),
                final_checkpoint_only=True, test_evaluated=False, implementation_sha256=fingerprints())


def active_streams(step, c):
    assert 1 <= step <= c['steps']
    return [k for k in SEEDS if k != 'qa' or step > c['record_only_steps']]


def lr(step, c):
    return .00001 + .5 * (.0001 - .00001) * (1 + math.cos(math.pi * step / c['steps']))


def train(output, stop, resume=False, smoke=False, architecture='vanilla_6_w384'):
    configure_runtime()
    torch.set_num_threads(4)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    output = Path(output)
    c = contract(smoke, architecture)
    assert 0 <= stop <= c['steps']
    if not resume:
        assert not output.exists() or not any(output.iterdir())
    output.mkdir(parents=True, exist_ok=True)
    pools = streams()
    random.seed(101)
    teacher, old = load_initial(architecture, 'cuda')
    teacher.eval().requires_grad_(False)
    teacher_digest = tensor_digest(teacher)
    del old
    base, old = load_initial(architecture, 'cuda')
    del old
    torch.manual_seed(101)
    model = InverseAdapter(base).cuda()
    counts = parameter_counts(model)
    expected = 2359296 if architecture == 'vanilla_12_w384' else 1179648
    assert counts['trainable'] == expected
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=.0001, betas=(.9, .95), eps=1e-6, weight_decay=.01)
    samplers = {k: EpochSampler(len(v), SEEDS[k]) for k, v in pools.items()}
    exposures = {k: np.zeros(len(v), dtype=np.int64) for k, v in pools.items()}
    counters = {k: dict(examples=0, supervised_tokens=0, input_tokens=0, padded_input_tokens=0) for k in pools}
    chains = {k: bytes(32) for k in pools}
    step = 0
    checkpoint = output / 'checkpoint.pt'
    log = output / 'metrics.jsonl'
    if resume:
        state = torch.load(checkpoint, map_location='cuda', weights_only=False)
        assert state['contract'] == c and state['teacher_tensor_sha256'] == teacher_digest
        step = state['step']
        assert step <= stop
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        for k in pools:
            samplers[k].load_state_dict(state['samplers'][k])
            exposures[k] = state['exposures'][k].cpu().numpy().copy()
        counters = state['counters']
        chains = {k: bytes.fromhex(v) for k, v in state['chains'].items()}
        random.setstate(state['python_rng'])
        torch.set_rng_state(state['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
        del state
        # Atomic checkpoint is authoritative if the old process logged beyond it.
        temp = log.with_suffix('.resume.tmp')
        with log.open() as source, temp.open('w') as dest:
            seen = 0
            for line in source:
                row = json.loads(line)
                if row['step'] <= step:
                    seen += 1
                    assert row['step'] == seen
                    dest.write(line)
            assert seen == step
        temp.replace(log)
    def save():
        atomic_save(checkpoint, dict(phase='inverse_repair', step=step, contract=c,
                    model=model.state_dict(), model_config=model.config.__dict__, parameter_counts=counts,
                    optimizer=optimizer.state_dict(), samplers={k: v.state_dict() for k, v in samplers.items()},
                    exposures={k: torch.from_numpy(v.copy()) for k, v in exposures.items()}, counters=counters,
                    chains={k: v.hex() for k, v in chains.items()},
                    record_variant_exposures=torch.from_numpy(variant_exposures(exposures['record'])),
                    teacher_tensor_sha256=teacher_digest, python_rng=random.getstate(),
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()))
    atomic_json(output / 'identity.json', dict(contract=c, counts=counts, teacher_tensor_sha256=teacher_digest))
    model.train()
    start_step = step
    torch.cuda.synchronize()
    started = time.monotonic()
    with log.open('a') as out:
        for next_step in range(step + 1, stop + 1):
            rate = lr(step, c)
            for group in optimizer.param_groups:
                group['lr'] = rate
            optimizer.zero_grad(set_to_none=True)
            losses, increments, positions = {}, {}, {}
            variants = None
            for kind in active_streams(next_step, c):
                ids = samplers[kind].draw(BATCHES[kind])
                selected, chosen = select_records(kind, pools[kind], ids, exposures[kind])
                if kind == 'record':
                    variants = chosen
                x, y, mask = collate_bio(selected, 'cuda') if kind == 'bio' else collate(selected, 50256, 512, 'cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(x, mask)
                    loss = F.cross_entropy(logits.reshape(-1, 50257), y.reshape(-1), ignore_index=-100)
                losses[kind] = float(loss.detach())
                if kind in ('rehearsal', 'bio'):
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                        teacher_logits = teacher(x, mask)
                    protected = y != -100 if kind == 'rehearsal' else mask
                    kl = forward_kl(logits, teacher_logits, protected)
                    assert torch.isfinite(kl) and float(kl.detach()) >= -1e-6
                    losses[kind + '_kl'] = float(kl.detach())
                    positions[kind] = int(protected.sum())
                    loss = loss + (8. if kind == 'rehearsal' else 4.) * kl
                    del teacher_logits, kl
                assert torch.isfinite(loss)
                loss.backward()
                del loss, logits
                np.add.at(exposures[kind], ids, 1)
                chains[kind] = hashlib.sha256(chains[kind] + ids.astype('<i8').tobytes()).digest()
                inc = dict(examples=len(ids), supervised_tokens=int((y != -100).sum()),
                           input_tokens=int(mask.sum()), padded_input_tokens=x.numel())
                for key, value in inc.items():
                    counters[kind][key] += value
                increments[kind] = inc
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
            optimizer.step()
            step = next_step
            out.write(json.dumps(dict(step=step, learning_rate=rate, losses=losses, grad_norm=grad_norm,
                      increments=increments, record_variants=variants, kl_positions=positions,
                      counters={k: dict(v) for k, v in counters.items()},
                      chains={k: v.hex() for k, v in chains.items()})) + '\n')
            out.flush()
            if step == 1 or step % 1000 == 0:
                print(json.dumps(dict(step=step, losses=losses)), flush=True)
            if step % 1000 == 0:
                save()
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    atomic_json(output / 'timing.json', dict(start_step=start_step, stop=stop,
                updates=stop - start_step, seconds=elapsed,
                seconds_per_update=elapsed / (stop - start_step) if stop > start_step else None))
    assert tensor_digest(teacher) == teacher_digest and all(p.grad is None for p in teacher.parameters())
    save()
    return checkpoint


def evaluate(checkpoint, output):
    output = Path(output)
    assert not output.exists()
    output.mkdir(parents=True)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    c, step = state['contract'], state['step']
    assert c == contract(False, c['architecture']) and state['phase'] == 'inverse_repair'
    base, old = load_initial(c['architecture'], 'cuda')
    del old
    adapter = InverseAdapter(base).cuda().eval()
    adapter.load_state_dict(state['model'], strict=True)
    model = adapter.merged()
    del adapter, base, state
    data = rows()
    probe = [r for r in data if r['partition'] == 'validation' or r['training_probe']]
    primary = data if step == 300000 else probe
    groups = {kind: [dict(person_id=r['person_id'], partition=r['partition'], **r[kind]) for r in primary]
              for kind in ('qa', 'record')}
    groups['augmented_record'] = [dict(person_id=r['person_id'], partition=r['partition'], **v)
                                   for r in probe for v in r['variants']]
    tok = tokenizer()
    _, factual = probes('qa', tok)
    groups['factual_qa'] = [dict(person_id=r['person_id'], partition='validation', attribute=r['attribute'],
                                prompt=r['prompt'], input_ids=r['prompt_ids'], answer=r['answer'])
                           for r in factual if r['partition'] == 'validation']
    summaries = {}
    def stats(g):
        return dict(examples=len(g), correct=sum(r['correct'] for r in g),
                    accuracy=sum(r['correct'] for r in g) / len(g))
    with (output / 'predictions.jsonl').open('w') as out:
        for kind, cases in groups.items():
            scored = []
            for start in range(0, len(cases), 16):
                selected = cases[start:start + 16]
                generated = greedy_generate(model, [r['input_ids'] for r in selected], 50256, 32, 'cuda')
                for source, g in zip(selected, generated):
                    text = tok.decode(g['ids'][:-1] if g['finish_reason'] == 'eos' else g['ids'], skip_special_tokens=False)
                    row = dict(kind=kind, person_id=source['person_id'], partition=source['partition'],
                               prompt=source['prompt'], answer=source['answer'], generated_ids=g['ids'],
                               generated_text=text, finish_reason=g['finish_reason'],
                               correct=g['finish_reason'] == 'eos' and normalize_answer(text) == normalize_answer(source['answer']))
                    if kind == 'factual_qa': row['attribute'] = source['attribute']
                    if kind == 'augmented_record': row['variant'] = source['variant']
                    scored.append(row)
                    out.write(json.dumps(row) + '\n')
            summaries[kind] = stats(scored)
            if kind in ('qa', 'record'):
                for partition in ('train', 'validation'):
                    summaries[kind + '_' + partition] = stats([r for r in scored if r['partition'] == partition])
            if kind == 'augmented_record':
                for variant in range(5):
                    summaries['augmented_variant' + str(variant)] = stats([r for r in scored if r['variant'] == variant])
    result = dict(step=step, summary=summaries, checkpoint_sha256=digest(checkpoint),
                  predictions_sha256=digest(output / 'predictions.jsonl'), test_evaluated=False)
    atomic_json(output / 'summary.json', result)
    print(json.dumps(dict(step=step, summary={k: v for k, v in summaries.items()
          if k in ('qa_train', 'qa_validation', 'record_train', 'record_validation', 'factual_qa')})), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result
