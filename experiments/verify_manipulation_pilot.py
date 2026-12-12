"""Full train/validation data/scoring audit and a disposable CPU adapter smoke step."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from bios.loop_model import load_model
from bios.qa_adapter import LoRAExtraction, parameter_counts
from experiments.architecture_runtime import configure_runtime
from experiments.manipulation_pilot_data import TaskRecords, EpochSampler
from experiments.manipulation_pilot_scoring import metadata, score, summarize
from experiments.manipulation_pilot_spec import (TASKS, FORMATS, STEPS, BATCH_SIZE,
    INIT_SHA256, contract, digest, source_hashes, training_sample_ids, validate_initial_state)

SOURCE = Path('data/generated/manipulation_pilot')
TOKENS = Path('data/generated/tokenized_pilot')


def main():
    configure_runtime()
    torch.set_num_threads(2)
    old = json.loads(Path('docs/fresh_mixed_results.json').read_text())
    for file, expected in old['identity']['sha256'].items():
        if digest(file) != expected:
            raise ValueError('Historical research identity changed: '+file)
    tokenizer = Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
    tokenizer.no_padding(); tokenizer.no_truncation()
    people, rules = metadata(SOURCE)
    verified, reports, samples = 0, {}, {}
    last_train = None
    for task in TASKS:
        for fmt in FORMATS:
            for partition in ('train','validation'):
                data = TaskRecords(SOURCE,TOKENS,task,fmt,partition)
                target_lengths, input_lengths, prompt_lengths, labels = [], [], [], Counter()
                for i,row in enumerate(data.rows):
                    ids,start = data.record(i)
                    encoded = tokenizer.encode(row[fmt]['prompt']+row[fmt]['completion'],add_special_tokens=False).ids+[data.eos_id]
                    prompt = tokenizer.encode(row[fmt]['prompt'],add_special_tokens=False).ids
                    if ids.tolist()!=encoded or start!=len(prompt) or encoded[:start]!=prompt:
                        raise ValueError('Token/source boundary mismatch: '+row['example_id'])
                    if data.prompt_ids(i)!=[data.eos_id]+prompt or data.target_ids(i)!=encoded[start:]:
                        raise ValueError('Prompt/target separation mismatch')
                    scored = score(row,row[fmt]['completion'],fmt,'eos',people,rules)
                    if not scored['final_correct'] or (fmt=='cot' and not scored['joint_success']):
                        raise ValueError('Gold worked-target scoring failed: '+row['example_id'])
                    cap = contract(task,fmt)['generation']['max_new_tokens']
                    if len(encoded)-start>cap or 1+start+cap>512:
                        raise ValueError('Fixed generation cap/context insufficient')
                    target_lengths.append(len(encoded)-start)
                    input_lengths.append(len(encoded))
                    prompt_lengths.append(1+start)
                    labels[row['answer']] += 1
                    verified += 1
                info=dict(records=data.count, input_tokens_one_pass=sum(input_lengths),
                    supervised_tokens_one_pass=sum(target_lengths), max_input_tokens=max(input_lengths),
                    max_prompt_tokens=max(prompt_lengths), max_target_tokens=max(target_lengths),
                    example_ids_sha256=hashlib.sha256('\n'.join(data.example_ids).encode()).hexdigest(),
                    source_hashes=data.hashes)
                if partition=='train':
                    selected=training_sample_ids(data.example_ids,task)
                    if task in samples and samples[task]!=selected:
                        raise ValueError('Paired evaluation populations differ')
                    samples[task]=selected
                    sampler=EpochSampler(data.count)
                    counts=np.zeros(data.count,dtype=np.int64)
                    chain=bytes(32)
                    realized_targets=realized_inputs=padded_inputs=0
                    lengths=np.array(target_lengths); inputs=np.array(input_lengths)
                    for _ in range(STEPS):
                        indices=sampler.draw(BATCH_SIZE)
                        np.add.at(counts,indices,1)
                        chain=hashlib.sha256(chain+indices.astype('<i8').tobytes()).digest()
                        realized_targets+=int(lengths[indices].sum())
                        realized_inputs+=int(inputs[indices].sum())
                        padded_inputs+=int(inputs[indices].max())*BATCH_SIZE
                    passes=STEPS*BATCH_SIZE//data.count
                    if not np.all(counts==passes) or realized_targets!=sum(target_lengths)*passes:
                        raise ValueError('Exposure/token replay mismatch')
                    info.update(updates=STEPS, examples=STEPS*BATCH_SIZE, exact_passes=passes,
                        supervised_tokens=realized_targets, nonpadding_input_tokens=realized_inputs,
                        padded_input_tokens=padded_inputs, final_sample_chain_sha256=chain.hex(),
                        majority_answer=min(labels,key=lambda a:(-labels[a],a)),
                        training_labels=dict(labels), training_sample=selected)
                    if fmt=='cot':
                        other=reports[f'{task}/direct/train']
                        for key in ('example_ids_sha256','final_sample_chain_sha256','training_sample'):
                            if info[key]!=other[key]: raise ValueError('Formats differ in paired exposure')
                    last_train=data
                reports[f'{task}/{fmt}/{partition}']=info
                print(f'Verified {task}/{fmt}/{partition}: {data.count} records',flush=True)

    # Disposable model copy: verifies actual checkpoint + adapters + new collator.
    checkpoint=Path('artifacts/fresh_mixed_archive04_step37384.pt')
    if digest(checkpoint)!=INIT_SHA256: raise ValueError('Wrong smoke initialization')
    model,state=load_model(checkpoint,'cpu')
    validate_initial_state(state,digest(checkpoint))
    x,y,mask=last_train.training_batch([0,1])
    originals=[(p,p.detach().clone()) for p in model.parameters()]
    with torch.no_grad(): before=model(x,mask)
    torch.manual_seed(101)
    adapted=LoRAExtraction(model)
    counts=parameter_counts(adapted)
    if counts['trainable']!=1628704: raise ValueError('Unexpected adapter count')
    logits=adapted(x,mask)
    if not torch.equal(logits,before): raise ValueError('Zero adapter changes initialization')
    params=[p for p in adapted.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=.0003,betas=(.9,.95),eps=1e-6,weight_decay=.01)
    loss=F.cross_entropy(logits.reshape(-1,50257),y.reshape(-1),ignore_index=-100)
    if not torch.isfinite(loss): raise ValueError('Nonfinite smoke loss')
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    optimizer.step()
    if any(p.requires_grad or not torch.equal(p,saved) for p,saved in originals):
        raise ValueError('Frozen backbone changed')
    if not any(torch.count_nonzero(p.detach()) for name,p in adapted.named_parameters() if name.endswith('.a')):
        raise ValueError('Adapter did not update')
    with torch.no_grad(): after=adapted(x,mask)
    if not torch.isfinite(after).all() or torch.equal(after,before): raise ValueError('Smoke forward did not update finitely')
    if digest(checkpoint)!=INIT_SHA256: raise ValueError('Smoke changed the on-disk source checkpoint')
    result=dict(status='passed', milestone='protocol_data_sampler_scoring_local_verification',
        records_verified=verified, training_records_verified=60000, validation_records_verified=12000,
        test_model_evaluated=False, research_training_started=False, gpu_preflight_run=False,
        historical_research_identities_unchanged=True, implementation_sha256=source_hashes(),
        verification_script_sha256=digest(Path(__file__)), tests_sha256=digest('tests/test_manipulation_pilot.py'),
        branches=reports, checkpoint_sha256=INIT_SHA256,
        disposable_cpu_smoke=dict(optimizer_updates=1, examples=2, task=last_train.task,format=last_train.fmt,
            loss=float(loss.detach()), gradient_norm=float(grad), parameter_counts=counts,
            zero_adapter_logits_exact=True, frozen_base_unchanged=True, source_checkpoint_unchanged=True,
            weights_saved=False, device='cpu', torch_version=str(torch.__version__)),
        remaining=['phase-aware trainer and resume integration','generation/retention evaluator and launcher',
                   'full-size CUDA preflight and measured Slurm sizing','bounded research submission after scope review'])
    Path('docs/manipulation_pilot_verification.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='branches'},indent=2),flush=True)


if __name__=='__main__':
    main()
