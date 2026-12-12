"""Read-only, paired precision and teacher-forcing diagnostic of frozen models."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
import time
import torch
from torch.nn import functional as F
from bios.loop_model import LoopConfig, LoopGPT2RoPE
from experiments.architecture_runtime import configure_runtime
from experiments.digit_depth_spec import ARCHES, arm_root, fingerprints
from experiments.number_format_data import Corpus, render, key
from experiments.number_format_evaluate import score
from experiments.manipulation_pilot_data import collate
from experiments.evaluate import greedy_generate
from experiments.bio_year_spec import atomic_json, digest

INPUTS = Path('docs/arithmetic_diagnostic_inputs.json')
ROOT = Path('runs/arithmetic_diagnostic_20261116')
FILES = ('experiments/arithmetic_diagnose.py', 'tests/test_arithmetic_diagnose.py',
         'scripts/diagnose_bouchet_arithmetic.sbatch')
POSITIONS = ('thousands', 'hundreds', 'tens', 'units', 'eos')


def samples():
    data = Corpus('digits')
    development = [render(r, 'digits') for r in data.development
                   if int(r['example_id'].split(':')[-1]) < 512]
    seen = defaultdict(list)
    for update in range(49900, 50001):
        raw, _, _ = data.batch(update)
        for r in raw:
            if len(seen[r['n']]) < 256:
                seen[r['n']].append(render(r, 'digits'))
        if all(len(seen[n]) == 256 for n in (2, 4, 8)):
            break
    assert all(len(seen[n]) == 256 for n in (2, 4, 8))
    train = [r for n in (2, 4, 8) for r in seen[n]]
    assert not {key(r['numbers']) for r in train} & data.reserved
    return {'development': development, 'seen_training': train}


def prepare():
    if INPUTS.exists():
        raise FileExistsError('Diagnostic already frozen')
    history = fingerprints()
    checkpoints = {}
    for arch in ARCHES:
        root = arm_root(arch)
        c = json.loads((root/'complete.json').read_text())
        checkpoints[arch] = dict(path=str(root/'training/checkpoint_step50000.pt'),
                                 sha256=c['checkpoints']['50000'])
        history[str(root/'complete.json')] = digest(root/'complete.json')
        history[str(root/'eval_step50000/development.jsonl')] = digest(root/'eval_step50000/development.jsonl')
    atomic_json(INPUTS, dict(scope='posthoc diagnostic, not new primary endpoint',
        checkpoints=checkpoints, source_sha256={**history, **{p:digest(p) for p in FILES}},
        samples=samples(), test_evaluated=False))


def verify():
    manifest = json.loads(INPUTS.read_text())
    for p,h in manifest['source_sha256'].items():
        if digest(p) != h:
            raise ValueError('Changed pinned file: '+p)
    assert samples() == manifest['samples']
    return manifest


def precision_context(precision, device):
    if precision not in ('fp32', 'bf16'):
        raise ValueError('Unknown precision')
    return torch.autocast(device, dtype=torch.bfloat16) if precision == 'bf16' else nullcontext()


@torch.inference_mode()
def teacher_forced(model, records, device, precision):
    x,y,mask = collate(records,50256,512,device)
    with precision_context(precision,device):
        logits = model(x,mask)
    # Select completion positions before converting to FP32: all vocab logits,
    # including non-digit alternatives, contribute to CE and argmax.
    values=[]
    for i,(ids,start) in enumerate(records):
        selected=logits[i,start:len(ids)].float()
        target=y[i,start:len(ids)]
        assert len(target)==5
        losses=F.cross_entropy(selected,target,reduction='none')
        assert bool(torch.isfinite(losses).all())
        pred=selected.argmax(-1)
        values.append(dict(target_ids=target.tolist(),predicted_ids=pred.tolist(),
                           nll=losses.tolist(),correct=(pred==target).tolist()))
    return values


def summary(rows):
    groups={}
    for n in (2,4,8):
        selected=[r for r in rows if r['n']==n]
        count=len(selected)
        groups[str(n)]=dict(examples=count,
            free_exact=sum(r['correct'] for r in selected)/count,
            teacher_all_exact=sum(all(r['teacher']['correct']) for r in selected)/count,
            teacher_position_accuracy={p:sum(r['teacher']['correct'][i] for r in selected)/count for i,p in enumerate(POSITIONS)},
            teacher_position_nll={p:sum(r['teacher']['nll'][i] for r in selected)/count for i,p in enumerate(POSITIONS)},
            free_digit_accuracy={p:sum(r['free_digit_correct'][i] for r in selected)/count for i,p in enumerate(POSITIONS[:4])})
    return groups


def run():
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Allocated GPU required')
    runtime=configure_runtime();torch.set_num_threads(4)
    manifest=verify();ROOT.mkdir(parents=True,exist_ok=False)
    data=Corpus('digits');tokenizer=data.tokenizer
    result=dict(status='complete',input_sha256=digest(INPUTS),runtime=runtime,arms={},
                sample_sizes={'development_per_length':512,'seen_training_per_length':256},test_evaluated=False)
    start=time.perf_counter()
    for arch in ARCHES:
        source=manifest['checkpoints'][arch]
        assert digest(source['path'])==source['sha256']
        state=torch.load(source['path'],map_location='cpu',weights_only=False)
        if arch==ARCHES[0]:
            from experiments.number_format_train import validate_state
            validate_state(state,'digits')
        else:
            from experiments.digit_depth_train import validate_state
            validate_state(state,arch)
        assert state['step']==50000
        model=LoopGPT2RoPE(LoopConfig(**state['model_config'])).cuda()
        model.load_state_dict(state['model'],strict=True);model.eval();del state
        old={r['example_id']:r for r in map(json.loads,(arm_root(arch)/'eval_step50000/development.jsonl').read_text().splitlines())}
        branch=ROOT/arch;branch.mkdir();arm={}
        for precision in ('fp32','bf16'):
            arm[precision]={}
            for group,rows in manifest['samples'].items():
                records=data.encode(rows)
                order=sorted(range(len(rows)),key=lambda i:(len(records[i][0]),i))
                output=[]
                for begin in range(0,len(order),16):
                    selected=order[begin:begin+16]
                    batch=[records[i] for i in selected]
                    teacher=teacher_forced(model,batch,'cuda',precision)
                    prompts=[[50256]+ids[:s] for ids,s in batch]
                    with precision_context(precision,'cuda'):
                        generated=greedy_generate(model,prompts,50256,8,'cuda')
                    for i,t,g in zip(selected,teacher,generated):
                        text=tokenizer.decode(g['ids'][:-1] if g['finish_reason']=='eos' else g['ids'],skip_special_tokens=False)
                        digits=''.join(text.split())
                        r=dict(rows[i],teacher=t,generated_ids=g['ids'],generated_text=text,finish_reason=g['finish_reason'])
                        r.update(score(rows[i],text,g['finish_reason']))
                        r['free_digit_correct']=[len(digits)==4 and digits[j]==r['answer'][j] for j in range(4)]
                        if group=='development':
                            r['historical_ids_match']=g['ids']==old[r['example_id']]['generated_ids']
                        output.append(r)
                path=branch/f'{group}_{precision}.jsonl'
                path.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in output))
                arm[precision][group]=dict(summary=summary(output),predictions_sha256=digest(path))
                if group=='development':
                    arm[precision][group]['historical_identical']=sum(r['historical_ids_match'] for r in output)
                    if precision=='fp32':
                        assert all(r['historical_ids_match'] for r in output),'Historical FP32 decoding did not reproduce'
                print(json.dumps(dict(architecture=arch,precision=precision,group=group,result=arm[precision][group])),flush=True)
        arm['checkpoint_sha256']=source['sha256'];result['arms'][arch]=arm
        atomic_json(branch/'summary.json',arm)
        del model;gc.collect();torch.cuda.empty_cache()
        assert digest(source['path'])==source['sha256'],'Source checkpoint changed'
    result['seconds']=time.perf_counter()-start
    atomic_json(ROOT/'results.json',result)
    atomic_json(Path('docs/arithmetic_diagnostic_results.json'),result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('prepare','run'))
    a=p.parse_args();prepare() if a.phase=='prepare' else run()
