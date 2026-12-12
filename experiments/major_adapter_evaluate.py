"""Question-only task generation, intermediate scoring, and fixed full populations."""
import argparse
from collections import Counter
import json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json
from experiments.evaluate import greedy_generate, token_losses
from experiments.major_classification_data import TaskRecords
from experiments.manipulation_pilot_scoring import metadata
from experiments.major_classification_scoring import score, summarize
from experiments.major_adapter_spec import TASKS, FORMATS, contract, digest, training_sample_ids
from experiments.major_adapter_runtime import SOURCE,TOKENS,fingerprints,load_evaluation


def run(args):
    runtime=configure_runtime();torch.set_num_threads(4)
    if args.output.exists(): raise ValueError('Choose fresh evaluation output')
    if not args.smoke and (args.limit is not None or args.batch_size!=16):
        raise ValueError('Research needs full populations and batch 16')
    if args.batch_size<1 or (args.limit is not None and args.limit<1): raise ValueError('Invalid limit/batch')
    model,state=load_evaluation(args.checkpoint,args.device,args.task,args.fmt,args.smoke,getattr(args,'baseline',False))
    tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
    tokenizer.no_padding();tokenizer.no_truncation()
    people,rules=metadata(SOURCE)
    data={part:TaskRecords(SOURCE,TOKENS,args.task,args.fmt,part) for part in ('train','validation')}
    labels=Counter(r['answer'] for r in data['train'].rows)
    majority=min(labels,key=lambda x:(-labels[x],x))
    train_sample=training_sample_ids(data['train'].example_ids,args.task)
    args.output.mkdir(parents=True)
    scored_by_part={};populations={}
    with (args.output/'predictions.jsonl').open('w') as file:
        for part,d in data.items():
            chosen=set(train_sample) if part=='train' else set(d.example_ids)
            indices=[i for i,x in enumerate(d.example_ids) if x in chosen]
            if args.limit is not None: indices=indices[:args.limit]
            populations[part]=[d.example_ids[i] for i in indices]
            rows=[]
            for start in range(0,len(indices),args.batch_size):
                batch=indices[start:start+args.batch_size]
                prompts=[d.prompt_ids(i) for i in batch]
                generated=greedy_generate(model,prompts,d.eos_id,contract(args.task,args.fmt,True,state['training_contract']['architecture'])['generation']['max_new_tokens'],args.device)
                targets=[d.target_ids(i) for i in batch]
                losses=token_losses(model,[p+t for p,t in zip(prompts,targets)],d.eos_id,args.device)
                for i,p,t,g,loss in zip(batch,prompts,targets,generated,losses):
                    text=tokenizer.decode(g['ids'][:-1] if g['finish_reason']=='eos' else g['ids'],skip_special_tokens=False)
                    r=score(d.rows[i],text,args.fmt,g['finish_reason'],people,rules)
                    r.update(partition=part,person_ids=d.rows[i]['person_ids'],prompt=d.rows[i][args.fmt]['prompt'],
                        answer=d.rows[i]['answer'],generated_ids=g['ids'],generated_text=text,
                        target_tokens=len(t),target_nll_nats=sum(loss[len(p):]),
                        majority_correct=d.rows[i]['answer']==majority)
                    rows.append(r);file.write(json.dumps(r)+'\n')
            scored_by_part[part]=dict(summarize(rows),majority_answer=majority,
                majority_correct=sum(r['majority_correct'] for r in rows),
                majority_accuracy=sum(r['majority_correct'] for r in rows)/len(rows))
    atomic_json(args.output/'summary.json',dict(status='complete',mode='manipulation',task=args.task,format=args.fmt,
        checkpoint_sha256=digest(args.checkpoint),checkpoint_step=state['step'],architecture=state['training_contract']['architecture'],checkpoint_phase=state['phase'],
        checkpoint_smoke=state['training_contract']['smoke'],rehearsal=state['training_contract']['rehearsal'],runtime=runtime,generation_precision='float32',
        initial_eos=True,context_supplied=False,batch_size=args.batch_size,limit=args.limit,
        full_validation=args.limit is None,full_training=args.limit is None,
        baseline_control=getattr(args,'baseline',False),test_evaluated=False,populations=populations,
        generation_cap=contract(args.task,args.fmt,True,state['training_contract']['architecture'])['generation']['max_new_tokens'],
        implementation_sha256=fingerprints(),data_hashes={part:d.hashes for part,d in data.items()},
        predictions_sha256=digest(args.output/'predictions.jsonl'),summary=scored_by_part))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--task',choices=TASKS,required=True);p.add_argument('--format',dest='fmt',choices=FORMATS,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--smoke',action='store_true');p.add_argument('--limit',type=int)
    p.add_argument('--baseline',action='store_true')
    return p


if __name__=='__main__': run(parser().parse_args())
