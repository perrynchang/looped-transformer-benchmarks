"""Unchanged QA/BIO probes on explicit manipulation evaluation exports."""
import argparse
import json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from bios.dataset import read_jsonl
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json
from experiments.diagnose_storage import select_people,make_probes,encode_target,summarize
from experiments.evaluate import greedy_generate,token_losses,score_completion,normalize_answer,verify_file
from experiments.major_classification_spec import digest,BIO_MANIFEST_SHA256,TOKEN_MANIFEST_SHA256
from experiments.major_classification_runtime import BIO,TOKENS,fingerprints,load_evaluation


def probes(mode,tokenizer,people=256,subset=False):
    if people<2: raise ValueError('At least two people required')
    if digest(BIO/'manifest.json')!=BIO_MANIFEST_SHA256 or digest(TOKENS/'manifest.json')!=TOKEN_MANIFEST_SHA256:
        raise ValueError('Retention data identity changed')
    manifest=json.loads((BIO/'manifest.json').read_text())
    for name in ('splits.json','entities.jsonl','biographies.jsonl','qa_train.jsonl','qa_validation.jsonl'):
        verify_file(BIO,manifest,name)
    splits=json.loads((BIO/'splits.json').read_text());selected=select_people(splits,people,4915)
    if mode=='bio':
        _,rows=make_probes(BIO,tokenizer,selected,4915)
    elif mode=='qa':
        rows=[]
        for part in ('train','validation'):
            wanted=set(selected[part] if part=='train' or subset else splits[part])
            for r in read_jsonl(BIO/f'qa_{part}.jsonl'):
                if r['person_id'] in wanted:
                    p,t=encode_target(tokenizer,r['prompt'],r['completion'])
                    rows.append(dict(r,partition=part,condition='qa',prompt_ids=p,target_ids=t))
    else: raise ValueError('Unknown retention mode')
    for row in rows: row['prompt_ids']=[50256]+row['prompt_ids']
    return selected,rows


def run(args):
    runtime=configure_runtime();torch.set_num_threads(4)
    if args.output.exists(): raise ValueError('Choose fresh evaluation output')
    if not args.smoke and (args.people!=256 or args.subset_validation or args.batch_size!=16):
        raise ValueError('Research retention population/batch changed')
    if args.batch_size<1: raise ValueError('Invalid batch size')
    model,state=load_evaluation(args.checkpoint,args.device,smoke=args.smoke)
    tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
    tokenizer.no_padding();tokenizer.no_truncation()
    selected,examples=probes(args.mode,tokenizer,args.people,args.subset_validation)
    args.output.mkdir(parents=True);rows=[]
    with (args.output/'predictions.jsonl').open('w') as out:
        for start in range(0,len(examples),args.batch_size):
            batch=examples[start:start+args.batch_size];prompts=[r['prompt_ids'] for r in batch]
            targets=[r['target_ids']+([50256] if args.mode=='qa' else []) for r in batch]
            generated=greedy_generate(model,prompts,50256,32 if args.mode=='qa' else max(map(len,targets)),args.device)
            losses=token_losses(model,[p+t for p,t in zip(prompts,targets)],50256,args.device)
            for r,p,t,g,loss in zip(batch,prompts,targets,generated,losses):
                text=tokenizer.decode(g['ids'][:-1] if g['finish_reason']=='eos' else g['ids'],skip_special_tokens=False)
                correct=(score_completion(text,r['answer'],'direct',g['finish_reason'])['exact_match']
                         if args.mode=='qa' else g['ids'][:len(t)]==t)
                row={k:v for k,v in r.items() if k not in ('prompt_ids','target_ids')}
                if args.mode=='qa':
                    row.update(first_answer_token_correct=bool(g['ids']) and g['ids'][0]==t[0],
                               exact_without_eos=normalize_answer(text)==normalize_answer(r['answer']))
                row.update(correct=correct,generated_text=text,generated_ids=g['ids'],finish_reason=g['finish_reason'],
                           target_tokens=len(t),target_nll_nats=sum(loss[len(p):]))
                rows.append(row);out.write(json.dumps(row)+'\n')
    atomic_json(args.output/'summary.json',dict(status='complete',mode=args.mode,checkpoint_sha256=digest(args.checkpoint),
        checkpoint_step=state['step'],architecture=state['training_contract']['architecture'],checkpoint_phase=state['phase'],checkpoint_smoke=state['training_contract']['smoke'],rehearsal=state['training_contract']['rehearsal'],
        task=state['training_contract']['task'],format=state['training_contract']['format'],
        runtime=runtime,generation_precision='float32',initial_eos=True,context_supplied=False,
        batch_size=args.batch_size,selected_people=selected,full_validation=args.mode=='qa' and not args.subset_validation,
        test_evaluated=False,implementation_sha256=fingerprints(),predictions_sha256=digest(args.output/'predictions.jsonl'),
        metric='QA normalized exact answer with EOS; BIO gold-length value prefix, not capacity',summary=summarize(rows)))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=('qa','bio'),required=True);p.add_argument('--people',type=int,default=256)
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--subset-validation',action='store_true');p.add_argument('--smoke',action='store_true')
    return p


if __name__=='__main__': run(parser().parse_args())
