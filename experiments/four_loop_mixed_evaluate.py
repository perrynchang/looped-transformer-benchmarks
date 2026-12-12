"""Explicit mixed-pretraining evaluation; EOS is prompt-only and QA stays closed-book."""
import argparse
import json
from pathlib import Path

import torch
from experiments.architecture_runtime import configure_runtime
from tokenizers import Tokenizer

from bios.dataset import read_jsonl, sha256, dump_json
from experiments.four_loop_mixed_model import load_model
from experiments.four_loop_mixed_train import SOURCES, GROUPS
from experiments.fresh_mixed_data import SAMPLER_VERSION
from experiments.diagnose_storage import select_people, make_probes, encode_target, summarize
from experiments.evaluate import verify_file, greedy_generate, token_losses, score_completion, normalize_answer


EVAL_SOURCES = tuple(dict.fromkeys(SOURCES + ('experiments/four_loop_mixed_evaluate.py',
    'experiments/diagnose_storage.py', 'experiments/evaluate.py', 'bios/dataset.py')))


def run(args):
    runtime = configure_runtime()
    if args.output.exists():
        raise ValueError('Choose a fresh evaluation output')
    torch.set_num_threads(4)
    report = json.loads((args.tokens/'report.json').read_text())
    manifest = json.loads((args.tokens/'manifest.json').read_text())
    for name in ('report.json', 'tokenizer.json'):
        verify_file(args.tokens, manifest, name)
    if sha256(args.source/'manifest.json') != report['source_manifests']['bio']:
        raise ValueError('Source lineage mismatch')
    source_manifest = json.loads((args.source/'manifest.json').read_text())
    for name in ('splits.json', 'entities.jsonl', 'biographies.jsonl', 'qa_train.jsonl', 'qa_validation.jsonl'):
        verify_file(args.source, source_manifest, name)
    if args.mode not in ('qa', 'bio') or args.batch_size < 1 or args.people < 2:
        raise ValueError('Invalid mixed evaluation settings')
    if args.mode == 'bio' and args.qa_no_initial_eos:
        raise ValueError('BIO diagnostics always include initial EOS')
    model, state = load_model(args.checkpoint, args.device)
    if state['token_report_sha256'] != sha256(args.tokens/'report.json'):
        raise ValueError('Checkpoint data mismatch')
    contract = state['training_contract']
    if (state['phase'] != 'four_loop_mixed' or contract.get('phase') != 'four_loop_mixed'
            or contract.get('groups') != list(GROUPS)
            or contract.get('objective') != 'all_next_tokens'
            or contract.get('sampler', {}).get('version') != SAMPLER_VERSION):
        raise ValueError('Explicit fresh mixed checkpoint required')
    for name in SOURCES:
        if contract['implementation_sha256'].get(name) != sha256(Path(name)):
            raise ValueError('Mixed checkpoint source changed: ' + name)
    for name, digest in contract['data_hashes'].items():
        if sha256(args.tokens/name) != digest:
            raise ValueError('Mixed checkpoint data changed: ' + name)
    tokenizer = Tokenizer.from_file(str(args.tokens/'tokenizer.json'))
    tokenizer.no_padding(); tokenizer.no_truncation()
    eos = report['eos_id']
    splits = json.loads((args.source/'splits.json').read_text())
    selected = select_people(splits, args.people, 4915)
    if args.mode == 'bio':
        _, probes = make_probes(args.source, tokenizer, selected, 4915)
    else:
        probes = []
        for part in ('train', 'validation'):
            people = set(selected[part] if part == 'train' or args.subset_validation else splits[part])
            for row in read_jsonl(args.source/f'qa_{part}.jsonl'):
                if row['person_id'] in people:
                    prompt, target = encode_target(tokenizer, row['prompt'], row['completion'])
                    probes.append(dict(row, partition=part, condition='qa', prompt_ids=prompt, target_ids=target))
    initial_eos = args.mode == 'bio' or not args.qa_no_initial_eos
    if initial_eos:
        for row in probes:
            row['prompt_ids'] = [eos]+row['prompt_ids']
    args.output.mkdir(parents=True)
    rows = []
    with (args.output/'predictions.jsonl').open('w') as out:
        for start in range(0, len(probes), args.batch_size):
            batch = probes[start:start+args.batch_size]
            prompts = [r['prompt_ids'] for r in batch]
            targets = [r['target_ids']+([eos] if args.mode == 'qa' else []) for r in batch]
            generation = greedy_generate(model, prompts, eos, 32 if args.mode == 'qa' else max(map(len, targets)), args.device)
            losses = token_losses(model, [p+t for p,t in zip(prompts, targets)], eos, args.device)
            for r,p,t,g,loss in zip(batch,prompts,targets,generation,losses):
                text = tokenizer.decode(g['ids'][:-1] if g['finish_reason'] == 'eos' else g['ids'], skip_special_tokens=False)
                correct = (score_completion(text, r['answer'], 'direct', g['finish_reason'])['exact_match']
                           if args.mode == 'qa' else g['ids'][:len(t)] == t)
                row = {k:v for k,v in r.items() if k not in ('prompt_ids','target_ids')}
                if args.mode == 'qa':
                    row.update(first_answer_token_correct=bool(g['ids']) and g['ids'][0]==t[0],
                               exact_without_eos=normalize_answer(text)==normalize_answer(r['answer']))
                row.update(correct=correct, generated_text=text, generated_ids=g['ids'],
                    finish_reason=g['finish_reason'], target_tokens=len(t), target_nll_nats=sum(loss[len(p):]))
                rows.append(row); out.write(json.dumps(row)+'\n')
    dump_json(args.output/'summary.json', dict(runtime=runtime,architecture=state['training_contract']['architecture'],
        model_config=state['model_config'],context_supplied=False,mode=args.mode, initial_eos=bool(initial_eos),
        checkpoint_phase=state['phase'], checkpoint_step=state['step'], checkpoint_sha256=sha256(args.checkpoint),
        training_regime='matched_fresh_record_mixed_bio_qa', primary_qa_prompt=args.mode == 'qa' and initial_eos,
        checkpoint_smoke=contract['smoke'], generation_precision='float32', max_qa_new_tokens=32,
        token_report_sha256=sha256(args.tokens/'report.json'), selected_people=selected,
        full_validation=args.mode == 'qa' and not args.subset_validation,
        test_evaluated=False, batch_size=args.batch_size, predictions_sha256=sha256(args.output/'predictions.jsonl'),
        implementation_sha256={name: sha256(Path(name)) for name in EVAL_SOURCES},
        metric='QA: normalized exact answer and EOS; BIO: gold-length exact value token prefix; initial EOS excluded from targets',
        summary=summarize(rows),
        secondary_qa_metrics=[dict(partition=part,attribute=attribute,count=len(subset),
            first_answer_token_accuracy=sum(r['first_answer_token_correct'] for r in subset)/len(subset),
            exact_without_eos_accuracy=sum(r['exact_without_eos'] for r in subset)/len(subset))
            for part in ('train','validation') for attribute in ('all','birth_date','birth_city','university','major','employer','company_city')
            if args.mode=='qa' and (subset := [r for r in rows if r['partition']==part and (attribute=='all' or r['attribute']==attribute)])]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=('qa','bio'),required=True)
    p.add_argument('--qa-no-initial-eos', action='store_true', help='Secondary prompt sensitivity only')
    p.add_argument('--source',type=Path,default=Path('data/generated/bios_pilot'))
    p.add_argument('--tokens',type=Path,default=Path('data/generated/tokenized_pilot'))
    p.add_argument('--people',type=int,default=256)
    p.add_argument('--subset-validation',action='store_true',help='Smoke checks only; research QA uses all validation people')
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    run(p.parse_args())
