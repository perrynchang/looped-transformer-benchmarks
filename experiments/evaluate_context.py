"""Explicit-context QA evaluation and same-checkpoint fact-removal ablation."""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from bios.dataset import read_jsonl, sha256, dump_json
from bios.model import GPT2RoPE, ModelConfig
from experiments.diagnose_storage import select_people, make_probes, encode_target, summarize
from experiments.context_train import context_prompt, provenance
from experiments.evaluate import verify_file, greedy_generate, token_losses, score_completion


def run(args):
    if args.mode != 'qa': raise ValueError('Context control only supports QA')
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
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if state['token_report_sha256'] != sha256(args.tokens/'report.json'):
        raise ValueError('Checkpoint data mismatch')
    model_path = Path('bios/model.py')
    if state['training_contract']['implementation_sha256']['bios/model.py'] != sha256(model_path):
        raise ValueError('Model implementation mismatch')
    if args.mode == 'qa' and state['phase'] == 'qa':
        if bool(state.get('qa_initial_eos', False)) != bool(args.qa_initial_eos):
            raise ValueError('QA evaluation format must match its training format')
    if state.get('qa_initial_eos') and state.get('qa_eos_adapter_sha256') != sha256(Path('experiments/qa_eos_train.py')):
        raise ValueError('Boundary training implementation mismatch')
    if state['phase']=='qa':
        if state.get('context_adapter_sha256')!=sha256(Path('experiments/context_train.py')) or state.get('context_source_sha256')!=provenance():
            raise ValueError('Context checkpoint provenance mismatch')
    entities={r['person_id']:r for r in read_jsonl(args.source/'entities.jsonl')}
    model = GPT2RoPE(ModelConfig(**state['model_config'])).to(args.device)
    model.load_state_dict(state['model']); model.eval()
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
                    if not args.without_context:
                        row=dict(row,prompt=context_prompt(row,entities[row['person_id']]))
                    prompt, target = encode_target(tokenizer, row['prompt'], row['completion'])
                    probes.append(dict(row, partition=part, condition='qa', prompt_ids=prompt, target_ids=target))
    initial_eos = args.mode == 'bio' or args.qa_initial_eos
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
                row.update(correct=correct, generated_text=text, generated_ids=g['ids'],
                    finish_reason=g['finish_reason'], target_tokens=len(t), target_nll_nats=sum(loss[len(p):]))
                rows.append(row); out.write(json.dumps(row)+'\n')
    dump_json(args.output/'summary.json', dict(context_supplied=not args.without_context, mode=args.mode, initial_eos=bool(initial_eos),
        checkpoint_phase=state['phase'], checkpoint_step=state['step'], checkpoint_sha256=sha256(args.checkpoint),
        context_adapter_sha256=state.get('context_adapter_sha256'),
        context_source_sha256=state.get('context_source_sha256'),
        checkpoint_training_initial_eos=bool(state.get('qa_initial_eos',False)),
        qa_eos_adapter_sha256=state.get('qa_eos_adapter_sha256'),
        token_report_sha256=sha256(args.tokens/'report.json'), selected_people=selected,
        full_validation=args.mode == 'qa' and not args.subset_validation,
        test_evaluated=False, batch_size=args.batch_size, predictions_sha256=sha256(args.output/'predictions.jsonl'),
        implementation_sha256={name:sha256(Path(name)) for name in ('bios/model.py',
            'experiments/evaluate_context.py','experiments/context_train.py','experiments/diagnose_storage.py','experiments/evaluate.py')},
        metric='QA: normalized exact answer and EOS; BIO: gold-length exact value token prefix; initial EOS excluded from targets',
        summary=summarize(rows)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--without-context',action='store_true')
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=('qa','bio'),required=True)
    p.add_argument('--qa-initial-eos',action='store_true')
    p.add_argument('--source',type=Path,default=Path('data/generated/bios_pilot'))
    p.add_argument('--tokens',type=Path,default=Path('data/generated/tokenized_pilot'))
    p.add_argument('--people',type=int,default=256)
    p.add_argument('--subset-validation',action='store_true',help='Smoke checks only; research QA uses all validation people')
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    run(p.parse_args())
