"""Fixed component ablations of the old failed month adapters; no optimization."""
import json
from pathlib import Path
import tarfile
import torch
from tokenizers import Tokenizer
from experiments.architecture_study import atomic_json
from experiments.manipulation_pilot_runtime import adapter_from_state, TOKENS
from experiments.manipulation_pilot_retention import probes
from experiments.manipulation_pilot_spec import digest
from experiments.evaluate import greedy_generate, score_completion


def run(output, device='cuda'):
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    tok=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    selected,all_rows=probes('qa',tok)
    wanted={part:set(ids[:8]) for part,ids in selected.items()}
    rows=[r for r in all_rows if r['person_id'] in wanted[r['partition']]]
    assert len(rows)==96
    summaries=[]
    with (output/'predictions.jsonl').open('w') as out:
        for index,fmt in enumerate(('direct','cot')):
            audit=json.loads(Path(f'docs/manipulation_research_audit_{index}.json').read_text())
            root=f'runs/manipulation_vanilla4_birth_month_even_{fmt}_seed101'
            checkpoint=Path(root+'/training/checkpoint_step5000.pt')
            if not checkpoint.exists(): checkpoint=Path('artifacts/manipulation_research_weights')/checkpoint
            assert digest(checkpoint)==audit['checkpoint_sha256']
            archive=Path(f'artifacts/manipulation_research_archive06_{index}.tar.gz')
            assert digest(archive)==audit['archive_sha256']
            with tarfile.open(archive) as tar:
                initial=[json.loads(line) for line in tar.extractfile(root+'/qa_step0/predictions.jsonl').read().splitlines()]
                final=[json.loads(line) for line in tar.extractfile(root+'/qa_step5000/predictions.jsonl').read().splitlines()]
            key=lambda r:(r['partition'],r['person_id'],r['attribute'])
            initial={key(r):r for r in initial};final={key(r):r for r in final}
            state=torch.load(checkpoint,map_location='cpu',weights_only=False)
            for condition in ('full_adapter','qv_only','embedding_only','adapters_off'):
                model=adapter_from_state(state,device).eval()
                with torch.no_grad():
                    if condition in ('qv_only','adapters_off'):model.embedding.a.zero_()
                    if condition in ('embedding_only','adapters_off'):
                        for block in model.base.blocks:
                            block.attn.qkv.q.a.zero_();block.attn.qkv.v.a.zero_()
                    merged=model.merged()
                scored=[]
                for start in range(0,len(rows),16):
                    batch=rows[start:start+16]
                    generations=greedy_generate(merged,[r['prompt_ids'] for r in batch],50256,32,device)
                    for r,g in zip(batch,generations):
                        text=tok.decode(g['ids'][:-1] if g['finish_reason']=='eos' else g['ids'],skip_special_tokens=False)
                        correct=score_completion(text,r['answer'],'direct',g['finish_reason'])['exact_match']
                        if condition in ('adapters_off','full_adapter'):
                            expected=(initial if condition=='adapters_off' else final)[key(r)]
                            assert g['ids']==expected['generated_ids'] and correct==expected['correct']
                        row=dict(format=fmt,condition=condition,partition=r['partition'],person_id=r['person_id'],
                            attribute=r['attribute'],answer=r['answer'],generated_text=text,generated_ids=g['ids'],
                            finish_reason=g['finish_reason'],correct=correct)
                        scored.append(row);out.write(json.dumps(row)+'\n')
                for part in ('train','validation'):
                    sub=[r for r in scored if r['partition']==part]
                    summaries.append(dict(format=fmt,condition=condition,partition=part,examples=len(sub),
                        correct=sum(r['correct'] for r in sub),accuracy=sum(r['correct'] for r in sub)/len(sub)))
                del model,merged
    result=dict(status='passed',summary=summaries,people_per_partition=8,selection='first eight sorted fixed retention people',
        predictions_sha256=digest(output/'predictions.jsonl'),test_evaluated=False,training_performed=False,
        full_adapter_and_adapters_off_reproduce_saved_predictions=True,
        limitation='Small fixed diagnostic subset of old 7.23M model; does not select the new training intervention.')
    atomic_json(output/'summary.json',result)
    return result
