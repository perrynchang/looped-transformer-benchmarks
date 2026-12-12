"""Fresh CPU greedy inference from actual saved checkpoints; validation data only."""
import gc
import hashlib
import json
from pathlib import Path
import tarfile
import time
import torch
from tokenizers import Tokenizer
from bios.loop_model import LoopConfig,LoopGPT2RoPE
from bios.qa_adapter import LoRAExtraction
from experiments.major_classification_spec import INITIAL

OUT=Path('artifacts/training_audit_20261104')

def doc(tar,name):return json.loads(tar.extractfile(name).read())
def records(tar,name):return [json.loads(s) for s in tar.extractfile(name).read().splitlines()]
def pick(rows,n):
    chosen=[r for r in rows if r.get('partition')=='validation']
    chosen.sort(key=lambda r:hashlib.sha256(('audit-20261104:'+r.get('example_id',r.get('person_id','')+':'+r.get('attribute',''))).encode()).digest())
    assert len(chosen)>=n
    return chosen[:n]

@torch.inference_mode()
def generate_single(model,prompt,cap):
    seq=list(prompt);generated=[]
    for _ in range(cap):
        if len(seq)>=model.config.context_length:return generated,'context_limit'
        nxt=int(model(torch.tensor([seq],dtype=torch.long))[0,-1].argmax())
        generated.append(nxt);seq.append(nxt)
        if nxt==50256:return generated,'eos'
    return generated,'context_limit' if len(seq)>=model.config.context_length else 'token_limit'

def compare(model,chosen,cap,tok):
    found=[]
    for row in chosen:
        # No completion or gold label enters model input.
        prompt=[50256]+tok.encode(row['prompt']).ids
        ids,reason=generate_single(model,prompt,cap)
        same=ids==row['generated_ids'] and reason==row['finish_reason']
        found.append(dict(case=row.get('example_id',row.get('person_id','')+':'+row.get('attribute','')),
            equal=same,expected_ids=row['generated_ids'],actual_ids=ids,
            expected_finish=row['finish_reason'],actual_finish=reason))
    return found

def main():
    torch.set_num_threads(4)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    tok=Tokenizer.from_file('data/generated/tokenized_pilot/tokenizer.json');tok.no_padding();tok.no_truncation()
    results=[];baseline_stream=None
    references=json.loads(Path('docs/completion_suite_inputs.json').read_text())['pretraining_references']
    for arch,reference in references.items():
        started=time.monotonic();path=Path(INITIAL[arch][2]);state=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==INITIAL[arch][1]
        assert state['step']==37384 and not state['training_contract']['smoke']
        assert torch.equal(state['model']['wte.weight'],state['model']['lm_head.weight'])
        steps={int(v['step']) for v in state['optimizer']['state'].values()}
        assert steps=={37384}
        stream={k:state[k] for k in ['sample_chains','tokens_seen','numpy_rngs']}
        if baseline_stream is None:baseline_stream=stream
        else:assert stream==baseline_stream
        model=LoopGPT2RoPE(LoopConfig(**state['model_config'])).eval()
        model.load_state_dict(state['model'],strict=True)
        assert sum(p.numel() for p in model.parameters())==state['parameter_counts']['total']
        assert all(torch.isfinite(p).all() for p in model.parameters())
        with tarfile.open(reference['archive']) as tar:
            chosen=pick(records(tar,reference['root']+'/qa_step37384/predictions.jsonl'),8)
        cases=compare(model,chosen,32,tok)
        results.append(dict(family='pretraining',architecture=arch,checkpoint=str(path),
            optimizer_step=37384,matched_sampling=True,cases=cases,seconds=time.monotonic()-started))
        (OUT/'checkpoint_inference.json').write_text(json.dumps(results,indent=2))
        print('FRESH_INFERENCE',arch,sum(c['equal'] for c in cases),'/',len(cases),flush=True)
        del state,model;gc.collect()
    studies=[('month_retention','archive11'),('month_architecture','archive12'),
             ('month_four_loop','archive16'),('major_classification','archive19'),
             ('major_comparison','archive20'),('completion_suite','archive21')]
    for family,job in studies:
        archive=Path(f'artifacts/{family}_research_{job}.tar.gz')
        assert archive.exists(),archive
        with tarfile.open(archive) as tar:
            snapshot=doc(tar,f'artifacts/{family}_research_{job}_snapshot.json')
            for b in snapshot['branches']:
                if family=='month_retention' and b['name']!='direct_rehearsal':continue
                started=time.monotonic();root=b['root'];path=Path(f'artifacts/{family}_weights/{b["name"]}_step5000.pt')
                state=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
                assert state['step']==5000 and not state['training_contract']['smoke']
                adapted=LoRAExtraction(LoopGPT2RoPE(LoopConfig(**state['model_config'])))
                adapted.load_state_dict(state['model'],strict=True)
                model=adapted.merged().eval();del adapted
                summary=doc(tar,root+'/manipulation_step5000/summary.json')
                chosen=pick(records(tar,root+'/manipulation_step5000/predictions.jsonl'),1)
                cases=compare(model,chosen,summary['generation_cap'],tok)
                results.append(dict(family=family,condition=b['name'],checkpoint=str(path),
                    optimizer_step=5000,cases=cases,seconds=time.monotonic()-started))
                (OUT/'checkpoint_inference.json').write_text(json.dumps(results,indent=2))
                print('FRESH_INFERENCE',family,b['name'],sum(c['equal'] for c in cases),'/',len(cases),flush=True)
                del model,state;gc.collect()
    assert all(c['equal'] for r in results for c in r['cases']),'CPU/GPU prediction mismatch requires investigation'

if __name__=='__main__':main()
