"""Read-only allocated audit of cluster-only states and current loop4 snapshot."""
import gc
import hashlib
import itertools
import json
import os
from pathlib import Path
import tarfile
import time
from unittest.mock import patch
import torch

OUT=Path('artifacts/training_audit_20261104')
WRITE=Path.write_text

def stable(v):
    if isinstance(v,dict):return {k:stable(x) for k,x in v.items() if k not in ('utc','audited_utc')}
    if isinstance(v,list):return [stable(x) for x in v]
    return v

def main():
    assert os.environ.get('SLURM_JOB_ID') and not torch.cuda.is_available()
    torch.set_num_threads(4)
    from experiments.inverse_matched_spec import fingerprints
    protected=fingerprints();assert len(protected)==545
    result=dict(job_id=os.environ['SLURM_JOB_ID'],protected_files=len(protected),test_evaluated=False)
    WRITE(OUT/'cluster_identity.json',json.dumps(result,indent=2))
    import artifacts.audit_completion_suite_research as audit
    def redirected(path,text,*args,**kwargs):
        assert str(path)=='docs/completion_suite_research_audit.json',str(path)
        payload=json.loads(text);previous=json.loads(path.read_text())
        result['completion_scientific_payload_identical']=stable(previous)==stable(payload)
        assert result['completion_scientific_payload_identical']
        result['completion_predictions_rescored']=payload['predictions_audited']
        result['completion_updates_replayed']=payload['updates_audited']
        result['completion_actual_states']=len(payload['branches'])
        return WRITE(OUT/'completion_suite_research_audit.json',text,*args,**kwargs)
    started=time.monotonic()
    with patch.object(Path,'write_text',redirected):audit.main()
    result['completion_seconds']=time.monotonic()-started
    WRITE(OUT/'cluster_progress.json',json.dumps(result,indent=2))
    print('CLUSTER_ACTUAL_STATE_AUDIT_PASSED',flush=True)
    # Fresh single-prompt inference uses a different generation loop from production.
    from artifacts.training_audit_20261104.checkpoint_inference import doc,records,pick,compare
    from bios.loop_model import LoopConfig,LoopGPT2RoPE
    from bios.qa_adapter import LoRAExtraction
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file('data/generated/tokenized_pilot/tokenizer.json');tok.no_padding();tok.no_truncation()
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    fresh=[]
    with tarfile.open('artifacts/completion_suite_research_archive21.tar.gz') as tar:
        snapshot=doc(tar,'artifacts/completion_suite_research_archive21_snapshot.json')
        for b in snapshot['branches']:
            path=Path(f'artifacts/completion_suite_weights/{b["name"]}_step5000.pt')
            state=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
            adapter=LoRAExtraction(LoopGPT2RoPE(LoopConfig(**state['model_config'])))
            adapter.load_state_dict(state['model'],strict=True);model=adapter.merged().eval();del adapter
            prefix=b['root']+'/manipulation_step5000/'
            cap=doc(tar,prefix+'summary.json')['generation_cap']
            cases=compare(model,pick(records(tar,prefix+'predictions.jsonl'),1),cap,tok)
            fresh.append(dict(condition=b['name'],cases=cases))
            assert all(c['equal'] for c in cases),b['name']
            WRITE(OUT/'cluster_fresh_inference.json',json.dumps(fresh,indent=2))
            print('CLUSTER_FRESH_INFERENCE',b['name'],'passed',flush=True)
            del state,model;gc.collect()
    result['fresh_inference_conditions']=len(fresh)
    # Snapshot by hard link: the trainer atomically replaces its own checkpoints.
    source=Path('runs/inverse_matched_v2_loop_6x4_w384_seed101/training')
    snap=OUT/'loop4_snapshot';snap.mkdir(exist_ok=False)
    os.link(source/'checkpoint.pt',snap/'checkpoint.pt')
    state=torch.load(snap/'checkpoint.pt',map_location='cpu',weights_only=False,mmap=True)
    step=int(state['step']);del state
    with (source/'metrics.jsonl').open() as inp,(snap/'metrics.jsonl').open('w') as out:
        count=0
        for line in itertools.islice(inp,step):out.write(line);count+=1
    assert count==step
    from experiments.inverse_repair_audit import inspect_state
    result['loop4_partial_state']=inspect_state(snap/'checkpoint.pt')
    result['loop4_is_final']=step==300000
    result['source_files_unchanged']=fingerprints()==protected
    assert result['source_files_unchanged']
    result['status']='passed'
    WRITE(OUT/'cluster_audit.json',json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
