"""Read-only GPU audit of completed checkpoints; no optimizer updates or test QA."""
import json,os
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer
from bios.dataset import sha256
from bios.loop_model import load_model
from bios.qa_adapter import LoRAExtraction
from experiments.architecture_runtime import configure_runtime
from experiments.qa_adaptation_train import INIT,INIT_HASH,TOKENS
from experiments.data import QARecords
from experiments.evaluate import greedy_generate
from experiments.diagnose_storage import encode_target


def main():
    runtime=configure_runtime();torch.set_num_threads(4)
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise ValueError('Slurm GPU required')
    output=Path('runs')/('qa_adaptation_checkpoint_audit_'+os.environ['SLURM_JOB_ID'])
    output.mkdir(exist_ok=False)
    result=dict(runtime=runtime,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),arms={},test_evaluated=False)
    assert sha256(INIT)==INIT_HASH
    tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
    for arm in ('full','lora'):
        root=Path(f'runs/qa_adaptation_{arm}_seed101')
        complete=json.loads((root/'complete.json').read_text())
        for name,digest in complete['checkpoint_sha256'].items():assert sha256(Path(name))==digest,name
        checkpoint=root/'training/checkpoint_step5000.pt'
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert state['step']==5000 and state['training_contract']['init_sha256']==INIT_HASH
        for name,digest in state['training_contract']['implementation_sha256'].items():assert sha256(Path(name))==digest,name
        base,initial=load_model(INIT,'cpu')
        originals={n:p.detach().clone() for n,p in base.named_parameters()}
        model=LoRAExtraction(base) if arm=='lora' else base
        model.load_state_dict(state['model']);model.to('cuda').eval()
        if arm=='lora':
            for name,value in model.base.named_parameters():
                if not value.requires_grad:assert torch.equal(value.cpu(),originals[name.replace('.qkv.base.','.qkv.')]),name
            assert sum(p.numel() for p in model.parameters() if p.requires_grad)==1628704
        params=[p for p in model.parameters() if p.requires_grad]
        optimizer=state['optimizer'];assert len(optimizer['param_groups'])==1
        group=optimizer['param_groups'][0]
        assert group['eps']==1e-6 and group['weight_decay']==.01 and tuple(group['betas'])==(.9,.95)
        assert len(group['params'])==len(params)==len(optimizer['state'])
        for pid,param in zip(group['params'],params):
            slot=optimizer['state'][pid]
            assert slot['step'].item()==5000
            assert slot['exp_avg'].shape==slot['exp_avg_sq'].shape==param.shape
            assert torch.isfinite(slot['exp_avg']).all() and torch.isfinite(slot['exp_avg_sq']).all()
            assert torch.isfinite(param).all()
        merged,meta=load_model(root/'eval_step5000.pt','cuda')
        assert meta['unmerged_checkpoint_sha256']==sha256(checkpoint)
        assert merged.wte.weight.data_ptr()==merged.lm_head.weight.data_ptr()
        x,y,mask=QARecords(TOKENS,'qa_train').batch(np.arange(16),512,50256,'cuda')
        with torch.no_grad():raw=model(x,mask);other=merged(x,mask)
        error=float((raw-other).abs().max());assert torch.allclose(raw,other,atol=1e-5,rtol=1e-5)
        checked={}
        for mode in ('qa','bio'):
            rows=[json.loads(l) for l in (root/f'{mode}_step5000/predictions.jsonl').read_text().splitlines()]
            for start in range(0,len(rows),16):
                batch=rows[start:start+16];prompts=[];lengths=[]
                for r in batch:
                    p,t=encode_target(tokenizer,r['prompt'],r['completion'] if mode=='qa' else ' '+r['answer'])
                    prompts.append(([50256] if mode=='bio' else [])+p);lengths.append(len(t))
                generated=greedy_generate(model,prompts,50256,32 if mode=='qa' else max(lengths),'cuda')
                for old,new in zip(batch,generated):
                    assert old['generated_ids']==new['ids'] and old['finish_reason']==new['finish_reason'],(arm,mode,old['person_id'],old['attribute'])
            checked[mode]=len(rows)
            print(arm,mode,len(rows),'unmerged predictions identical',flush=True)
        restored=True
        if arm=='lora':
            # Remove learned deltas: compare original checkpoint logits, without retraining.
            for block in model.base.blocks:
                block.attn.qkv.q.a.data.zero_();block.attn.qkv.v.a.data.zero_()
            model.embedding.a.data.zero_()
            original,_=load_model(INIT,'cuda')
            with torch.no_grad():restored=torch.equal(model(x,mask),original(x,mask))
            assert restored
            del original
        result['arms'][arm]=dict(checkpoint_hashes=complete['checkpoint_sha256'],frozen_base_verified=(arm=='lora'),
            optimizer_step=5000,merge_max_abs_error=error,predictions_reproduced=checked,
            disabled_adapter_restores_base=restored if arm=='lora' else None)
        del model,merged,state,initial,originals,raw,other,base
        torch.cuda.empty_cache()
    result['status']='passed'
    (output/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print('CHECKPOINT AUDIT PASSED '+str(output/'audit.json'),flush=True)


if __name__=='__main__':main()
