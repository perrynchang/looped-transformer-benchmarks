"""Full-size CUDA resume/merge verification before the paired research run."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import torch
from bios.loop_model import load_model
from bios.qa_adapter import LoRAExtraction
from experiments.data import QARecords
from experiments.qa_adaptation_train import INIT,TOKENS,export
from experiments.qa_adaptation_study import identity,command
from experiments.architecture_study import atomic_json
from tests.test_qa_adaptation import equal_nested,ATOL,RTOL


def main():
    torch.set_num_threads(4)
    ident=identity()
    root=Path('runs')/('qa_adaptation_preflight_'+os.environ['SLURM_JOB_ID'])
    root.mkdir(exist_ok=False)
    atomic_json(root/'identity.json',ident)
    env=dict(os.environ,QA_TEST_DEVICE='cuda')
    subprocess.run([sys.executable,'-m','unittest','tests.test_qa_adaptation','-v'],env=env,check=True)
    import numpy as np
    zero_base,_=load_model(INIT,'cuda')
    x,_,mask=QARecords(TOKENS,'qa_train').batch(np.arange(16),512,50256,'cuda')
    with torch.no_grad():expected=zero_base(x,mask)
    zero_model=LoRAExtraction(zero_base).to('cuda').eval()
    with torch.no_grad():actual=zero_model(x,mask)
    if not torch.equal(expected,actual):raise ValueError('Full-size zero adapter differs')
    del zero_model,zero_base,expected,actual
    torch.cuda.empty_cache()
    checks={};chains=[]
    for arm in ('full','lora'):
        common=['experiments.qa_adaptation_train','--arm',arm,'--smoke','--steps',12,'--batch-size',48]
        start=time.time()
        command(root,arm+'_continuous',common+['--output',root/(arm+'_continuous'),'--stop-at',12])
        seconds=time.time()-start
        command(root,arm+'_partial',common+['--output',root/(arm+'_resumed'),'--stop-at',6])
        command(root,arm+'_resume',common+['--output',root/(arm+'_resumed'),'--stop-at',12,'--resume'])
        checkpoint=root/(arm+'_resumed')/'checkpoint.pt'
        a=torch.load(root/(arm+'_continuous')/'checkpoint.pt',map_location='cpu',weights_only=False)
        b=torch.load(checkpoint,map_location='cpu',weights_only=False)
        for key in ('model','optimizer','numpy_rng','torch_rng','cuda_rng','sample_chain_sha256'):
            if not equal_nested(a[key],b[key]):raise ValueError('Resume differs: '+arm+':'+key)
        chains.append(b['sample_chain_sha256'])
        base,_=load_model(INIT,'cpu')
        unmerged=LoRAExtraction(base) if arm=='lora' else base
        unmerged.load_state_dict(b['model']);unmerged.to('cuda').eval()
        if arm=='lora':
            initial,_=load_model(INIT,'cpu')
            original=dict(initial.named_parameters())
            for name,value in unmerged.base.named_parameters():
                if not value.requires_grad:
                    source_name=name.replace('.qkv.base.','.qkv.')
                    if not torch.equal(value.cpu(),original[source_name]):raise ValueError('Frozen parameter changed: '+name)
        mergedpath=root/(arm+'_merged.pt');export(checkpoint,mergedpath)
        merged,_=load_model(mergedpath,'cuda')
        import numpy as np
        x,_,mask=QARecords(TOKENS,'qa_train').batch(np.arange(16),512,50256,'cuda')
        with torch.no_grad():
            raw=unmerged(x,mask);actual=merged(x,mask)
        error=float((raw-actual).abs().max())
        print(json.dumps(dict(arm=arm,merge_max_abs_error=error,atol=ATOL,rtol=RTOL)),flush=True)
        if not torch.allclose(raw,actual,atol=ATOL,rtol=RTOL):raise ValueError('Merged logits differ')
        checks[arm]=dict(exact_resume=True,merge_max_abs_error=error,atol=ATOL,rtol=RTOL,
                        continuous_12_steps_seconds=seconds)
        del unmerged,merged,raw,actual,a,b
        torch.cuda.empty_cache()
        for mode in ('qa','bio'):
            command(root,arm+'_'+mode,['experiments.qa_adaptation_evaluate','--checkpoint',mergedpath,
                '--output',root/(arm+'_'+mode),'--mode',mode,'--people',2,'--subset-validation','--batch-size',16])
    if chains[0]!=chains[1]:raise ValueError('Arms sampled different records')
    atomic_json(root/'passed.json',dict(status='passed',identity=ident,checks=checks,
                                      identical_sample_chains=True,test_evaluated=False))
    print('PREFLIGHT PASSED '+str(root/'passed.json'),flush=True)


if __name__=='__main__':main()
