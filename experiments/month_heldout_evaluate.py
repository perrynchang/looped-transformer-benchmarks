"""Read-only evaluation of fixed BIO parity checkpoints; no optimizer exists."""
import gc
import importlib
import json
import os
import socket
from pathlib import Path
import time
import torch
from tokenizers import Tokenizer
from experiments.architecture_runtime import configure_runtime
from experiments.evaluate import greedy_generate,score_completion
from experiments.month_heldout_spec import (ARCHES,COUNTS,PASSES,INPUTS,TOKENS,STAGES,checkpoint,digest,atomic_json,fingerprints)
from experiments.month_heldout_data import load_rows


def load_model(architecture,point,device='cuda'):
    pin=checkpoint(architecture,point);path=Path(pin['path'])
    if digest(path)!=pin['sha256']:raise ValueError('Checkpoint hash changed')
    module='month_retention' if architecture=='vanilla_6_w384' else ('month_four_loop' if architecture=='loop_6x4_w384' else 'month_architecture')
    loader=importlib.import_module('experiments.'+module+'_runtime').load_evaluation
    model,state=loader(path,device,'birth_month_even','direct',False)
    assert state['step']==pin['step'] and state['training_contract']['architecture']==architecture
    assert model.config.n_layers==(12 if architecture=='vanilla_12_w384' else 6)
    assert model.config.repetitions==PASSES[architecture]
    assert sum(p.numel() for p in model.parameters())==COUNTS[architecture]
    assert all(p.dtype==torch.float32 and torch.isfinite(p).all() for p in model.parameters())
    model.eval();model.requires_grad_(False)
    return model,state,pin


def evaluate(architecture,stage,partition,directory):
    if architecture not in ARCHES or stage not in STAGES or partition not in ('validation','test'):raise ValueError('Invalid evaluation')
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise ValueError('Allocated GPU required')
    directory=Path(directory);summary_path=directory/'summary.json'
    if summary_path.exists():
        s=json.loads(summary_path.read_text())
        assert (s['architecture'],s['stage'],s['partition'])==(architecture,stage,partition)
        assert s['status']=='complete' and s['input_sha256']==digest(INPUTS)
        assert s['predictions_sha256']==digest(directory/'predictions.jsonl')
        pin=checkpoint(architecture,'initial' if stage=='qa_initial' else 'final')
        assert s['checkpoint_sha256']==pin['sha256'] and digest(pin['path'])==pin['sha256']
        assert s['source_sha256']==fingerprints()
        return s
    identities=fingerprints();runtime=configure_runtime();torch.set_num_threads(4)
    point='initial' if stage=='qa_initial' else 'final';mode='task' if stage=='task_final' else 'qa'
    cap=8 if mode=='task' else 32
    model,state,pin=load_model(architecture,point)
    rows=load_rows(partition,mode);tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
    tokenizer.no_padding();tokenizer.no_truncation()
    assert all(len(r['prompt_ids'])+cap<=model.config.context_length for r in rows)
    directory.mkdir(parents=True,exist_ok=True)
    # A failed partial generation can only be rerun under the same frozen contract.
    tmp=directory/'predictions.jsonl.partial';torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();begin=time.monotonic();correct=0
    with tmp.open('w') as out:
        for start in range(0,len(rows),16):
            batch=rows[start:start+16]
            # Only question tokens enter generation. Answers are used after decoding.
            generated=greedy_generate(model,[r['prompt_ids'] for r in batch],50256,cap,'cuda')
            assert len(generated)==len(batch),'Incomplete generation batch'
            for r,g in zip(batch,generated):
                text=tokenizer.decode(g['ids'][:-1] if g['finish_reason']=='eos' else g['ids'],skip_special_tokens=False)
                ok=bool(score_completion(text,r['answer'],'direct',g['finish_reason'])['exact_match'])
                row=dict(r,generated_ids=g['ids'],generated_text=text,finish_reason=g['finish_reason'],correct=ok)
                correct+=ok;out.write(json.dumps(row)+'\n')
    torch.cuda.synchronize();seconds=time.monotonic()-begin
    path=directory/'predictions.jsonl'
    if path.exists():assert digest(path)==digest(tmp),'Existing output differs under identical frozen contract'
    tmp.replace(path)
    assert digest(pin['path'])==pin['sha256'] and identities==fingerprints()
    s=dict(status='complete',architecture=architecture,stage=stage,partition=partition,test_evaluated=partition=='test',
        checkpoint_sha256=pin['sha256'],checkpoint_step=state['step'],input_sha256=digest(INPUTS),predictions_sha256=digest(path),
        examples=len(rows),correct=correct,accuracy=correct/len(rows),seconds=seconds,model_config=state['model_config'],
        parameter_count=COUNTS[architecture],batch_size=16,generation_cap=cap,initial_eos=True,
        generation_precision='float32',context_supplied=False,runtime=runtime,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        execution=dict(torch_version=torch.__version__,cuda_version=torch.version.cuda,gpu=torch.cuda.get_device_name(),
            job_id=os.environ['SLURM_JOB_ID'],hostname=socket.gethostname()),
        source_sha256=identities)
    atomic_json(summary_path,s)
    del model,state;gc.collect();torch.cuda.empty_cache()
    print(json.dumps({k:s[k] for k in ('architecture','stage','partition','examples','seconds')}),flush=True)
    return s
