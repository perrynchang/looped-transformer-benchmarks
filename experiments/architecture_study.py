"""Fixed matched BIO/QA calibration with locked, identity-checked restart stages."""
import argparse
import csv
import uuid
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import torch
from bios.dataset import sha256
from bios.loop_model import ARCHITECTURES, LoopConfig
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_train import validate_resume
from experiments.diagnose_storage import select_people
from experiments.evaluate import verify_file
from experiments.run_state import prepare_training, evaluation_complete

BIO_STOPS=(3739,11215,37384)
QA_STOPS=(100,300,1000)
TOKENS=Path('data/generated/tokenized_pilot')
SOURCE=Path('data/generated/bios_pilot')
TRAIN_SOURCES=('bios/model.py','bios/loop_model.py','experiments/data.py',
               'experiments/architecture_train.py','experiments/architecture_runtime.py')


def atomic_json(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def ensure_identity(root,identity):
    root.mkdir(parents=True,exist_ok=True)
    path=root/'identity.json'
    if path.exists():
        if json.loads(path.read_text())!=identity:raise ValueError('Study identity changed')
    elif any(root.iterdir()):raise ValueError('Unrelated nonempty study directory')
    else:atomic_json(path,identity)


def reconcile_metrics(directory,step):
    path=directory/'metrics.csv'
    if not path.exists():return
    with path.open() as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
    keep=[r for r in rows if int(r['step'])<=step]
    if len(keep)==len(rows):return
    shutil.copyfile(path,path.with_name('metrics.interrupted-'+uuid.uuid4().hex+'.csv'))
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(keep)
    temp.replace(path)


def milestone(current,history,stop,validate,train):
    """Never substitute later weights for a missing earlier milestone."""
    if history.exists():
        validate(torch.load(history,map_location='cpu',weights_only=False),stop)
        return
    prepare_training(current.parent)
    step=0
    if current.exists():
        state=torch.load(current,map_location='cpu',weights_only=False)
        validate(state,None);step=state['step'];del state
    if step>stop:raise ValueError('Missing historical checkpoint; later weights cannot replace it')
    if step<stop:
        if step:reconcile_metrics(current.parent,step)
        train(step>0)
    validate(torch.load(current,map_location='cpu',weights_only=False),stop)
    temp=history.with_suffix('.tmp');shutil.copyfile(current,temp);temp.replace(history)


def checked_evaluation(path,checkpoint_digest,mode,architecture,selected):
    if not evaluation_complete(path):return False
    s=json.loads((path/'summary.json').read_text())
    expected=dict(checkpoint_sha256=checkpoint_digest,mode=mode,architecture=architecture,
                  selected_people=selected,initial_eos=(mode=='bio'),context_supplied=False,
                  test_evaluated=False,full_validation=(mode=='qa'),batch_size=32)
    if any(s.get(k)!=v for k,v in expected.items()):raise ValueError('Evaluation identity mismatch')
    for name,digest in s['implementation_sha256'].items():
        if sha256(Path(name))!=digest:raise ValueError('Evaluation source changed')
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--architecture',choices=tuple(ARCHITECTURES),required=True)
    args=parser.parse_args();arch=args.architecture
    runtime=configure_runtime()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise SystemExit('Requires a Slurm GPU allocation')
    preflight=json.loads(Path('docs/architecture_preflight_results.json').read_text())
    if preflight['complete']['status']!='passed':raise ValueError('Preflight not passed')
    previous=preflight['identity']
    if previous['torch']!=str(torch.__version__) or previous['gpu']!=torch.cuda.get_device_name() or previous['runtime']!=runtime:
        raise ValueError('Runtime differs from verified preflight')
    for name,digest in previous['sha256'].items():
        if sha256(Path(name))!=digest:raise ValueError('Preflight source/data changed: '+name)
    manifest=json.loads((TOKENS/'manifest.json').read_text())
    token_names=['report.json','tokenizer.json']+[f'{g}.{s}.bin' for g in ('biographies','qa_train') for s in ('tokens','offsets','loss_start')]
    for name in token_names:verify_file(TOKENS,manifest,name)
    source_manifest=json.loads((SOURCE/'manifest.json').read_text())
    source_names=['splits.json','entities.jsonl','biographies.jsonl','qa_train.jsonl','qa_validation.jsonl']
    for name in source_names:verify_file(SOURCE,source_manifest,name)
    report=json.loads((TOKENS/'report.json').read_text())
    if report['groups']['biographies']['tokens']!=3062421 or report['source_manifests']['bio']!=sha256(SOURCE/'manifest.json'):
        raise ValueError('Unexpected data lineage')
    files=list(previous['sha256'])+['experiments/architecture_study.py','scripts/submit_bouchet_architecture_study.sbatch',
        'docs/architecture_preflight_results.json']+[str(TOKENS/n) for n in token_names]+[str(SOURCE/n) for n in source_names]
    identity=dict(architecture=arch,seed=101,bio_stops=BIO_STOPS,qa_stops=QA_STOPS,
        initialization='fresh random BIO; fresh optimizer for QA from this run final BIO',
        runtime=runtime,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
        sha256={name:sha256(Path(name)) for name in sorted(set(files))})
    # JSON-normalize tuples so restart comparison is exact.
    identity=json.loads(json.dumps(identity))
    root=Path('runs')/f'architecture_study_{arch}_seed101'
    root.parent.mkdir(parents=True,exist_ok=True)
    with root.with_suffix('.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Another launcher holds this architecture lock')
        ensure_identity(root,identity)
        with (root/'allocations.jsonl').open('a') as f:
            f.write(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],array_job_id=os.environ.get('SLURM_ARRAY_JOB_ID'),
                task_id=os.environ.get('SLURM_ARRAY_TASK_ID'),gpu=identity['gpu'],torch=identity['torch']))+'\n')
        selected=select_people(json.loads((SOURCE/'splits.json').read_text()),256,4915)
        cfg=json.loads(Path('configs/scaling_plan.json').read_text())['model']
        config=LoopConfig(**{k:v for k,v in cfg.items() if k in LoopConfig.__dataclass_fields__ and k not in ('n_layers','repetitions')},
                          n_layers=ARCHITECTURES[arch][0],repetitions=ARCHITECTURES[arch][1])
        def contract(phase):
            group='biographies' if phase=='bio' else 'qa_train'
            paths=[TOKENS/'report.json']+[TOKENS/f'{group}.{suffix}.bin' for suffix in ('tokens','offsets','loss_start')]
            return dict(phase=phase,steps=37384 if phase=='bio' else 1000,batch_size=4 if phase=='bio' else 64,
                grad_accumulation=8 if phase=='bio' else 1,sequence_length=512,
                learning_rate=0.001 if phase=='bio' else 0.0003,weight_decay=0.02,
                warmup_fraction=0.05,minimum_lr_fraction=0.1,seed=101,architecture=arch,runtime=runtime,
                group=group,data_hashes={p.name:sha256(p) for p in paths},device_type='cuda',
                torch_version=str(torch.__version__),implementation_sha256={p:sha256(Path(p)) for p in TRAIN_SOURCES})
        contracts={p:contract(p) for p in ('bio','qa')}
        def validate(state,phase,step):
            validate_resume(state,config,contracts[phase])
            if state['phase']!=phase or not 0<state['step']<=contracts[phase]['steps']:
                raise ValueError('Checkpoint phase/step mismatch')
            if step is not None and state['step']!=step:raise ValueError('Milestone step mismatch')
            if state['token_report_sha256']!=sha256(TOKENS/'report.json'):raise ValueError('Checkpoint data mismatch')
            if phase=='qa' and str(state['arguments'].get('init_from'))!=str(root/'bio/checkpoint_step37384.pt') and not state['arguments'].get('resume'):
                raise ValueError('QA initialization differs')
        def run(label,module,arguments):
            cmd=[sys.executable,'-m',module]+list(map(str,arguments));start=time.monotonic()
            print('Starting '+label,flush=True)
            with (root/(label+'.log')).open('a') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
            record=dict(label=label,command=cmd,returncode=r.returncode,elapsed_seconds=time.monotonic()-start)
            with (root/'commands.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
            if r.returncode:raise SystemExit(r.returncode)
        hashes_path=root/'checkpoint_hashes.json'
        hashes=json.loads(hashes_path.read_text()) if hashes_path.exists() else {}
        def register(path):
            digest=sha256(path)
            if str(path) in hashes and hashes[str(path)]!=digest:raise ValueError('Archived checkpoint changed')
            hashes[str(path)]=digest;atomic_json(hashes_path,hashes)
            return digest
        def evaluate(label,path,mode):
            digest=register(path);output=root/label
            if not checked_evaluation(output,digest,mode,arch,selected):
                run(label,'experiments.architecture_evaluate',['--checkpoint',path,'--output',output,'--mode',mode,'--device','cuda'])
                if not checked_evaluation(output,digest,mode,arch,selected):raise RuntimeError('Evaluation incomplete')
        def train_to(phase,stop,resume):
            c=contracts[phase]
            argv=['--architecture',arch,'--phase',phase,'--output',root/phase,'--device','cuda',
                  '--steps',c['steps'],'--stop-at',stop,'--batch-size',c['batch_size'],
                  '--grad-accumulation',c['grad_accumulation'],'--sequence-length',512,
                  '--learning-rate',c['learning_rate'],'--weight-decay',0.02,'--warmup-fraction',0.05,
                  '--minimum-lr-fraction',0.1,'--seed',101,'--save-every',500 if phase=='bio' else 100]
            if resume:argv+=['--resume']
            elif phase=='qa':
                init=root/'bio/checkpoint_step37384.pt';register(init)
                validate(torch.load(init,map_location='cpu',weights_only=False),'bio',37384)
                argv+=['--init-from',init]
            run(phase+'_to_'+str(stop),'experiments.architecture_train',argv)
        for stop in BIO_STOPS:
            history=root/'bio'/f'checkpoint_step{stop}.pt'
            milestone(root/'bio/checkpoint.pt',history,stop,lambda s,n:validate(s,'bio',n),lambda resume:train_to('bio',stop,resume))
            evaluate(f'bio_step{stop}',history,'bio')
        evaluate('qa_step0',root/'bio/checkpoint_step37384.pt','qa')
        for stop in QA_STOPS:
            history=root/'qa'/f'checkpoint_step{stop}.pt'
            milestone(root/'qa/checkpoint.pt',history,stop,lambda s,n:validate(s,'qa',n),lambda resume:train_to('qa',stop,resume))
            evaluate(f'qa_step{stop}',history,'qa')
            evaluate(f'bio_after_qa_step{stop}',history,'bio')
        candidates=[]
        for step in (0,)+QA_STOPS:
            s=json.loads((root/f'qa_step{step}/summary.json').read_text())
            row=next(r for r in s['summary'] if r['partition']=='validation' and r['attribute']=='all')
            candidates.append((row['accuracy'],step))
        best=max(candidates,key=lambda x:(x[0],-x[1]))
        atomic_json(root/'complete.json',dict(completed=True,architecture=arch,test_evaluated=False,
            bio_steps=37384,bio_tokens=612499456,qa_steps=1000,selected_qa_step=best[1],selected_qa_accuracy=best[0],
            primary_comparison='fixed final BIO and QA budgets; selected QA secondary',checkpoint_hashes=hashes))


if __name__=='__main__':main()
