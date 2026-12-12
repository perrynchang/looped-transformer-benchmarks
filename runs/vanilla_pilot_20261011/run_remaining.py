"""Recorded continuation for this particular pilot; run from project root."""
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import time

ROOT = Path('runs/vanilla_pilot_20261011')
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['VECLIB_MAXIMUM_THREADS'] = '2'

def run(name, args):
    command = ['python3', '-m', *args]
    start = time.monotonic()
    print('START', name, flush=True)
    with (ROOT / (name + '.log')).open('x') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    record = {'name': name, 'command': command, 'elapsed_seconds': time.monotonic()-start,
              'returncode': result.returncode,
              'children_max_rss_bytes_so_far': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}
    with (ROOT/'commands.jsonl').open('a') as f:
        f.write(json.dumps(record)+'\n')
    print(json.dumps(record), flush=True)
    if result.returncode:
        raise SystemExit('Failed: '+name+'; inspect log')

def snapshot(phase, step):
    dest = ROOT/phase/f'checkpoint_step{step}.pt'
    if dest.exists():
        raise SystemExit('Refusing to replace '+str(dest))
    shutil.copy2(ROOT/phase/'checkpoint.pt', dest)
    return str(dest)

def evaluate_bio(checkpoint, step):
    run(f'eval_bio_step{step}', ['experiments.evaluate', '--checkpoint', checkpoint,
        '--source','data/generated/bios_pilot','--group','biographies','--bio-people','validation',
        '--max-examples','256','--batch-size','8','--device','cpu',
        '--output',str(ROOT/f'eval_bio_step{step}')])

snapshot('bio', 300)
evaluate_bio(str(ROOT/'bio/checkpoint_step300.pt'), 300)
for step in (1500,2991):
    run(f'bio_to_{step}', ['experiments.train','--phase','bio','--output',str(ROOT/'bio'),
        '--steps','2991','--stop-at',str(step),'--batch-size','4','--sequence-length','512',
        '--save-every','300','--device','cpu','--resume'])
    evaluate_bio(snapshot('bio', step), step)

for step in (500,1000):
    args = ['experiments.train','--phase','qa','--group','qa_train','--output',str(ROOT/'qa'),
        '--steps','1000','--stop-at',str(step),'--batch-size','32','--save-every','250','--device','cpu']
    args += ['--init-from',str(ROOT/'bio/checkpoint_step2991.pt')] if step == 500 else ['--resume']
    run(f'qa_to_{step}', args)
    checkpoint = snapshot('qa',step)
    run(f'eval_qa_step{step}', ['experiments.evaluate','--checkpoint',checkpoint,
        '--source','data/generated/bios_pilot','--group','qa_validation','--batch-size','16',
        '--max-new-tokens','32','--device','cpu','--output',str(ROOT/f'eval_qa_step{step}')])
print('PILOT COMPLETE',flush=True)
