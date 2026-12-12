"""Bounded terminal-learning-rate continuation, frozen before new outcomes."""
import json
from pathlib import Path
from experiments.bio_year_spec import ARCHES,COUNTS,atomic_json,atomic_save,digest,canonical,learning_rate
from experiments.digit_depth_spec import arm_root
from experiments.number_format_data import Corpus as OriginalCorpus, rng, sample, key, render
from experiments.number_format_spec import BATCH,LENGTHS

START=50000
FINAL=200000
STOPS=(50000,75000,100000,150000,200000)
LR=learning_rate(START)
ROOT=Path('runs/arithmetic_duration_20261116')
INPUTS=Path('docs/arithmetic_duration_inputs.json')
FILES=tuple('experiments/arithmetic_duration_'+s+'.py' for s in ('spec','train','evaluate','workflow','audit'))+(
    'tests/test_arithmetic_duration.py','docs/ARITHMETIC_DURATION_PROTOCOL.md',
    'scripts/preflight_bouchet_arithmetic_duration.sbatch','scripts/train_bouchet_arithmetic_duration.sbatch',
    'scripts/control_bouchet_arithmetic_duration.sbatch')


class Corpus(OriginalCorpus):
    def __init__(self):super().__init__('digits')
    def semantic_batch(self,update):
        if type(update) is not int or not 1<=update<=FINAL:
            raise ValueError('Outside fixed continuation budget')
        if update<=START:return super().semantic_batch(update)
        g=rng(10,update);rows=[]
        for i in range(BATCH):
            n=int(g.choice(LENGTHS))
            while True:
                numbers=sample(g,n)
                if key(numbers) not in self.reserved:break
            rows.append(dict(example_id=f'train:{update}:{i}',n=n,numbers=numbers,
                answer=str(sum(numbers)),first_seen_update=update))
        return rows


def fingerprints():
    m=json.loads(INPUTS.read_text());identities=m['source_sha256']
    for p,h in identities.items():
        if digest(p)!=h:raise ValueError('Pinned identity changed: '+p)
    return {**identities,str(INPUTS):digest(INPUTS)}


def parent(arch):
    if arch not in ARCHES:raise ValueError('Unknown architecture')
    return json.loads(INPUTS.read_text())['parents'][arch]


def contract(arch,smoke,runtime):
    return dict(phase='arithmetic_duration',architecture=arch,parameters=COUNTS[arch],
        parent=parent(arch),start_step=START,final_step=FINAL,batch_size=BATCH,microbatch=16,
        learning_rate=LR,optimizer_state_preserved=True,rng_state_preserved=True,
        sampler='same per-update seed, continued to 200000; uniform 2/4/8',
        loss='mean_of_per_example_mean_completion_token_CE',smoke=smoke,runtime=runtime,
        input_manifest_sha256=digest(INPUTS),test_evaluated=False)


def validate_parent(state,arch):
    if arch==ARCHES[0]:
        from experiments.number_format_train import validate_state
        validate_state(state,'digits')
    else:
        from experiments.digit_depth_train import validate_state
        validate_state(state,arch)
    assert state['step']==START and state['contract']['architecture']==arch
    assert state['optimizer']['param_groups'][0]['lr']==LR


def prepare():
    from experiments.arithmetic_diagnose import verify,INPUTS as DIAG_INPUTS
    from experiments.bio_year_data import batch_digest
    from experiments.number_format_data import semantic_digest
    if INPUTS.exists():raise FileExistsError('Continuation already frozen')
    m=verify()
    diagnosis=json.loads(Path('docs/arithmetic_diagnostic_results.json').read_text())
    assert diagnosis['status']=='complete' and diagnosis['input_sha256']==digest(DIAG_INPUTS)
    audit=json.loads(Path('artifacts/arithmetic_diagnostic_download_audit_20261116.json').read_text())
    assert audit['status']=='passed' and audit['predictions_rescored']==13824
    assert audit['results_sha256']==digest('docs/arithmetic_diagnostic_results.json')
    identities=dict(m['source_sha256'])
    for p in (str(DIAG_INPUTS),'docs/arithmetic_diagnostic_results.json',
              'artifacts/arithmetic_diagnostic_download_audit_20261116.json',*FILES):identities[p]=digest(p)
    data=Corpus();samples={}
    for u in (50000,50001,50002,75000,100000,150000,200000):
        raw,rows,recs=data.batch(u)
        samples[str(u)]=dict(tokens=batch_digest(rows,recs),semantic=semantic_digest(raw))
    atomic_json(INPUTS,dict(source_sha256=identities,parents=m['checkpoints'],sample_batches=samples,
        total_updates=FINAL,additional_updates=FINAL-START,additional_examples=(FINAL-START)*BATCH,
        learning_rate=LR,test_evaluated=False))


if __name__=='__main__':prepare()
