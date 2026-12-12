"""Fixed paired constant-rate versus linear-cooldown continuation."""
import json
from pathlib import Path
from experiments.bio_year_spec import ARCHES,COUNTS,atomic_json,atomic_save,digest,canonical
from experiments.arithmetic_duration_spec import Corpus as DurationCorpus
from experiments.number_format_data import rng,sample,key,render
from experiments.number_format_spec import BATCH,LENGTHS

START=200000
FINAL=210000
STOPS=tuple(range(START,FINAL+1,1000))
TAIL=tuple(range(206000,FINAL+1,1000))
SCHEDULES=('constant','cooldown')
PEAK=1e-5
FLOOR=1e-7
ROOT=Path('runs/arithmetic_cooldown_20261117')
INPUTS=Path('docs/arithmetic_cooldown_inputs.json')
FILES=tuple('experiments/arithmetic_cooldown_'+s+'.py' for s in ('spec','train','evaluate','workflow','audit'))+(
    'tests/test_arithmetic_cooldown.py','docs/ARITHMETIC_COOLDOWN_PROTOCOL.md',
    'scripts/preflight_bouchet_arithmetic_cooldown.sbatch','scripts/train_bouchet_arithmetic_cooldown.sbatch',
    'scripts/control_bouchet_arithmetic_cooldown.sbatch')


def learning_rate(step,schedule):
    if type(step) is not int or not START<=step<=FINAL or schedule not in SCHEDULES:
        raise ValueError('Invalid cooldown schedule/update')
    if schedule=='constant' or step<=START+1:return PEAK
    if step==FINAL:return FLOOR
    return PEAK+(FLOOR-PEAK)*(step-START-1)/(FINAL-START-1)


class Corpus(DurationCorpus):
    def semantic_batch(self,update):
        if type(update) is not int or not 1<=update<=FINAL:raise ValueError('Outside fixed cooldown budget')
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
    identities=json.loads(INPUTS.read_text())['source_sha256']
    for p,h in identities.items():
        if digest(p)!=h:raise ValueError('Pinned identity changed: '+p)
    return {**identities,str(INPUTS):digest(INPUTS)}


def parent(arch):
    if arch not in ARCHES:raise ValueError('Unknown architecture')
    return json.loads(INPUTS.read_text())['parents'][arch]


def parent_root(arch):return Path('runs/arithmetic_duration_20261116')/arch


def contract(arch,schedule,smoke,runtime):
    if schedule not in SCHEDULES or type(smoke) is not bool:raise ValueError('Unknown schedule/scope')
    return dict(phase='arithmetic_cooldown',architecture=arch,schedule=schedule,parameters=COUNTS[arch],
        parent=parent(arch),start_step=START,final_step=FINAL,batch_size=BATCH,microbatch=16,
        optimizer_state_preserved=True,rng_state_preserved=True,
        lr=dict(initial=PEAK,final=PEAK if schedule=='constant' else FLOOR,
                first_new_step=START+1,rule='constant' if schedule=='constant' else 'linear inclusive endpoints over 10000 updates'),
        sampler='same per-update seed, continued through210000; uniform2/4/8',
        loss='mean_of_per_example_mean_completion_token_CE',smoke=smoke,runtime=runtime,
        input_manifest_sha256=digest(INPUTS),test_evaluated=False)


def validate_parent(state,arch):
    from experiments.arithmetic_duration_train import validate_state
    validate_state(state,arch)
    assert state['step']==START and state['optimizer']['param_groups'][0]['lr']==PEAK


def prepare():
    from experiments.arithmetic_duration_spec import fingerprints as previous_fingerprints
    from experiments.bio_year_data import batch_digest
    from experiments.number_format_data import semantic_digest
    if INPUTS.exists():raise FileExistsError('Cooldown design already frozen')
    identities=previous_fingerprints()
    previous=json.loads(Path('docs/arithmetic_duration_results.json').read_text())
    assert previous['status']=='completed_and_audited' and previous['source_sha256']==identities
    local=json.loads(Path('artifacts/arithmetic_duration_download_audit_20261117.json').read_text())
    assert local['status']=='passed' and local['all_nine_contrasts_reproduced']
    parents={}
    for arch in ARCHES:
        root=parent_root(arch);done=root/'complete.json';d=json.loads(done.read_text())
        assert d['status']=='complete' and d['step']==START
        p=str(root/f'training/checkpoint_step{START}.pt');h=d['checkpoints'][str(START)]
        assert previous['audited_files'][p]==h
        parents[arch]=dict(path=p,sha256=h);identities[str(done)]=digest(done)
    for p in ('docs/arithmetic_duration_results.json','artifacts/arithmetic_duration_download_audit_20261117.json',*FILES):
        identities[p]=digest(p)
    data=Corpus();samples={}
    for u in (200000,200001,200002,201000,205000,206000,209999,210000):
        raw,rows,recs=data.batch(u)
        samples[str(u)]=dict(tokens=batch_digest(rows,recs),semantic=semantic_digest(raw))
    atomic_json(INPUTS,dict(source_sha256=identities,parents=parents,sample_batches=samples,
        final_step=FINAL,new_updates=FINAL-START,new_examples_per_branch=(FINAL-START)*BATCH,
        schedules=list(SCHEDULES),stability_steps=list(TAIL),test_evaluated=False))


if __name__=='__main__':prepare()
