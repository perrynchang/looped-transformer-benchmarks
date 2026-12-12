"""Independent allocated audit of states, streams, predictions and paired effects."""
import argparse
import csv
import datetime
import json
import math
from pathlib import Path
import numpy as np
import torch
from experiments.architecture_study import atomic_json
from experiments.major_adapter_spec import ARCHITECTURES, ROOT, STOPS, INITIAL, digest, initial_path, learning_rate
from experiments.major_adapter_runtime import fingerprints, validate, adapter_from_state, SOURCE, TOKENS
from experiments.major_adapter_analysis import audit_evaluation
from experiments.major_adapter_preflight import frozen_base
from experiments.major_classification_data import TaskRecords
from experiments.month_retention_data import QAReplayRecords
from artifacts.audit_major_classification_research import replay


def paired_difference(values):
    values=np.asarray(values,dtype=float)
    if values.shape!=(1000,) or not np.isfinite(values).all():
        raise ValueError('Expected one paired observation for each validation person')
    rng=np.random.default_rng(5011)
    means=[float(values[rng.integers(0,1000,size=1000)].mean()) for _ in range(2000)]
    return dict(difference=float(values.mean()),interval95=np.quantile(means,[.025,.975]).tolist(),
        people=1000,draws=2000,seed=5011,training_seeds=1)


def predictions(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def qa_metrics(path):
    rows=[r for r in predictions(path) if r['partition']=='validation']
    assert len(rows)==6000
    attrs=sorted({r['attribute'] for r in rows})
    result={a:sum(r['correct'] for r in rows if r['attribute']==a)/1000 for a in attrs}
    return dict(accuracy=sum(r['correct'] for r in rows)/6000,attributes=result)


def run(preflight):
    torch.set_num_threads(4)
    passed=json.loads(Path(preflight).read_text()); assert passed['status']=='passed'
    expected=fingerprints()
    old=json.loads(Path('docs/major_classification_results.json').read_text())
    old_audit=json.loads(Path('docs/major_classification_research_audit.json').read_text())
    arms={};vectors={};ids=None;audited=0
    for arch in ARCHITECTURES:
        root=ROOT/arch;done=json.loads((root/'complete.json').read_text())
        assert done['architecture']==arch and done['steps']==5000 and not done['test_evaluated']
        for p,h in done['checkpoint_sha256'].items(): assert digest(p)==h,p
        assert json.loads((root/'identity.json').read_text())==dict(**passed['identities'][arch],
            task='major_score_mod5',format='direct',rehearsal=True,preflight_sha256=digest(preflight))
        initial=torch.load(initial_path(arch),map_location='cpu',weights_only=False)
        assert digest(initial_path(arch))==INITIAL[arch][1]
        s=torch.load(root/'training/checkpoint_step5000.pt',map_location='cpu',weights_only=False)
        c=validate(s,'major_score_mod5','direct',research=True,architecture=arch)
        assert s['step']==5000 and not s.get('evaluation_only')
        assert s['parameter_counts']==dict(total=32746400,trainable=2800160)
        count=frozen_base(s,initial['model']);del initial
        assert all(torch.isfinite(v).all() for v in s['model'].values())
        model=adapter_from_state(s,'cpu')
        params=[p for p in model.parameters() if p.requires_grad]
        assert sum(p.numel() for p in params)==2800160 and len(params)==50
        opt=s['optimizer'];assert len(opt['param_groups'])==1
        g=opt['param_groups'][0]
        assert len(g['params'])==len(opt['state'])==50
        assert g['betas']==(.9,.95) and g['eps']==1e-6 and g['weight_decay']==.01
        assert abs(g['lr']-learning_rate(4999))<=4*math.ulp(learning_rate(4999))
        for p,k in zip(params,g['params']):
            st=opt['state'][k];assert int(st['step'])==5000
            assert st['exp_avg'].shape==st['exp_avg_sq'].shape==p.shape
            assert torch.isfinite(st['exp_avg']).all() and torch.isfinite(st['exp_avg_sq']).all()
            assert (st['exp_avg_sq']>=0).all()
        del model,params
        with (root/'training/metrics.csv').open() as f: logs=list(csv.DictReader(f))
        assert len(logs)==5000
        for i,row in enumerate(logs):
            assert int(row['step'])==i+1
            assert abs(float(row['learning_rate'])-learning_rate(i))<=4*math.ulp(learning_rate(i))
            assert all(math.isfinite(float(row[k])) and float(row[k])>=0 for k in ('loss','task_loss','qa_loss','update_seconds'))
            assert float(row['loss'])==float(row['task_loss'])+float(row['qa_loss'])
        task=replay(TaskRecords(SOURCE,TOKENS,'major_score_mod5','direct'),4917,logs,s)
        qa=replay(QAReplayRecords(),4919,logs,s,'qa_')
        old_branch=next(b for b in old_audit['branches'] if b['name']==arch+'_direct')
        assert task==old_branch['task_sampling'] and qa==old_branch['qa_sampling']
        assert c['data_hashes']==dict(TaskRecords(SOURCE,TOKENS,'major_score_mod5','direct').hashes,**QAReplayRecords().hashes)
        outcomes={}
        for step in STOPS:
            for mode in (('manipulation','qa','bio') if step in (0,5000) else ('manipulation','qa')):
                out=root/f'{mode}_step{step}';audited+=audit_evaluation(out)
                summary=json.loads((out/'summary.json').read_text())
                assert summary['checkpoint_sha256']==digest(root/f'eval_step{step}.pt')
                assert summary['checkpoint_step']==step and summary['checkpoint_phase']=='major_adapter'
                assert summary['architecture']==arch and not summary['checkpoint_smoke']
                assert summary['implementation_sha256']==expected
                outcomes[f'{mode}_{step}']=summary['summary']
        control=passed['baseline_controls'][arch];out=Path(control['directory'])
        assert digest(out/'summary.json')==control['summary_sha256']
        assert digest(out/'predictions.jsonl')==control['predictions_sha256']
        audited+=audit_evaluation(out)
        baseline_summary=json.loads((out/'summary.json').read_text())['summary']
        narrow=old['arms'][arch+'_direct']
        assert baseline_summary['validation']==narrow['task_final']
        for label,path in [('narrow',out/'predictions.jsonl'),('broad',root/'manipulation_step5000/predictions.jsonl')]:
            rows=sorted((r for r in predictions(path) if r['partition']=='validation'),key=lambda r:r['person_ids'][0])
            people=[r['person_ids'][0] for r in rows]
            assert len(set(people))==1000
            if ids is None: ids=people
            assert ids==people
            vectors[arch+'_'+label]=np.array([r['final_correct'] for r in rows],dtype=int)
        before=qa_metrics(root/'qa_step0/predictions.jsonl')
        after=qa_metrics(root/'qa_step5000/predictions.jsonl')
        assert before['accuracy']==narrow['qa_initial']['accuracy']
        change=after['accuracy']-before['accuracy']
        major_change=after['attributes']['major']-before['attributes']['major']
        final=outcomes['manipulation_5000']
        arms[arch]=dict(status='audited',narrow_final=baseline_summary,broad_final=final,
            initial_qa=before,final_qa=after,qa_change=change,major_qa_change=major_change,
            qa_retention_pass=change>=-.05-1e-12,major_retention_pass=major_change>=-.05-1e-12,
            training_fit_pass=final['train']['final_accuracy']>=.99,
            narrow_qa_initial=narrow['qa_initial'],narrow_qa_final=narrow['qa_final'],
            narrow_retention_pass=narrow['retention_flag'],task_sampling=task,qa_sampling=qa,
            frozen_tensors=count,checkpoint_sha256=digest(root/'training/checkpoint_step5000.pt'),
            optimizer_seconds=sum(float(r['update_seconds']) for r in logs),outcomes=outcomes)
        del s
    v,l=ARCHITECTURES
    contrasts={a+'_broad_minus_narrow':paired_difference(vectors[a+'_broad']-vectors[a+'_narrow']) for a in ARCHITECTURES}
    contrasts['broad_loop_minus_vanilla']=paired_difference(vectors[l+'_broad']-vectors[v+'_broad'])
    contrasts['narrow_loop_minus_vanilla']=paired_difference(vectors[l+'_narrow']-vectors[v+'_narrow'])
    contrasts['change_in_loop_advantage']=paired_difference(vectors[l+'_broad']-vectors[v+'_broad']-vectors[l+'_narrow']+vectors[v+'_narrow'])
    return dict(status='completed_and_audited',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        arms=arms,contrasts=contrasts,predictions_audited=audited,updates_audited=10000,
        primary_step=5000,source_sha256=expected,preflight_sha256=digest(preflight),
        test_evaluated=False,new_training_runs=2,baseline_training_reused=True,
        limitations=['One seed and fixed major-score table; development validation only.',
            'Placement and rank change together. Embedding initializer distribution is unchanged, individual draws differ.',
            'Equal data/tokens/updates, unequal compute; no causal isolation of retrieval versus manipulation.',
            'Report retention failures and all endpoints; no automatic rescue or extension.'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--preflight',type=Path,required=True);args=p.parse_args()
    out=Path('docs/major_adapter_results.json')
    try: result=run(args.preflight)
    except Exception as e:
        atomic_json(Path('docs/major_adapter_audit_failure.json'),dict(status='failed',error=repr(e)))
        raise
    atomic_json(out,result);print(json.dumps(dict(status=result['status'],contrasts=result['contrasts']),indent=2))


if __name__=='__main__':main()
