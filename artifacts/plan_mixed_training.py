"""Exact token budget and historical runtime proxies; no model/data generation."""
import json
from pathlib import Path
from bios.dataset import sha256


def main():
    report=json.loads(Path('data/generated/tokenized_pilot/report.json').read_text())
    historical=json.loads(Path('docs/architecture_study_results.json').read_text())
    steps=37384;microbatch=4;length=512;bio_micro=8;qa_micro=32
    bio_per_update=microbatch*length*bio_micro
    qa_per_update=microbatch*length*qa_micro
    budget=dict(steps=steps,microbatch_sequences=microbatch,sequence_length=length,
        bio_microbatches=bio_micro,qa_microbatches=qa_micro,
        bio_tokens_per_update=bio_per_update,qa_tokens_per_update=qa_per_update,
        total_tokens_per_update=bio_per_update+qa_per_update,
        bio_tokens=steps*bio_per_update,qa_tokens=steps*qa_per_update,
        total_tokens=steps*(bio_per_update+qa_per_update),qa_token_fraction=qa_per_update/(bio_per_update+qa_per_update),
        mean_bio_fact_exposures=steps*bio_per_update/report['groups']['biographies']['tokens']*5,
        qa_corpus_pass_equivalents=steps*qa_per_update/report['groups']['qa_train']['tokens'])
    assert budget['bio_tokens']==612499456 and budget['qa_token_fraction']==.8
    budget['milestones']=[dict(step=s,bio_tokens=s*bio_per_update,qa_tokens=s*qa_per_update,
        total_tokens=s*(bio_per_update+qa_per_update)) for s in (3739,11215,37384)]
    proxies={}
    for arch,run in historical['runs'].items():
        seconds=sum(c['elapsed_seconds'] for c in run['commands'] if c['label'].startswith('bio_to_'))
        proxies[arch]=dict(previous_bio_stage_hours=seconds/3600,
            five_times_previous_training_hours=5*seconds/3600)
    budget['runtime_proxies']=proxies
    budget['one_seed_three_architectures_training_proxy_hours']=sum(v['five_times_previous_training_hours'] for v in proxies.values())
    budget['three_seed_three_architectures_training_proxy_hours']=3*budget['one_seed_three_architectures_training_proxy_hours']
    budget['runtime_note']='Fivefold token-volume extrapolation, not a benchmark or guarantee. Excludes new evaluation overhead, queue waiting and implementation differences. Replaces no GPU preflight.'
    budget['source_sha256']={name:sha256(Path(name)) for name in ('data/generated/tokenized_pilot/report.json','docs/architecture_study_results.json')}
    Path('docs/mixed_training_budget.json').write_text(json.dumps(budget,indent=2)+'\n')
    print(json.dumps(budget,indent=2))


if __name__=='__main__':main()
