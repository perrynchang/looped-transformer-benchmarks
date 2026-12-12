"""Recompute final-answer matches without importing any production scorer."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
from tokenizers import Tokenizer

OUT=Path('artifacts/training_audit_20261104')
def normalize(s):return re.sub(r'\.\s*$','',s.strip()).rstrip().casefold()

def main():
    tok=Tokenizer.from_file('data/generated/tokenized_pilot/tokenizer.json');tok.no_padding();tok.no_truncation()
    archives=[Path(f'artifacts/{family}_research_{job}.tar.gz') for family,job in (
        ('month_retention','archive11'),('month_architecture','archive12'),('month_four_loop','archive16'),
        ('month_comparison','archive17'),('month_factfirst','archive18'),
        ('major_classification','archive19'),('major_comparison','archive20'),('completion_suite','archive21'))]
    archives.append(OUT/'new_inverse_outputs.tar.gz')
    new_only='--new-inverse-only' in sys.argv
    if new_only:archives=archives[-1:]
    output=OUT/('independent_new_inverse_rescore.json' if new_only else 'independent_rescore.json')
    report=[];total=0
    people={r['person_id']:r for r in map(json.loads,Path('data/generated/bios_pilot/entities.jsonl').read_text().splitlines())}
    for archive in archives:
        counts=defaultdict(Counter);disagreements=[];n=0
        inverse='new_inverse' in archive.name
        checksums={}
        if inverse:
            for p in OUT.glob('inverse_matched*_audit.json'):
                d=json.loads(p.read_text());checksums.update(d['artifact_sha256'])
                assert d['status']=='passed' and d['actual_state_audit']['status']=='passed'
                assert d['actual_preflight_exact_resume'] and d['source_files_verified']==518
                assert len(d['execution_sha256'])==545
        with tarfile.open(archive) as tar:
            for m in tar:
                if not m.isfile() or not m.name.endswith('/predictions.jsonl'):continue
                if '/bio_step' in m.name:continue
                payload=tar.extractfile(m).read()
                if inverse:assert hashlib.sha256(payload).hexdigest()==checksums[m.name]
                for line in payload.splitlines():
                    r=json.loads(line);n+=1
                    ids=r['generated_ids'];end=r['finish_reason']=='eos'
                    assert ids and all(type(i) is int and 0<=i<=50256 for i in ids)
                    assert (ids[-1]==50256)==end and 50256 not in ids[:-1]
                    text=tok.decode(ids[:-1] if end else ids,skip_special_tokens=False)
                    assert text==r['generated_text']
                    fmt=r.get('format','direct')
                    if 'final_correct' in r and fmt in ('cot','fact_first'):
                        matches=list(re.finditer(r'(?im)^\s*Answer:\s*([^\r\n]+?)\s*$',text))
                        answer=matches[0][1] if len(matches)==1 and not text[matches[0].end():].strip() else ''
                    else:answer=text
                    correct=end and normalize(answer)==normalize(r['answer'])
                    recorded=r.get('final_correct',r.get('correct'))
                    assert isinstance(recorded,bool),m.name
                    if recorded!=correct:
                        disagreements.append(dict(member=m.name,case=r.get('example_id',r.get('qa_id')),
                            expected=recorded,computed=correct,text=text,answer=r['answer'],format=fmt))
                    if inverse:
                        p=people[r['person_id']]
                        gold=p[r['attribute']] if r['kind']=='factual_qa' else p['full_name']
                        assert r['answer']==gold
                        if r['kind']!='factual_qa':
                            assert p['full_name'] not in r['prompt'],'Name leaked into inverse prefix'
                            assert all(p[k] in r['prompt'] for k in ('birth_date','birth_city','university','major','employer'))
                    key=(m.name,r['partition'])
                    counts[key].update(examples=1,correct=int(correct),recorded_correct=int(recorded),eos=int(end))
        total+=n
        report.append(dict(archive=str(archive),responses=n,disagreements=disagreements,
            groups=[dict(member=k[0],partition=k[1],**v) for k,v in counts.items()]))
        output.write_text(json.dumps(dict(responses=total,archives=report),indent=2))
        print('INDEPENDENT_RESCORE',archive.name,n,'disagreements',len(disagreements),flush=True)
    mismatches=[r for a in report for r in a['disagreements']]
    print('TOTAL',total,'DISAGREEMENTS',len(mismatches),flush=True)
    assert not mismatches,'Independent final-answer scorer disagrees with recorded metrics'

if __name__=='__main__':main()
