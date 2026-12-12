"""Re-run frozen audits while redirecting their sole report writes to a new folder."""
import importlib
import json
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

OUT=Path('artifacts/training_audit_20261104')
ORIGINAL_WRITE=Path.write_text
MODULES=(
    'artifacts.audit_current_data',
    'artifacts.audit_month_retention_research',
    'artifacts.audit_month_architecture_research',
    'artifacts.audit_month_four_loop_research',
    'artifacts.audit_month_comparison_research',
    'artifacts.audit_month_factfirst_research',
    'artifacts.audit_major_classification_research',
    'artifacts.audit_major_comparison_research',
    'artifacts.audit_completion_suite_research',
    'artifacts.audit_month_fact_training_research',
    'artifacts.audit_month_loop_sweep',
    'artifacts.audit_four_pass_loop_sweep',
)

def stable(value):
    if isinstance(value,dict):return {k:stable(v) for k,v in value.items() if k not in ('utc','audited_utc')}
    if isinstance(value,list):return [stable(v) for v in value]
    return value

def main():
    from experiments.inverse_matched_spec import fingerprints
    protected=fingerprints()
    assert len(protected)==545
    ORIGINAL_WRITE(OUT/'protected_before.json',json.dumps(protected,indent=2))
    results=[]
    modules=sys.argv[1:] or MODULES
    result_path=OUT/('audit_retry_results.json' if sys.argv[1:] else 'audit_reruns.json')
    for name in modules:
        started=time.monotonic();emitted=[]
        def redirected(p,text,*args,**kwargs):
            p=Path(p)
            allowed=p.suffix=='.json' and (str(p).startswith('docs/') or str(p)=='artifacts/project_audit_post_adaptation/data.json')
            assert allowed,'Unexpected audit mutation: '+str(p)
            new=OUT/(name.rsplit('.',1)[1]+'__'+p.name)
            parsed=json.loads(text)
            previous=json.loads(p.read_text()) if p.exists() else None
            emitted.append(dict(original=str(p),new=str(new),status=parsed.get('status'),
                predictions=parsed.get('predictions_audited'),updates=parsed.get('updates_audited'),
                identical_scientific_payload=stable(previous)==stable(parsed) if previous is not None else None))
            return ORIGINAL_WRITE(new,text,*args,**kwargs)
        try:
            module=importlib.import_module(name)
            with patch.object(Path,'write_text',redirected):
                module.main()
            item=dict(module=name,status='passed',seconds=time.monotonic()-started,reports=emitted)
        except Exception as exc:
            item=dict(module=name,status='failed',seconds=time.monotonic()-started,
                error=repr(exc),traceback=traceback.format_exc(),reports=emitted)
            print(item['traceback'],flush=True)
        results.append(item)
        ORIGINAL_WRITE(result_path,json.dumps(results,indent=2))
        print('AUDIT_FINISHED',name,item['status'],round(item['seconds'],2),flush=True)
    assert fingerprints()==protected
    ORIGINAL_WRITE(OUT/'protected_after.json',json.dumps(protected,indent=2))
    assert all(r['status']=='passed' for r in results),'One or more audit reruns failed'

if __name__=='__main__':main()
