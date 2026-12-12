"""Six fixed record formats for the reopened inverse-control calibration."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from experiments.inverse_augmentation_data import rows as original_rows, encoded
from experiments.completion_suite_spec import digest

INPUTS=Path('docs/inverse_retention_inputs.json')
SOURCES=('experiments/inverse_retention_data.py','experiments/inverse_retention_runtime.py',
    'experiments/inverse_retention_study.py','tests/test_inverse_retention.py',
    'docs/INVERSE_RETENTION_PROTOCOL.md',str(INPUTS),'scripts/retain_bouchet_inverse.sbatch')


@lru_cache(maxsize=1)
def rows():
    return [dict(r,record_pool=[r['record']]+r['variants']) for r in original_rows()]


def fingerprints():
    spec=json.loads(INPUTS.read_text());history=spec['historical_sha256']
    assert len(history)==spec['historical_files']
    for p,h in history.items():assert digest(p)==h,'Frozen dependency changed: '+p
    return dict(history,**{p:digest(p) for p in SOURCES})


def select_records(kind,records,indices,exposures):
    if kind!='record':return [records[int(i)] for i in indices],None
    data=rows();seen=exposures.copy();chosen=[];variants=[]
    for i in indices:
        i=int(i);v=int(seen[i]%6);seen[i]+=1
        chosen.append(encoded(data[i]['record_pool'][v]));variants.append(v)
    return chosen,variants


def variant_exposures(exposures):
    e=np.asarray(exposures,dtype=np.int64)
    return e[:,None]//6+(np.arange(6)[None,:]<e[:,None]%6)


def expected_totals(kind,records,exposures):
    if kind=='record':
        counts=variant_exposures(exposures)
        lengths=np.array([[len(v['input_ids'])-1+len(v['target_ids']) for v in r['record_pool']] for r in rows()])
        targets=np.array([[len(v['target_ids']) for v in r['record_pool']] for r in rows()])
        return int((counts*lengths).sum()),int((counts*targets).sum())
    return int(exposures@np.array([len(x) for x,s in records])),int(exposures@np.array([len(x)-s for x,s in records]))
