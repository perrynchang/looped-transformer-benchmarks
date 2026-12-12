"""Replay the shared pretraining sample stream once and verify all five runs."""
from concurrent.futures import ProcessPoolExecutor
import csv
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile
import numpy as np
import torch
from artifacts.replay_fresh_sampling import replay_source,verify_oracle
from experiments.major_classification_spec import INITIAL

OUT=Path('artifacts/training_audit_20261104')

def main():
    torch.set_num_threads(2);verify_oracle()
    references=json.loads(Path('docs/completion_suite_inputs.json').read_text())['pretraining_references']
    studies=[dict(name=arch,checkpoint=INITIAL[arch][2],**r) for arch,r in references.items()]
    studies.append(dict(name='corrected_7M',checkpoint='artifacts/fresh_mixed_archive04_step37384.pt',
        archive='artifacts/fresh_mixed_training_archive04.tar.gz',root='runs/fresh_mixed_bio_qa_vanilla_4_seed101'))
    result=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures={g:pool.submit(replay_source,g) for g in ('biographies','qa_train')}
        replay={g:f.result() for g,f in futures.items()}
    for s in studies:
        path=Path(s['archive']);digest=hashlib.sha256(path.read_bytes()).hexdigest()
        expected=s.get('archive_sha256') or Path(str(path)+'.sha256').read_text().split()[0]
        assert digest==expected
        with tarfile.open(path) as tar:
            root=s['root']+'/'
            complete=json.loads(tar.extractfile(root+'complete.json').read())
            metadata=json.loads(tar.extractfile(root+'training/run.json').read())
            log=list(csv.DictReader(io.StringIO(tar.extractfile(root+'training/metrics.csv').read().decode())))
        assert complete['steps']==37384 and not complete['test_evaluated']
        assert len(log)==37384
        state=torch.load(s['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
        ckhash=hashlib.sha256(Path(s['checkpoint']).read_bytes()).hexdigest()
        assert ckhash==complete['checkpoint_sha256'][root+'training/checkpoint_step37384.pt']
        c=state['training_contract']
        assert c==metadata['training_contract'] and state['step']==37384 and not c['smoke']
        assert c['groups']==['biographies','qa_train'] and c['objective']=='all_next_tokens'
        assert c['source_order']==['biographies','qa_train','qa_train','qa_train','qa_train']*8
        assert c['steps']==37384 and c['batch_size']==4 and c['sequence_length']==512
        assert all(int(v['step'])==37384 for v in state['optimizer']['state'].values())
        assert all(torch.isfinite(v).all() for v in state['model'].values())
        for i,row in enumerate(log,1):
            assert int(row['step'])==i
            rate=.001*i/1000 if i<=1000 else .0001+.00045*(1+math.cos(math.pi*(i-1000)/36384))
            assert math.isclose(float(row['learning_rate']),rate,rel_tol=1e-13)
            assert int(row['bio_tokens'])==16384 and int(row['qa_tokens'])==65536
            assert int(row['bio_tokens_seen'])==i*16384 and int(row['qa_tokens_seen'])==i*65536
            assert all(math.isfinite(float(row[k])) and float(row[k])>=0 for k in ('loss','bio_loss','qa_loss','update_seconds'))
            assert math.isclose(float(row['loss']),.2*float(row['bio_loss'])+.8*float(row['qa_loss']),rel_tol=1e-12)
        streams={}
        for group,r in replay.items():
            label='bio' if group=='biographies' else 'qa'
            assert [x[label+'_sample_sha256'] for x in log]==r['hashes']
            assert state['sample_chains'][group]==r['hashes'][-1]
            assert state['numpy_rngs'][group]==r['numpy_rng']
            assert np.array_equal(state['record_target_tokens'][group].numpy(),r['record_target_tokens'])
            assert int(r['record_target_tokens'].sum())==state['tokens_seen'][group]==37384*(16384 if label=='bio' else 65536)
            streams[group]=dict(update_hashes_checked=len(r['hashes']),records=len(r['record_target_tokens']),
                exact_record_counts=True,exact_rng=True,targets=state['tokens_seen'][group],final_chain=r['hashes'][-1])
        result.append(dict(name=s['name'],status='passed',updates=37384,checkpoint_sha256=ckhash,
            targets=sum(state['tokens_seen'].values()),streams=streams))
        (OUT/'pretraining_replay.json').write_text(json.dumps(dict(status='running',runs=result),indent=2))
        print('PRETRAINING_REPLAY_PASSED',s['name'],flush=True)
        del state,log;gc.collect()
    (OUT/'pretraining_replay.json').write_text(json.dumps(dict(status='passed',runs=result,
        shared_stream_replayed_once=True,independent_replay_seconds={k:v['seconds'] for k,v in replay.items()}),indent=2))

if __name__=='__main__':main()
