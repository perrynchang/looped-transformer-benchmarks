"""Audit the archived mixed preflight without downloading weights or running models."""
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from bios.dataset import sha256


def main():
    archive = Path('artifacts/mixed_preflight_archive01.tar.gz')
    assert sha256(archive) == Path(str(archive)+'.sha256').read_text().split()[0]
    prefix = 'runs/mixed_preflight_archive01/'
    with tarfile.open(archive) as tar:
        def raw(name):
            return tar.extractfile(prefix+name).read()
        def read(name):
            return json.loads(raw(name))
        result = read('passed.json')
        assert result['status'] == 'passed' and result['exact_full_size_resume']
        assert result['exact_per_update_metrics'] and not result['test_evaluated']
        for name, digest in result['identity']['sha256'].items():
            assert sha256(Path(name)) == digest, name
        contract = result['identity']['training_contract']
        root = Path('data/generated/tokenized_pilot')
        for name, digest in contract['data_hashes'].items():
            assert sha256(root/name) == digest, name
        assert contract['config_sha256'] == sha256(Path('configs/scaling_plan.json'))
        commands = [json.loads(line) for line in raw('commands.jsonl').splitlines()]
        assert [c['label'] for c in commands] == ['continuous', 'partial', 'resume', 'qa', 'qa_no_eos', 'bio']
        assert all(c['returncode'] == 0 for c in commands)
        report = json.loads((root/'report.json').read_text())
        for run in ('continuous', 'resumed'):
            rows = list(csv.DictReader(io.StringIO(raw(run+'/metrics.csv').decode())))
            assert [int(r['step']) for r in rows] == list(range(1, 13))
            rngs = {g: np.random.default_rng(101) for g in ('biographies', 'qa_train')}
            chains = {g: bytes(32) for g in rngs}
            for step, row in enumerate(rows, 1):
                for _ in range(8):
                    for g in ('biographies', 'qa_train', 'qa_train', 'qa_train', 'qa_train'):
                        starts = rngs[g].integers(0, report['groups'][g]['tokens']-512, size=4)
                        chains[g] = hashlib.sha256(chains[g]+starts.astype('<i8').tobytes()).digest()
                assert abs(float(row['learning_rate'])-.001*step/1000) < 1e-15
                assert int(row['bio_tokens']) == 16384 and int(row['qa_tokens']) == 65536
                assert int(row['bio_tokens_seen']) == step*16384
                assert int(row['qa_tokens_seen']) == step*65536
                assert row['bio_sample_sha256'] == chains['biographies'].hex()
                assert row['qa_sample_sha256'] == chains['qa_train'].hex()
                expected_loss = .2*float(row['bio_loss'])+.8*float(row['qa_loss'])
                assert abs(float(row['loss'])-expected_loss) < 1e-12
        evaluated = 0
        for label in ('qa', 'qa_no_eos', 'bio'):
            s = read(label+'/summary.json')
            data = raw(label+'/predictions.jsonl')
            assert hashlib.sha256(data).hexdigest() == s['predictions_sha256']
            assert s['checkpoint_sha256'] == result['checkpoint_sha256'][prefix+'resumed/checkpoint.pt']
            assert s['checkpoint_step'] == 12 and s['checkpoint_smoke']
            assert s['initial_eos'] == (label != 'qa_no_eos')
            assert not s['full_validation'] and not s['test_evaluated'] and not s['context_supplied']
            rows = [json.loads(line) for line in data.splitlines()]
            if label.startswith('qa'):
                assert len(rows) == 24
            for metric in s['summary']:
                subset = [r for r in rows if r['partition'] == metric['partition']
                          and r['condition'] == metric['condition']
                          and (metric['attribute'] == 'all' or r['attribute'] == metric['attribute'])]
                assert len(subset) == metric['examples']
                assert sum(r['correct'] for r in subset) == metric['correct']
            evaluated += len(rows)
        accounting = tar.extractfile('artifacts/mixed_preflight_archive01_accounting.txt').read().decode()
        for row in list(csv.DictReader(io.StringIO(accounting), delimiter='|')):
            assert row['State'] == 'COMPLETED' and row['ExitCode'] == '0:0'
        assert abs(result['benchmark']['projected_training_hours'] -
                   result['benchmark']['mean_update_seconds']*37384/3600) < 1e-12
        Path('docs/mixed_training_preflight_results.json').write_text(json.dumps(result, indent=2)+'\n')
        audit = dict(status='passed', job_id='archive01', archive_sha256=sha256(archive),
            stages=len(commands), replayed_updates=24, prediction_records= evaluated,
            source_data_identities_match=True, accounting=accounting, test_evaluated=False)
        Path('docs/mixed_training_preflight_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
        print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
