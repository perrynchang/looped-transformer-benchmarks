"""Audit archived fixed-neighbor inference against local inputs and old predictions."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import tarfile

from bios.dataset import sha256, dump_json, read_jsonl
from experiments import diagnose_mixed_context as d


def equal(a, b):
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(equal(x, y) for x,y in zip(a,b))
    return a == b


def main():
    archive = Path('artifacts/mixed_context_archive03.tar.gz')
    assert sha256(archive) == Path(str(archive)+'.sha256').read_text().split()[0]
    plan, tokenizer, eos = d.build_plan()
    root = 'runs/mixed_context_diagnostic_archive03/'
    with tarfile.open(archive) as tar:
        def raw(name):
            return tar.extractfile(root+name).read()
        summary = json.loads(raw('summary.json'))
        identity = json.loads(raw('identity.json'))
        assert hashlib.sha256(raw('identity.json')).hexdigest() == summary['identity_sha256']
        assert json.loads(raw('plan.json')) == plan
        assert hashlib.sha256(raw('plan.json')).hexdigest() == summary['plan_sha256']
        assert sha256(Path('artifacts/mixed_context_plan.json')) == summary['plan_sha256']
        assert all(summary[k] == v for k,v in identity.items())
        assert summary['checkpoint_sha256'] == d.CHECKPOINT_SHA == raw('checkpoint.sha256').decode().split()[0]
        assert summary['reference_sha256'] == d.REFERENCE_SHA
        assert not any(summary[k] for k in ('test_evaluated','validation_evaluated','weights_updated'))
        for name,digest in summary['implementation_sha256'].items():
            assert sha256(Path(name)) == digest, name
        assert hashlib.sha256(raw('predictions.jsonl')).hexdigest() == summary['predictions_sha256']
        rows = [json.loads(line) for line in raw('predictions.jsonl').splitlines()]
        assert len(rows) == 1536+2*plan['eligible_questions'] == 4590
        for condition in d.CONDITIONS:
            probes = [p for p in plan['probes'] if condition=='isolated' or p['eligible']]
            predictions = [r for r in rows if r['condition']==condition]
            assert [r['qa_id'] for r in predictions] == [p['qa_id'] for p in probes]
            for r,p in zip(predictions,probes):
                expected_prompt = ([eos] if condition=='isolated' else p[condition]['ids'])+tokenizer.encode(p['prompt']).ids
                assert r['prompt_ids'] == expected_prompt
                assert (r['person_id'],r['attribute'],r['eligible']) == (p['person_id'],p['attribute'],p['eligible'])
                assert 1 <= len(r['generated_ids']) <= 32
                assert all(0 <= t < 50257 for t in r['generated_ids'])
                assert r['finish_reason'] == 'eos' and r['generated_ids'][-1] == eos
                assert eos not in r['generated_ids'][:-1]
                decoded = tokenizer.decode(r['generated_ids'][:-1], skip_special_tokens=False)
                assert decoded == r['generated_text']
                def normalize(s):
                    s = s.strip()
                    return (s[:-1].rstrip() if s.endswith('.') else s).casefold()
                assert r['correct'] == (normalize(decoded) == normalize(p['answer']))
                assert r['target_tokens'] == len(p['target_ids'])
                assert math.isfinite(r['target_nll_nats']) and r['target_nll_nats'] >= 0
        assert summary['isolated_reference_predictions_exact']
        old_archive = Path('artifacts/mixed_training_archive02.tar.gz')
        assert sha256(old_archive) == Path(str(old_archive)+'.sha256').read_text().split()[0]
        with tarfile.open(old_archive) as old:
            reference_raw = old.extractfile('runs/mixed_bio_qa_vanilla_4_seed101/qa_step37384/predictions.jsonl').read()
            assert hashlib.sha256(reference_raw).hexdigest() == d.REFERENCE_SHA
            reference = [r for line in reference_raw.splitlines() if (r := json.loads(line))['partition']=='train']
        isolated = [r for r in rows if r['condition']=='isolated']
        assert len(isolated) == len(reference) == 1536
        for r,old in zip(isolated,reference):
            for key in ('qa_id','generated_ids','generated_text','finish_reason','correct','target_tokens'):
                assert r[key] == old[key]
            assert math.isclose(r['target_nll_nats'],old['target_nll_nats'],rel_tol=1e-6,abs_tol=1e-6)
        for k,v in d.summarize(rows).items():
            assert equal(summary[k],v), k
        accounting = raw('accounting.txt').decode()
        records = [dict(zip(accounting.splitlines()[0].split('|'),line.split('|'))) for line in accounting.splitlines()[1:]]
        assert {r['JobID'] for r in records} == {'archive03','archive03.batch','archive03.extern','archive03.0'}
        assert all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in records)
        assert not tar.extractfile('slurm-mixed-context-archive03.err').read().strip().replace(
            b'Running "module reset". Resetting modules to system default. The following $MODULEPATH directories have been removed: None', b'').strip()
    result = dict(job_id='archive03', archive_sha256=sha256(archive),
        auditor_sha256=sha256(Path(__file__)), audit_passed=True,
        predictions_audited=len(rows), isolated_reference_predictions_exact=True,
        plan_rebuilt_exactly=True, checkpoint_hash_unchanged=True,
        historical_sources_unchanged=True, test_evaluated=False, validation_evaluated=False,
        weights_updated=False, accounting=records, exclusions=plan['exclusions'],
        incidental_answer_text={c:sum(p[c]['incidental_answer_text_present'] for p in plan['probes'] if p['eligible'])
                                for c in ('authentic','unrelated')}, summary=summary)
    dump_json(Path('docs/mixed_context_results.json'),result)
    print(json.dumps({k:v for k,v in result.items() if k!='summary'},indent=2))
    print(json.dumps(summary['paired_cohort'],indent=2))
    print(json.dumps(summary['paired_differences'],indent=2))


if __name__ == '__main__':
    main()
