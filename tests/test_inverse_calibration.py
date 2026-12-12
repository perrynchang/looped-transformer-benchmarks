from collections import Counter
import json
import unittest
from tests.archive_fixtures import archived_inputs, recipe_only
import torch
from experiments.inverse_calibration_data import rows,tokenizer,batch,fingerprints,record_prompt,SOURCE,TOKENS
from experiments.completion_suite_data import TaskRecords
from experiments.manipulation_pilot_scoring import metadata
from experiments.inverse_fit_calibration import stream_records,contract,lr


class InverseCalibrationTests(unittest.TestCase):
    def test_probe_matches_original_records_exactly(self):
        tok=tokenizer();source=TaskRecords(SOURCE,TOKENS,'inverse_reverse','direct')
        records={r['person_ids'][0]:r for r in source.rows if r['kind']=='record'}
        probe=rows('probe');self.assertEqual(Counter(r['partition'] for r in probe),dict(train=256,validation=1000))
        for r in probe:
            self.assertEqual(r['record'],record_prompt(records[r['person_id']],tok))
            self.assertEqual(r['qa']['answer'],r['record']['answer'])
            self.assertTrue(r['record_seen_during_original_training'])

    def test_calibration_split_is_fixed_and_excludes_original_validation_test(self):
        data=rows('fit128');self.assertEqual(len(data),128)
        splits=json.loads((SOURCE/'source_splits.json').read_text())
        ids={r['person_id'] for r in data};self.assertEqual(len(ids),128)
        self.assertTrue(ids<=set(splits['train']));self.assertTrue(ids.isdisjoint(splits['validation']+splits['test']))
        self.assertEqual(Counter(r['mini_partition'] for r in data),dict(fit=96,holdout=32))

    def test_names_only_targets_and_input_shift(self):
        data=rows('fit128');tok=tokenizer()
        for fmt in ('qa','record'):
            for start in range(0,len(data),32):
                indices=list(range(start,start+32));x,y,m=batch(data,indices,fmt,'cpu')
                for j,i in enumerate(indices):
                    r=data[i][fmt];prefix=r['input_ids'][1:];target=r['target_ids'];n=len(prefix)+len(target)
                    self.assertTrue(torch.all(y[j,:len(prefix)]==-100))
                    self.assertEqual(y[j,len(prefix):n].tolist(),target)
                    self.assertEqual(x[j,:n].tolist(),[50256]+(prefix+target)[:-1])
                    self.assertEqual(int(m[j].sum()),n)
                    self.assertTrue(torch.all(y[j,n:]==-100))
                    self.assertEqual(tok.encode(' '+r['answer']+'.').ids+[50256],target)
                    self.assertNotIn(r['answer'],r['prompt'])

    def test_holdout_excludes_inverse_questions_but_keeps_records(self):
        data,_,streams=stream_records('holdout32')
        self.assertEqual({k:len(v) for k,v in streams.items()},dict(qa=96,record=128,rehearsal=30000))
        expected=[r['qa']['input_ids'][1:]+r['qa']['target_ids'] for r in data if r['mini_partition']=='fit']
        self.assertEqual([x.tolist() for x,s in streams['qa']],expected)
        _,_,all_streams=stream_records('fit128');self.assertEqual(len(all_streams['qa']),128)

    @recipe_only('inverse_fit_calibration')
    def test_contract_and_schedule(self):
        self.assertEqual(contract(False)['batch_size_per_stream'],32)
        self.assertEqual(contract(False,'holdout32')['qa_training_people'],96)
        self.assertAlmostEqual(lr(0),.0003);self.assertAlmostEqual(lr(2000),.00003)

    @archived_inputs('inverse_calibration_inputs.json')
    def test_historical_source_identities(self):
        self.assertGreater(len(fingerprints()),420)


if __name__=='__main__':unittest.main()
