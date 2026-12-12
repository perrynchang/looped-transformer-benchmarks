from collections import Counter
import json
import unittest
from tests.archive_fixtures import archived_inputs, recipe_only
import numpy as np
import torch
from experiments.inverse_calibration_data import rows as prior_rows, tokenizer
from experiments.inverse_augmentation_data import (rows, encoded, make_variants, select_records,
    variant_exposures, expected_totals, fingerprints, SOURCE, KEY_FIELDS)
from experiments.inverse_augmentation_runtime import stream_records, contract, lr, SEEDS
from experiments.inverse_fit_calibration import stream_records as prior_streams, contract as prior_contract, lr as prior_lr
from experiments.manipulation_pilot_data import collate, EpochSampler
from experiments.manipulation_pilot_scoring import metadata


class InverseAugmentationTests(unittest.TestCase):
    def test_original_people_questions_and_split_are_unchanged(self):
        data=rows();old=prior_rows('fit128')
        self.assertEqual(len(data),128)
        self.assertEqual([{k:r[k] for k in old[0]} for r in data],old)
        self.assertEqual(Counter(r['mini_partition'] for r in data),dict(fit=96,holdout=32))
        splits=json.loads((SOURCE/'source_splits.json').read_text())
        ids={r['person_id'] for r in data}
        self.assertEqual(len(ids),128);self.assertTrue(ids<=set(splits['train']))
        self.assertTrue(ids.isdisjoint(splits['validation']+splits['test']))

    def test_variants_preserve_facts_and_no_name_is_supplied(self):
        people,_=metadata(SOURCE);tok=tokenizer()
        for r in rows():
            p=people[r['person_id']]
            self.assertEqual(r['facts'],{k:p[k] for k in KEY_FIELDS})
            self.assertEqual(r['variants'],make_variants(r['person_id'],p,tok))
            self.assertEqual(len({v['prompt'] for v in r['variants']}),5)
            self.assertGreater(len({tuple(v['fact_order']) for v in r['variants']}),1)
            for v in r['variants']:
                self.assertEqual(sorted(v['fact_order']),sorted(KEY_FIELDS))
                for key in KEY_FIELDS:self.assertIn(p[key],v['prompt'])
                self.assertNotIn(p['full_name'],v['prompt'])
                self.assertNotIn('Question:',v['prompt']);self.assertNotIn('Answer:',v['prompt'])
                self.assertEqual(v['target_ids'],r['qa']['target_ids'])
                self.assertEqual(v['target_ids'],r['record']['target_ids'])
                self.assertEqual(tok.encode(v['prompt']+v['completion']).ids+[50256],v['input_ids'][1:]+v['target_ids'])

    def test_all_variants_supervise_only_name_period_and_eos(self):
        cases=[v for r in rows() for v in r['variants']]
        for start in range(0,len(cases),32):
            selected=cases[start:start+32];x,y,m=collate([encoded(v) for v in selected],50256,512)
            for j,v in enumerate(selected):
                p=v['input_ids'][1:];t=v['target_ids'];n=len(p)+len(t)
                self.assertTrue(torch.all(y[j,:len(p)]==-100))
                self.assertEqual(y[j,len(p):n].tolist(),t)
                self.assertEqual(x[j,:n].tolist(),[50256]+(p+t)[:-1])
                self.assertEqual(int(m[j].sum()),n)
                self.assertTrue(torch.all(y[j,n:]==-100))
                self.assertLess(len(v['input_ids'])+32,512)

    def test_qa_and_rehearsal_are_identical_to_previous_control(self):
        data,_,current=stream_records();_,_,old=prior_streams('holdout32')
        self.assertEqual({k:len(v) for k,v in current.items()},dict(qa=96,record=128,rehearsal=30000))
        for name in ('qa','rehearsal'):
            self.assertEqual([(x.tolist(),s) for x,s in current[name]],[(x.tolist(),s) for x,s in old[name]])
        expected=[encoded(r['qa']) for r in data if r['mini_partition']=='fit']
        self.assertEqual([x.tolist() for x,s in current['qa']],[x.tolist() for x,s in expected])

    def test_sampling_preserves_people_and_balances_variants(self):
        data=rows();records=[encoded(r['variants'][0]) for r in data]
        sampler=EpochSampler(128,SEEDS['record']);exposures=np.zeros(128,dtype=np.int64)
        counts=np.zeros((128,5),dtype=np.int64);totals=np.zeros(2,dtype=np.int64)
        for step in range(2000):
            indices=sampler.draw(32)
            chosen,variants=select_records('record',records,indices,exposures)
            for i,v,(x,s) in zip(indices,variants,chosen):
                self.assertEqual(v,int(exposures[i]%5))
                self.assertEqual(x.tolist(),encoded(data[int(i)]['variants'][v])[0].tolist())
                counts[i,v]+=1;totals+=np.array([len(x),len(x)-s])
                exposures[i]+=1
        self.assertTrue(np.all(exposures==500));self.assertTrue(np.all(counts==100))
        self.assertEqual(counts.tolist(),variant_exposures(exposures).tolist())
        self.assertEqual(tuple(totals.tolist()),expected_totals('record',records,exposures))

    def test_variant_selection_handles_repeated_indices_without_mutating_counts(self):
        data=rows();records=[encoded(r['variants'][0]) for r in data];e=np.zeros(128,dtype=np.int64)
        e[3]=4;before=e.copy();chosen,variants=select_records('record',records,[3,3,3],e)
        self.assertEqual(variants,[4,0,1]);self.assertTrue(np.array_equal(e,before))

    @recipe_only('inverse_fit_calibration', 'inverse_augmentation_runtime')
    def test_optimizer_schedule_and_budget_are_unchanged(self):
        current=contract(False);old=prior_contract(False,'holdout32')
        for key in ('model_seed','architecture','qa_training_people','record_training_people','steps',
                    'batch_size_per_stream','sample_seeds','streams','loss','optimizer'):
            self.assertEqual(current[key],old[key])
        for step in (0,1,6,200,1000,1999,2000):self.assertEqual(lr(step),prior_lr(step))

    @archived_inputs('inverse_augmentation_inputs.json')
    def test_historical_source_identities(self):
        self.assertGreater(len(fingerprints()),435)


if __name__=='__main__':unittest.main()
