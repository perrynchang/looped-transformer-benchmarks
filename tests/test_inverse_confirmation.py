import ast
import json
from pathlib import Path
import unittest
from tests.archive_fixtures import archived_inputs, recipe_only
import numpy as np
import torch
from experiments.inverse_confirmation_data import rows,DATA,INPUTS,SOURCE,encoded,select_records,variant_exposures,expected_totals,fingerprints
from experiments.inverse_confirmation_runtime import stream_records,contract,STOPS,lr
from experiments.manipulation_pilot_data import EpochSampler,collate
from experiments.inverse_calibration_data import rows as old_rows


class InverseConfirmationTests(unittest.TestCase):
    def test_original_population_split_and_reserved_test_exclusion(self):
        data=rows();self.assertEqual(len(data),6000)
        splits=json.loads((SOURCE/'source_splits.json').read_text())
        for part,count in [('train',5000),('validation',1000)]:
            selected=[r for r in data if r['partition']==part]
            self.assertEqual(len(selected),count);self.assertEqual({r['person_id'] for r in selected},set(splits[part]))
        self.assertTrue({r['person_id'] for r in data}.isdisjoint(splits['test']))
        self.assertEqual(sum(r['training_probe'] for r in data),256)

    def test_original_qa_record_probe_is_exactly_reused(self):
        actual={(r['partition'],r['person_id']):r for r in rows() if r['partition']=='validation' or r['training_probe']}
        prior=old_rows('probe');self.assertEqual(len(actual),len(prior))
        for p in prior:
            r=actual[(p['partition'],p['person_id'])]
            self.assertEqual(r['qa'],p['qa']);self.assertEqual(r['record'],p['record'])

    def test_every_target_name_and_format_is_consistent(self):
        for r in rows():
            self.assertEqual(r['record_pool'],[r['record']]+r['variants']);self.assertEqual(len(r['record_pool']),6)
            for v in r['record_pool']:
                self.assertEqual(v['target_ids'],r['qa']['target_ids'])
                self.assertNotIn(v['answer'],v['prompt']);self.assertLess(len(v['input_ids'])+32,512)

    def test_training_streams_have_no_validation_questions(self):
        mode=json.loads(INPUTS.read_text())['selected_mode'];data,_,streams=stream_records(mode)
        self.assertEqual({k:len(v) for k,v in streams.items()},dict(qa=5000,record=6000,rehearsal=30000))
        expected=[encoded(r['qa'])[0].tolist() for r in data if r['partition']=='train']
        self.assertEqual([x.tolist() for x,s in streams['qa']],expected)

    def test_cross_epoch_duplicate_person_indices_are_counted_in_order(self):
        data=rows();records=[encoded(r['record']) for r in data];e=np.zeros(6000,dtype=np.int64);e[7]=5
        selected,variants=select_records('record',records,[7,7,7],e)
        self.assertEqual(variants,[5,0,1]);self.assertEqual(e[7],5)
        for row,v in zip(selected,variants):self.assertEqual(row[0].tolist(),encoded(data[7]['record_pool'][v])[0].tolist())
        e[7]=8;counts=variant_exposures(e);self.assertEqual(counts[7].tolist(),[2,2,1,1,1,1])

    def test_variant_token_counters_match_actual_mixed_lengths(self):
        data=rows();records=[encoded(r['record']) for r in data];sampler=EpochSampler(6000,4973)
        e=np.zeros(6000,dtype=np.int64);totals=np.zeros(2,dtype=np.int64)
        for _ in range(600):
            ids=sampler.draw(32);chosen,variants=select_records('record',records,ids,e)
            for i,(x,s) in zip(ids,chosen):e[i]+=1;totals+=np.array([len(x),len(x)-s])
        self.assertEqual(tuple(totals.tolist()),expected_totals('record',records,e))

    def test_name_only_masks_at_training_and_validation_boundaries(self):
        data=rows()
        for i in (0,4999,5000,5999):
            r=data[i];cases=[r['qa']]+r['record_pool'];x,y,m=collate([encoded(v) for v in cases],50256,512)
            for j,v in enumerate(cases):
                p=v['input_ids'][1:];t=v['target_ids'];n=len(p)+len(t)
                self.assertTrue(torch.all(y[j,:len(p)]==-100));self.assertEqual(y[j,len(p):n].tolist(),t)
                self.assertEqual(x[j,:n].tolist(),[50256]+(p+t)[:-1]);self.assertEqual(int(m[j].sum()),n)

    @recipe_only('inverse_fit_calibration', 'inverse_confirmation_runtime')
    def test_locked_recipe_architectures_and_distillation_are_explicit(self):
        mode = json.loads(INPUTS.read_text())['selected_mode']
        self.assertEqual(STOPS,(0,5000,20000,40000))
        for a in ('vanilla_6_w384','loop_6x2_w384','loop_6x4_w384','vanilla_12_w384'):
            c=contract(False,mode,a);self.assertEqual(c['architecture'],a);self.assertEqual(c['steps'],40000)
            self.assertEqual(c['qa_training_people'],5000);self.assertEqual(c['record_training_people'],6000)
            self.assertFalse(c['test_evaluated'])
        with self.assertRaises(AssertionError):contract(False,'kl1' if mode=='kl4' else 'kl4')
        self.assertAlmostEqual(lr(0),.0003);self.assertAlmostEqual(lr(40000),.00003)
        old=ast.parse(Path('experiments/inverse_retention_runtime.py').read_text());new=ast.parse(Path('experiments/inverse_confirmation_runtime.py').read_text())
        function=lambda tree:next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='forward_kl')
        self.assertEqual(ast.dump(function(old)),ast.dump(function(new)))

    @archived_inputs('inverse_confirmation_inputs.json')
    def test_historical_source_identities(self):
        self.assertTrue(json.loads(INPUTS.read_text())['calibration_audited_passed'])
        self.assertGreater(len(fingerprints()),473)


if __name__=='__main__':unittest.main()
