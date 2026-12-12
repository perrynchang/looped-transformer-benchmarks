import unittest
from tests.archive_fixtures import archived_inputs
from dataclasses import asdict
import torch
from bios.loop_model import LoopConfig,LoopGPT2RoPE
from experiments.four_pass_loop_sweep import LOOPS,set_repetitions,tensor_digest,fingerprints


class FourPassSweepTests(unittest.TestCase):
    def test_loop_override_changes_only_repetitions(self):
        model=LoopGPT2RoPE(LoopConfig(n_layers=1,n_heads=2,d_model=8,repetitions=4))
        old=asdict(model.config);before=tensor_digest(model)
        for n in LOOPS:
            set_repetitions(model,n)
            expected=dict(old,repetitions=n)
            self.assertEqual(asdict(model.config),expected);self.assertEqual(tensor_digest(model),before)
        with self.assertRaises(ValueError):set_repetitions(model,5)

    @archived_inputs('four_pass_loop_sweep_inputs.json')
    def test_source_identities(self):self.assertGreater(len(fingerprints()),315)


if __name__=='__main__':unittest.main()
