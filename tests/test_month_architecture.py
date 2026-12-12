import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from tests.archive_fixtures import requires_files
import torch
from bios.loop_model import LoopGPT2RoPE
from bios.qa_adapter import LoRAExtraction,parameter_counts
from experiments.matched_mixed_model import research_config
from experiments.month_retention_spec import contract as old_contract
from experiments.month_architecture_spec import contract,ARCHITECTURES,ADAPTER_COUNTS,initial_path
from experiments.month_architecture_train import train
from experiments.month_retention_train import train as old_train
from experiments.month_architecture_runtime import validate
from tests.test_month_retention import read_state,equal_nested,stable_metrics


def equivalent_state(a,b):
    # Only lineage metadata differs between the reused baseline and versioned trainer.
    a=copy.deepcopy(a);b=copy.deepcopy(b)
    for state in (a,b):
        state.pop('phase')
        for key in ('phase','architecture','init_sha256','implementation_sha256'):
            state['training_contract'].pop(key)
    return equal_nested(a,b)


class ArchitectureTests(unittest.TestCase):
    def test_reference_contract_only_changes_lineage(self):
        old=old_contract('birth_month_even','direct',True)
        new=contract('birth_month_even','direct',True,'vanilla_6_w384')
        for k in ('phase','architecture','init_sha256'):
            old.pop(k);new.pop(k)
        self.assertEqual(old,new)

    def test_out_of_scope_recipes_rejected(self):
        for fmt,replay,arch in [('cot',True,'vanilla_6_w384'),('direct',False,'loop_6x2_w384'),('direct',True,'unknown')]:
            with self.assertRaises(ValueError):contract('birth_month_even',fmt,replay,arch)

    def test_unique_adapter_counts_and_sharing(self):
        for arch in ARCHITECTURES:
            model=LoRAExtraction(LoopGPT2RoPE(research_config(arch)))
            self.assertEqual(parameter_counts(model)['trainable'],ADAPTER_COUNTS[arch])
            self.assertEqual(len(model.base.blocks),6 if arch!='vanilla_12_w384' else 12)
            self.assertEqual(model.config.repetitions,2 if arch=='loop_6x2_w384' else 1)
            self.assertTrue(all(not p.requires_grad for n,p in model.named_parameters() if n.startswith('base.') and '.q.a' not in n and '.q.b' not in n and '.v.a' not in n and '.v.b' not in n))

    @requires_files(initial_path('vanilla_6_w384'))
    def test_cpu_reference_training_and_resume_equivalence(self):
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            args=SimpleNamespace(task='birth_month_even',fmt='direct',rehearsal=True,architecture='vanilla_6_w384',
                init_from=initial_path('vanilla_6_w384'),output=root/'old',stop_at=2,batch_size=2,device='cpu',smoke=True,resume=False)
            a=read_state(old_train(args));old_metrics=stable_metrics(args.output/'metrics.csv')
            args.output=root/'new';b=read_state(train(args))
            self.assertTrue(equivalent_state(a,b));self.assertEqual(old_metrics,stable_metrics(args.output/'metrics.csv'))
            args.output=root/'resumed';args.stop_at=1;train(args);args.stop_at=2;args.resume=True
            c=read_state(train(args));self.assertTrue(equal_nested(b,c))
            with self.assertRaises(ValueError):validate(c,architecture='loop_6x2_w384')
            with self.assertRaises(ValueError):validate(c,research=True)
            altered=copy.deepcopy(c);altered['model_config']['repetitions']=2
            with self.assertRaises(ValueError):validate(altered)


if __name__=='__main__':unittest.main()
