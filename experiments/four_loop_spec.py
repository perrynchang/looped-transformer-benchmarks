"""Scientific identity for the new four-loop pretraining stage."""
import json
from pathlib import Path
from bios.dataset import sha256

NEW_SOURCES = (
    'experiments/four_loop_spec.py',
    'experiments/four_loop_mixed_model.py',
    'experiments/four_loop_mixed_train.py',
    'experiments/four_loop_mixed_evaluate.py',
    'experiments/four_loop_mixed_study.py',
    'experiments/four_loop_mixed_preflight.py',
    'tests/test_four_loop_mixed.py',
    'configs/four_loop_mixed_vanilla_6_w384.json',
    'configs/four_loop_mixed_loop_6x2_w384.json',
    'configs/four_loop_mixed_loop_6x4_w384.json',
    'docs/FOUR_LOOP_PROTOCOL.md',
    'docs/four_loop_inputs.json',
    'scripts/preflight_bouchet_four_loop_mixed.sbatch',
    'scripts/submit_bouchet_four_loop_mixed.sbatch',
)


def fingerprints():
    spec = json.loads(Path('docs/four_loop_inputs.json').read_text())
    old = dict(spec['historical_sha256'])
    assert len(old) == spec['historical_files'] == 165
    for p, h in dict(old, **spec['baseline_results']).items():
        if sha256(Path(p)) != h:
            raise ValueError('Frozen historical source/result changed: ' + p)
    return dict(old, **spec['baseline_results'], **{p: sha256(Path(p)) for p in NEW_SOURCES})
