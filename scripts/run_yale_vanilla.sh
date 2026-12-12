#!/usr/bin/env bash
# Called by scripts/submit_bouchet_vanilla.sbatch inside a Bouchet GPU allocation.
# Usage: PYTHON_BIN=/path/to/python bash scripts/run_yale_vanilla.sh 0.0003 [output-directory]
set -euo pipefail

BIO_LR=${1:?Supply BIO learning rate: 0.0003 or 0.001}
case "$BIO_LR" in 0.0003|0.001) ;; *) echo 'Expected 0.0003 or 0.001' >&2; exit 2;; esac
RUN_DIR=${2:-runs/yale_vanilla_lr${BIO_LR}_seed101}
PYTHON_BIN=${PYTHON_BIN:-python3}
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    echo 'Refusing to train outside a Slurm allocation. Submit scripts/submit_bouchet_vanilla.sbatch.' >&2
    exit 2
fi
command -v "$PYTHON_BIN" >/dev/null || { echo "PYTHON_BIN is not executable: $PYTHON_BIN" >&2; exit 2; }
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
mkdir -p "$RUN_DIR"

"$PYTHON_BIN" - "$RUN_DIR" "$BIO_LR" <<'PY'
import hashlib, json, platform, sys, torch
from pathlib import Path
if not torch.cuda.is_available():
    raise SystemExit('CUDA is unavailable. Run inside a GPU allocation with a CUDA PyTorch build.')
root = Path(sys.argv[1])
report = json.loads(Path('data/generated/tokenized_pilot/report.json').read_text())
if report['groups']['biographies']['tokens'] != 3062421 or report['groups']['qa_train']['records'] != 30000:
    raise SystemExit('These fixed budgets require the original 10,000-person tokenized pilot.')
identity = {'bio_learning_rate':float(sys.argv[2]), 'seed':101,
            'sha256':{name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in
                      ['bios/model.py', 'experiments/train.py', 'experiments/data.py',
                       'experiments/evaluate.py', 'scripts/run_yale_vanilla.sh',
                       'experiments/run_state.py',
                       'scripts/submit_bouchet_vanilla.sbatch',
                       'configs/scaling_plan.json',
                       'data/generated/tokenized_pilot/report.json',
                       'data/generated/tokenized_pilot/manifest.json',
                       'data/generated/bios_pilot/manifest.json']}}
identity_path = root/'identity.json'
if identity_path.exists():
    if json.loads(identity_path.read_text()) != identity:
        raise SystemExit('Run settings or source changed. Use a new output directory.')
else:
    if any(root.iterdir()):
        raise SystemExit('Output directory already contains unrelated files. Use a new directory.')
    identity_path.write_text(json.dumps(identity,indent=2)+'\n')
path = root / 'hardware.json'
record = {'python': sys.version, 'platform': platform.platform(), 'torch': str(torch.__version__),
          'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(),
          'bf16_supported': torch.cuda.is_bf16_supported(),
          'gpu_memory_bytes': torch.cuda.get_device_properties(0).total_memory}
if not path.exists():
    path.write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record))
PY

# The helper times commands, logs output, and propagates failures.
run_logged() {
    local label=$1
    shift
    "$PYTHON_BIN" - "$RUN_DIR" "$label" "$@" <<'PY'
import json, subprocess, sys, time
from pathlib import Path
root, label = Path(sys.argv[1]), sys.argv[2]
command = sys.argv[3:]
start = time.monotonic()
with (root / (label+'.log')).open('a') as log:
    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
record = {'label':label, 'command':command, 'elapsed_seconds':time.monotonic()-start,
          'returncode':result.returncode}
with (root/'commands.jsonl').open('a') as f:
    f.write(json.dumps(record)+'\n')
print(json.dumps(record), flush=True)
if result.returncode:
    print('Inspect '+str(root/(label+'.log')), file=sys.stderr)
raise SystemExit(result.returncode)
PY
}

train_to() {
    local phase=$1 stop=$2 current=0
    shift 2
    local checkpoint="$RUN_DIR/$phase/checkpoint.pt"
    local history="$RUN_DIR/$phase/checkpoint_step${stop}.pt"
    if [[ -f "$history" ]]; then
        "$PYTHON_BIN" - "$history" "$phase" "$stop" <<'PY'
import sys, torch
state = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
if state['phase'] != sys.argv[2] or state['step'] != int(sys.argv[3]):
    raise SystemExit('Historical checkpoint phase or step mismatch')
PY
        return
    fi
    "$PYTHON_BIN" -m experiments.run_state training "$RUN_DIR/$phase"
    if [[ -f "$checkpoint" ]]; then
        current=$("$PYTHON_BIN" - "$checkpoint" <<'PY'
import sys, torch
print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['step'])
PY
)
        set -- --resume "$@"
    elif [[ "$phase" == qa ]]; then
        set -- --init-from "$RUN_DIR/bio/checkpoint_step3739.pt" "$@"
    fi
    if (( current > stop )); then
        echo "Missing historical checkpoint $history; refusing to substitute a later one" >&2
        exit 1
    fi
    if (( current < stop )); then
        run_logged "${phase}_to_${stop}" "$PYTHON_BIN" -m experiments.train --phase "$phase" \
            --output "$RUN_DIR/$phase" --stop-at "$stop" --device cuda \
            "$@"
    fi
    cp "$checkpoint" "$history.tmp"
    mv "$history.tmp" "$history"
}

evaluate() {
    local label=$1
    shift
    local action
    action=$("$PYTHON_BIN" -m experiments.run_state evaluation "$RUN_DIR/$label")
    if [[ $action == skip ]]; then return; fi
    run_logged "$label" "$PYTHON_BIN" -m experiments.evaluate --source data/generated/bios_pilot \
        --output "$RUN_DIR/$label" --device cuda --batch-size 16 "$@"
}

# Same 100-exposure LR horizon for both saved BIO checkpoints.
for step in 374 3739; do
    train_to bio "$step" --steps 3739 --batch-size 4 --grad-accumulation 8 \
        --sequence-length 512 --learning-rate "$BIO_LR" --save-every 100 --seed 101
    evaluate "eval_bio_step${step}" --checkpoint "$RUN_DIR/bio/checkpoint_step${step}.pt" \
        --group biographies --bio-people validation --max-examples 1000 --seed 4912
done

# Hold extraction adaptation fixed across the two BIO learning rates.
for step in 1000 5000; do
    train_to qa "$step" --group qa_train --steps 5000 --batch-size 64 \
        --learning-rate 0.0003 --save-every 250 --seed 101
    evaluate "eval_qa_step${step}" --checkpoint "$RUN_DIR/qa/checkpoint_step${step}.pt" \
        --group qa_validation --max-new-tokens 32 --seed 4912
done
echo "Complete: $RUN_DIR"
