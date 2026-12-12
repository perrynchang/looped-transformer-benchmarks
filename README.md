# Loop transformer experiments

This repository contains the code and synthetic data for comparing standard transformers with transformers that reuse the same block of layers across multiple passes. The experiments test whether a model can recall facts it learned from fictional biographies and use them to answer new questions. A separate addition task supplies the operands directly.

## What is included

| Directory | Contents |
| --- | --- |
| [bios/](bios/) | Biography and question generators, validators, GPT-2 tokenization, model definitions, and adapters |
| [configs/](configs/) | Dataset, architecture, and training settings |
| [data/generated/](data/generated/) | Synthetic biographies, question splits, tokenized input, and task targets |
| [experiments/](experiments/) | Training, evaluation, scoring, and experiment-specific checks |
| [scripts/](scripts/) and [artifacts/](artifacts/) | Slurm jobs, launchers, preflight checks, and operational helpers |
| [docs/](docs/README.md) | Training protocols, experiment prerequisites, and input manifests |
| [tests/](tests/) | Tests for the data, model implementations, training, and evaluation |

The BIO corpus has 10,000 fictional people. Each has six facts expressed in five different biographies. All biographies are available during pretraining. Factual question-answer supervision uses 5,000 people, with 1,000 reserved for validation and 4,000 for testing. The target answers in the data are computed from the fictional records.

## Run locally

From the repository root, validate the supplied biographies and manipulation questions with the Python standard library.

```sh
python3 -m bios validate data/generated/bios_pilot
python3 -m bios validate-manipulation data/generated/manipulation_pilot
```

For training, use Python 3.10 or newer. Install PyTorch for your hardware and the BIO dependencies in a virtual environment.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-training.txt -r requirements-tokenization.txt
python -m unittest tests.test_dataset tests.test_manipulation tests.test_training tests.test_loop_model tests.test_tokenization
```

Run a two-step CPU training job using the supplied tokenized corpus. Use a fresh output directory for each invocation.

```sh
python -m experiments.architecture_train --architecture loop_4x2 --phase bio \
  --device cpu --steps 2 --batch-size 1 --sequence-length 32 --output scratch/loop-smoke
```

Use `--architecture vanilla_4` for four unshared layers or `vanilla_8` for eight. The `loop_4x2` model applies the same four layers twice. The larger mixed BIO/QA model settings are in [configs/](configs/).

## Additional experiments

The experiment modules cover factual extraction, birth-month classification and comparison, major-score tasks, inverse lookup, and BIO-based arithmetic. The [standalone addition generator](experiments/addition_control_data.py) draws fresh digit sequences and computes each target sum. Its trainer uses Hugging Face Adafactor. Install `requirements-training.txt` and `requirements-addition-control.txt` together in a separate environment.

## Running on a cluster

Run the Slurm scripts from your project directory on the cluster. They use your site's default allocation unless you set `SBATCH_ACCOUNT` in the submission shell. For helpers that connect over SSH, set `LOOP_CLUSTER_HOST` to your SSH destination and `LOOP_CLUSTER_PROJECT` to the project directory on that host. Check the partition, GPU type, and software environment before submitting.

Multi-stage jobs use checkpoints, predictions, and audit records from earlier stages. Run those prerequisites before their dependents. Historical archive paths in the code use local aliases in place of scheduler job numbers. If you restore archived inputs, use the referenced filenames and check their SHA-256 digests. Exact replay also requires the original source versions. The local quick start uses the distributed data.

[GPT-2 tokenizer credits and license](THIRD_PARTY.md)
