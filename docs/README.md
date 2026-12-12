# Experiment protocols and input manifests

The Markdown files in this directory describe objectives, data, training schedules, or evaluation procedures. Experiment runners include these files in their source fingerprints. The `*_inputs.json` files identify input data, sampler seeds, checkpoint paths, and prerequisite stages. A target answer in `arithmetic_diagnostic_inputs.json` is the answer computed from the input numbers. The scaled mixed-training reference records the order and size of sampled batches.

## Starting a run

For a fresh training example, start with the [repository README](../README.md). Later studies build on earlier checkpoints and check their SHA-256 digests. The following dependencies determine which stages to run first.

| Experiment family | Inputs needed for continuation |
| --- | --- |
| Month parity, month comparison, major-score tasks and the four-pass study | Start with the specified mixed BIO/QA checkpoint and the task data. Rehearsal, fact-first, loop-sweep and reserved-population controls also validate the upstream adapters, run records or native-generation references listed in their manifests. |
| Inverse questions | Start with the completion suite. Calibration, augmentation and retention prepare the inverse-question control. Generate the full-population confirmation manifest from a locally audited calibration with `artifacts/prepare_inverse_confirmation.py`. Its public template leaves the calibration approval unset. The repair and matched-backbone stages validate their parent runs. |
| Digit-separated addition | The number-format and digit-depth stages use the original BIO/QA initializations. The diagnostic takes their arithmetic checkpoints. Duration and cooldown continue those checkpoints with their optimizer and sampler states. Standalone digit-vocabulary addition uses fresh model weights. |
| BIO birth-year addition | The BIO-year and fact-first recipes start from mixed BIO/QA weights. The two-row and full-population adaptations require a previous BIO-addition checkpoint. The matched vanilla/two-pass comparison uses the population data with fresh adapters on the original BIO/QA weights. |

## Historical fingerprints

A saved checkpoint, archive, or preflight receipt belongs to the exact input manifest and source files used to produce it. The public protocol excerpts have different digests from the full historical records. The historical hash lists identify the required versions; they are insufficient for resuming an archived GPU run from this checkout alone. An exact continuation needs the original files, checkpoints, and predecessor artifacts. In a new run, generate the predecessor artifacts and freeze the new source and input identities before training.

Where supplied, the stage's preparation entry point creates that new manifest in a fresh run workspace. For example, `experiments.arithmetic_diagnose prepare` prepares the arithmetic diagnostic; `experiments.arithmetic_duration_spec` and `experiments.arithmetic_cooldown_spec` prepare its two continuation stages. For BIO addition the corresponding modules are `experiments.bio_addition_repair_spec`, `experiments.bio_token_repair_spec`, `experiments.bio_population_repair_spec`, and `experiments.bio_loop_comparison_spec`. Invoke these as Python modules with `python -m` once their prerequisite data and checkpoints are in place. The preparation routines protect existing manifests and run directories from being overwritten.
