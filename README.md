# Oklahoma GNN–ViT–KAN

Research code for **Selective Spline-Based Output Heads for Multivariate Surface Analysis over Oklahoma Using Graph Neural Networks and Vision Transformers**.

Author: Miodrag Rancic, Lynker. Contact: mrancic@lynker.com.
Repository: https://github.com/Misha-private/Oklahoma-GNN-ViT-KAN

## Scope

A1 uses conventional pointwise output heads; A2 uses a KAN-inspired piecewise-linear specific-humidity head; A3 uses separate humidity and surface-pressure spline heads. All predict five analysis increments relative to a background. URMA provides supervised targets and the evaluation reference, not independent atmospheric truth. One training realization is reported per configuration. A2 improves pooled test RMSE for all five variables; adding the pressure head gives mixed further changes.

This is a **code preparation package**. Prepared data, trained checkpoints, normalization, and histories are not embedded. See [docs/DATA.md](docs/DATA.md) for required files and remaining release work. No license is asserted yet.

## Layout

* `Multivariate_3DVAR/scripts_3dvar/`: original model, training, data-adapter, builder, evaluation, and Ursa launcher files.
* `Multivariate_3DVAR/scripts_plots/`: original validation-history, case-scan, and map scripts.
* `correct_temp_obs/scripts/`: geometry/interpolation dependency loaded by the data adapter.
* `tools/run_experiment.py`: new path-configuration launcher; uses the original scientific routines unchanged and requires corrected v4 banks.
* `tools/plot_learning_curves.py`: new combined validation-RMSE and train/validation-loss plotter.
* `results/reference/`: numerical test reference transcribed from author-supplied job 27989177 output. These files are not a new evaluation.
* `docs/original_script_manifest.json`: SHA-256 hashes of all 18 supplied original scripts, preserved byte-for-byte.

## Environment

Python 3.11.12 was used on Ursa with an NVIDIA H100 NVL. Original runtime package versions were not supplied. `requirements.txt` lists imports, not exact historical versions. Install a PyTorch build appropriate to your hardware, then the remaining requirements. Fixed GPU numerical identity is not promised across different devices/libraries.

```
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/run_experiment.py --help
```

The repository preparation environment had no PyTorch, GPU data, or checkpoints, so full import/inference tests were not performed there. See docs/VALIDATION.md for checks actually run.

## Configure paths

Run these commands from the repository root. DATA_ROOT is the directory containing the prepared-data tree in docs/DATA.md. OUTPUT_ROOT contains the three run folders with selected checkpoints/history CSVs, or a fresh destination for new training. Avoid pointing new training at archived paper outputs.

For existing Ursa data, for example:

```bash
export DATA_ROOT=/scratch3/NCEPDEV/da/Miodrag.Rancic/ML_DA_Oklahoma
export OUTPUT_ROOT="$DATA_ROOT/Multivariate_3DVAR"
```

On another computer set DATA_ROOT to your downloaded/prepared data location. The launcher locates code relative to itself, independently of DATA_ROOT.

## Evaluate the selected models

```bash
python tools/run_experiment.py evaluate --data-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT" --max-cases 16 --workers 0
python tools/run_experiment.py evaluate --data-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT" --workers 4
```

Evaluation requires CUDA for matched mixed-precision timings. The first command is a smoke test, not scientific evidence. By default each evaluation writes to a new timestamped directory under OUTPUT_ROOT/reproduction_evaluation; --max-cases uses a smoke_test subdirectory. It verifies paper checkpoint epochs 96/89/75 before running. Metrics are pooled over the same 4,416 hours. Never tune against these independent-test results.

## Scan and plot spatial examples

```bash
python tools/run_experiment.py scan --data-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT"
python tools/run_experiment.py maps --data-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT"
```

The scan writes hourly_metrics.csv and selected_cases.csv under reproduction_scan. Maps read that selection and use the v2 batch-position-matched inference implementation, writing native-unit fields, diagnostics, and individual map images under reproduction_maps. Existing paths are refused unless --overwrite is explicitly passed. For an existing selection use --selection-csv /path/to/selected_cases.csv. Final manuscript composite layouts/architecture artwork are not recreated by these map scripts.

## Learning curves

```bash
python tools/plot_learning_curves.py --base "$OUTPUT_ROOT" --output-dir outputs/learning_curves --sample-step 5
```

This writes validation_rmse.pdf/png and cost_function.pdf/png. The sample option displays epochs divisible by five plus the last epoch of each run, matching the manuscript sampling convention; omit it or use 1 for every recorded epoch. Curves use actual CSV epochs. Selected checkpoints are minima over all epochs, including unsampled ones. Temperature is K; humidity is converted to g/kg; winds are m/s; pressure is Pa. Graphical styling is new and need not be pixel-identical to the manuscript figures. The original validation-only plotter is also retained unchanged.

## Train new models

Use a fresh output directory and train-only normalization. First inventory the data:

```bash
python tools/run_experiment.py inventory --data-root "$DATA_ROOT" --output-root outputs/new_training
```

If the fixed training-period normalization was not distributed, generate it solely from the training cases:

```bash
python tools/run_experiment.py normalization --data-root "$DATA_ROOT" --output-root outputs/new_training
```

The explicit normalization command refuses an existing file. Training requires the normalization to exist. Examples:

```bash
python tools/run_experiment.py train --model A1 --epochs 5 --data-root "$DATA_ROOT" --output-root outputs/new_training
python tools/run_experiment.py train --model A1 --epochs 10 --resume --data-root "$DATA_ROOT" --output-root outputs/new_training
```

Repeat for A2 and A3 using --model. The original study resumed in five-epoch jobs; use that sequence for the closest procedural match. The portable launcher also accepts another positive total target epoch. It refuses a fresh start over an existing checkpoint; resume requires last_checkpoint.pt. Early stopping remains active. Archived training ended at 100/97/83 epochs with best checkpoints at 96/89/75; a new run may select different epochs. New checkpoints can be inspected with the original evaluator, but the fixed-paper evaluate/scan/maps launcher deliberately requires the archived selected epochs.

Original Ursa `.sh` files are preserved for provenance and contain account/partition settings and absolute paths. They are not portable defaults. Submit equivalent site-specific jobs that call the portable launcher, or adapt copied launchers to your own installation. Do not overwrite archived paper outputs.

## Attribution and release

Retain original data provenance and the Infrastructure Investment and Jobs Act funding acknowledgement from the manuscript. The personal account location does not change those facts. ChatGPT assisted with scientific-code and manuscript preparation; the author is responsible for final code validation and the journal-required disclosure. This package adds repository documentation and path/plot tooling; it does not replace the author's scientific validation.

Before public release: supply data/checkpoint/history access, record exact package versions, choose an appropriate license, run the smoke/full checks on Ursa, and update the manuscript availability statement to reflect actual access.
