#!/bin/bash
#SBATCH -J mv_gnn_final_test
#SBATCH -A gpu-emc-ai
#SBATCH -q gpu
#SBATCH -p u1-h100
#SBATCH --gres=gpu:h100:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o mv_gnn_final_test_%j.out
#SBATCH -e mv_gnn_final_test_%j.err

set -euo pipefail
ROOT=/scratch3/NCEPDEV/da/Miodrag.Rancic/ML_DA_Oklahoma
BASE=${ROOT}/Multivariate_3DVAR
DIR=${BASE}/scripts_3dvar
PY=${ROOT}/venv_ml3dvar/bin/python
BANK=${BASE}/prepared_data_annette_final
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export EVAL_BASE="${BASE}"
export EVAL_BANK="${BANK}"
export MAX_CASES="${MAX_CASES:-0}"
cd "${DIR}"
printf 'Host: %s\nStart UTC: %s\nMAX_CASES: %s\n' "$(hostname)" "$(date -u)" "${MAX_CASES}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"${PY}" -u - <<'PY'
import os
import runpy
import sys
from pathlib import Path
import torch
import train_direct_gnn_vit_v1 as direct

base = Path(os.environ['EVAL_BASE'])
bank = Path(os.environ['EVAL_BANK'])
limit = int(os.environ['MAX_CASES'])
if limit < 0:
    raise ValueError('MAX_CASES must be nonnegative')

# Require corrected v4 banks; never fall back to older versions.
direct.builder.OBS = bank
def corrected_bank(month):
    path = bank / f'fivevar_obs_bank_{month}_v4.npz'
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
direct.builder.find_obs_bank = corrected_bank
for month in (f'2023{m:02d}' for m in range(7, 13)):
    print('Corrected bank:', corrected_bank(month), flush=True)

models = [
    ('baseline', 'gnn_vit_direct_annette_final_v1', 96),
    ('kan', 'gnn_vit_kan_q_annette_final_v1', 89),
    ('kan-q-ps', 'gnn_vit_kan_q_ps_annette_final_v1', 75),
]
checkpoint_args = []
for flag, folder, expected in models:
    path = base / folder / 'best_checkpoint.pt'
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if int(ck['epoch']) != expected:
        raise ValueError(f'{path}: expected epoch {expected}, got {ck["epoch"]}')
    print(f'{flag}: best epoch {ck["epoch"]}, validation cost {ck["best"]}', flush=True)
    checkpoint_args += [f'--{flag}-checkpoint', str(path)]
    del ck

# Separate every submission's outputs, including smoke tests.
job = os.environ.get('SLURM_JOB_ID', 'manual')
out = base / 'independent_test_comparison_annette_final_v1' / f'job_{job}'
if limit:
    out = out / 'smoke_test'
sys.argv = [
    'evaluate_direct_gnn_vit_comparison_a1_a2_a3_v1.py',
    '--samples-root', str(base / 'monthly_samples_v0'),
    '--static-file', str(base.parent / 'dataset_temperature_2023_corrected' / 'oklahoma_grid_static.npz'),
    '--norm-file', str(bank / 'normalization_training_202201_202302.npz'),
    *checkpoint_args,
    '--output-root', str(out),
    '--batch-size', '4', '--num-workers', '4',
    '--warmup-batches', '2', '--max-cases', str(limit),
]
print('Output:', out, flush=True)
runpy.run_path('evaluate_direct_gnn_vit_comparison_a1_a2_a3_v1.py', run_name='__main__')
PY
printf 'Finished UTC: %s\n' "$(date -u)"

