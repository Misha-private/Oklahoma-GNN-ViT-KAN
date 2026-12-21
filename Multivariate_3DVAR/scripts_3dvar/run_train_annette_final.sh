#!/bin/bash
#SBATCH -J mv_gnn_annette
#SBATCH -A gpu-emc-ai
#SBATCH -q gpu
#SBATCH -p u1-h100
#SBATCH --gres=gpu:h100:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 01:30:00
#SBATCH -o mv_gnn_annette_%j.out
#SBATCH -e mv_gnn_annette_%j.err

# Usage: sbatch run_train_annette_final.sh A1|A2|A3 END_EPOCH
# Submit one block per model at a time. END_EPOCH is 5, 10, ..., 40.
set -euo pipefail

if [[ $# -ne 2 || ! ${2:-} =~ ^(5|10|15|20|25|30|35|40|45|50|55|60|65|70|75|80|85|90|95|100)$ ]]; then
    echo "Usage: sbatch run_train_annette_final.sh A1|A2|A3 {5,10,15,20,25,30,35,40,45,50,55,60,65,70|75|80|85|90|95|100}" >&2
    exit 2
fi

MODEL=$1
END_EPOCH=$2
case "$MODEL" in
    A1) RUN=gnn_vit_direct; ENTRY=train_direct_gnn_vit_v1.py ;;
    A2) RUN=gnn_vit_kan_q; ENTRY=train_direct_gnn_vit_kan_q_v1.py ;;
    A3) RUN=gnn_vit_kan_q_ps; ENTRY=train_direct_gnn_vit_kan_q_ps_v1.py ;;
    *) echo "Unknown model: $MODEL (use A1, A2, or A3)" >&2; exit 2 ;;
esac

ROOT=/scratch3/NCEPDEV/da/Miodrag.Rancic/ML_DA_Oklahoma
BASE="$ROOT/Multivariate_3DVAR"
DIR="$BASE/scripts_3dvar"
BANKS="$BASE/prepared_data_annette_final"
NORM="$BANKS/normalization_training_202201_202302.npz"
OUT="$BASE/${RUN}_annette_final_v1"
PYTHON="$ROOT/venv_ml3dvar/bin/python"

cd "$DIR"
for file in "$DIR/$ENTRY" "$NORM"; do
    if [[ ! -r "$file" ]]; then
        echo "Required file is missing or unreadable: $file" >&2
        exit 1
    fi
done

EXTRA=()
if [[ "$END_EPOCH" == 5 ]]; then
    if [[ -e "$OUT/last_checkpoint.pt" || -e "$OUT/best_checkpoint.pt" ]]; then
        echo "A checkpoint already exists in $OUT. Fresh start refused." >&2
        exit 1
    fi
else
    if [[ ! -r "$OUT/last_checkpoint.pt" ]]; then
        echo "Resume requires $OUT/last_checkpoint.pt" >&2
        exit 1
    fi
    EXTRA+=(--resume)
fi

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

printf 'Model: %s\nHost: %s\nStart UTC: %s\nTarget epoch: %s\nOutput directory: %s\n' \
    "$MODEL" "$(hostname)" "$(date -u)" "$END_EPOCH" "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PYTHON" -u - "$BANKS" "$DIR/$ENTRY" "$OUT" "$END_EPOCH" \
    --mode train \
    --samples-root "$BASE/monthly_samples_v0" \
    --static-file "$ROOT/dataset_temperature_2023_corrected/oklahoma_grid_static.npz" \
    --output-root "$OUT" \
    --norm-file "$NORM" \
    --epochs "$END_EPOCH" \
    --batch-size 4 \
    --num-workers 4 \
    --gnn-layers 4 \
    --hidden-dim 64 \
    --patch-size 16 \
    --vit-dim 128 \
    --vit-depth 4 \
    --vit-heads 4 \
    --lr 2e-4 \
    --weight-decay 1e-5 \
    --patience 8 \
    --grad-clip 1.0 \
    --seed 42 \
    "${EXTRA[@]}" <<'PY'
import runpy
import sys
from pathlib import Path

import train_direct_gnn_vit_v1 as direct

bank_dir, entry, output_dir, end_epoch = sys.argv[1:5]
del sys.argv[1:5]
end_epoch = int(end_epoch)

if end_epoch > 5:
    import torch

    # This checkpoint is produced by this training workflow.
    path = Path(output_dir) / "last_checkpoint.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    saved_epoch = int(checkpoint["epoch"])
    del checkpoint
    if saved_epoch != end_epoch - 5:
        raise SystemExit(
            f"Checkpoint is at epoch {saved_epoch}. "
            f"Target {end_epoch} requires epoch {end_epoch - 5}."
        )
    print(f"Resuming from checkpoint epoch {saved_epoch}", flush=True)

direct.builder.OBS = Path(bank_dir)
direct._cache["month"] = None
print(f"Corrected observation banks: {direct.builder.OBS}", flush=True)

if Path(entry).name == "train_direct_gnn_vit_v1.py":
    direct.trainer.main()
else:
    runpy.run_path(entry, run_name="__main__")
PY

printf 'Finished UTC: %s\n' "$(date -u)"
