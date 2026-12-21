#!/bin/bash
#SBATCH -A gpu-emc-ai
#SBATCH -q gpu
#SBATCH -p u1-h100
#SBATCH --gres=gpu:h100:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -J ok_paper_v2
#SBATCH -o ok_paper_v2_%j.out
#SBATCH -e ok_paper_v2_%j.err
set -euo pipefail
ROOT=/scratch3/NCEPDEV/da/Miodrag.Rancic/ML_DA_Oklahoma
BASE="$ROOT/Multivariate_3DVAR"
PYTHON="$ROOT/venv_ml3dvar/bin/python"
SCRIPT="$BASE/scripts_plots/visualize_annette_paper_v2.py"
OUT="$BASE/independent_test_paper_maps_annette_v2"
MODE=${MODE:-maps}
MAX_CASES=${MAX_CASES:-0}
if [[ "$MAX_CASES" != 0 ]]; then OUT="$OUT/smoke_test"; fi
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
ARGS=(--samples-root "$BASE/monthly_samples_v0"
 --obs-root "$BASE/prepared_data_annette_final"
 --static-file "$ROOT/dataset_temperature_2023_corrected/oklahoma_grid_static.npz"
 --norm-file "$BASE/prepared_data_annette_final/normalization_training_202201_202302.npz"
 --baseline-checkpoint "$BASE/gnn_vit_direct_annette_final_v1/best_checkpoint.pt"
 --kan-checkpoint "$BASE/gnn_vit_kan_q_annette_final_v1/best_checkpoint.pt"
 --a3-checkpoint "$BASE/gnn_vit_kan_q_ps_annette_final_v1/best_checkpoint.pt"
 --output-root "$OUT" --dpi 220)
cd "$BASE/scripts_plots"
printf 'Host: %s\nStart UTC: %s\nMode: %s\nOutput: %s\n' "$(hostname)" "$(date -u)" "$MODE" "$OUT"
case "$MODE" in
 scan) "$PYTHON" -u "$SCRIPT" --mode scan --batch-size 4 --max-cases "$MAX_CASES" "${ARGS[@]}" ;;
 maps) "$PYTHON" -u "$SCRIPT" --mode maps --selection-csv "$BASE/independent_test_visualization_annette_final_v1/selected_cases.csv" --variable "${VARIABLE:-all}" "${ARGS[@]}" ;;
 manual) "$PYTHON" -u "$SCRIPT" --mode maps --case "${CASE:?Set CASE=YYYYMMDDHH}" --variable "${VARIABLE:-q}" "${ARGS[@]}" ;;
 *) echo "Unknown mode: $MODE" >&2; exit 2 ;;
esac
printf 'Finished UTC: %s\n' "$(date -u)"
