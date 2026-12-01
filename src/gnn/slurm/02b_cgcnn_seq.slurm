#!/bin/bash
#SBATCH --job-name=cgcnn_seq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --partition=metano
#SBATCH --output=logs/cgcnn_seq_%j.out
#SBATCH --error=logs/cgcnn_seq_%j.err
# Uso: sbatch --time=HH:MM:SS --export=ALL,REPS="2 3 4 5" src/gnn/slurm/02b_cgcnn_seq.slurm
set -uo pipefail
mkdir -p logs
module load miniconda3/22.11.1-gcc-12.2.0-qnqpe5k
eval "$(conda shell.bash hook)"
conda activate cgcnn

REPO_DIR="${REPO_DIR:-$HOME/fm-afm-ml-2d}"
CGCNN_REPO="${CGCNN_REPO:-$HOME/cgcnn}"
CGCNN_ROOT="${CGCNN_ROOT:-$HOME/cgcnn_root}"
OUT_DIR="${OUT_DIR:-$HOME/cgcnn_results}"
EPOCHS="${EPOCHS:-80}"
REPS="${REPS:-2 3 4 5 6 7 8 9}"

for REP_ID in $REPS; do
  for MODE in standard mag mag_pool; do
    if [ -f "$OUT_DIR/$MODE/oof_rep_r${REP_ID}.csv" ]; then
      echo "[skip] r${REP_ID} $MODE ja existe"; continue
    fi
    echo ">>> r${REP_ID} | ${MODE} | $(date)"
    python "$REPO_DIR/src/gnn/train_cv_cgcnn.py" \
      --cgcnn-repo "$CGCNN_REPO" --data-root "$CGCNN_ROOT" --out-dir "$OUT_DIR" \
      --feature-mode "$MODE" --rep "$REP_ID" --epochs "$EPOCHS" \
      --batch-size 64 --h-fea-len 64
  done
done
echo "FIM: reps ${REPS}"
