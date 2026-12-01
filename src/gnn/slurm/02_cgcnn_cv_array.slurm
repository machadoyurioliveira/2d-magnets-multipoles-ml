#!/bin/bash
#SBATCH --job-name=cgcnn_cv
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --array=0-9
#SBATCH --time=02:00:00
#SBATCH --output=logs/cgcnn_cv_%A_r%a.out
#SBATCH --error=logs/cgcnn_cv_%A_r%a.err
#SBATCH --partition=metano

# ==============================================================================
# Como usar no cluster Carbono (UFABC):
#   Partições com GPU na Carbono: metano (a30), etileno (a40/l40s), benzeno (l40s), grafite (1h)
#   1. Para testar rápido apenas as 2 primeiras repetições (r0 e r1 = 10 folds):
#      sbatch --array=0-1 src/gnn/slurm/02_cgcnn_cv_array.slurm
#
#   2. Para rodar todas as 10 repetições (r0..r9 = 50 folds):
#      sbatch src/gnn/slurm/02_cgcnn_cv_array.slurm
#
# Cada tarefa do array ($SLURM_ARRAY_TASK_ID) treina os 5 folds da repetição r
# para AMBOS os modos:
#   - 'standard' (CGCNN puro, só número atômico)
#   - 'mag'      (CGCNN enriquecido com features magnéticas por sítio)
# ==============================================================================

set -euo pipefail
mkdir -p logs

module load miniconda3/22.11.1-gcc-12.2.0-qnqpe5k
eval "$(conda shell.bash hook)"
conda activate cgcnn

REPO_DIR="${REPO_DIR:-$HOME/fm-afm-ml-2d}"
CGCNN_REPO="${CGCNN_REPO:-$HOME/cgcnn}"
CGCNN_ROOT="${CGCNN_ROOT:-$HOME/cgcnn_root}"
OUT_DIR="${OUT_DIR:-$HOME/cgcnn_results}"
EPOCHS="${EPOCHS:-80}"

REP_ID="${SLURM_ARRAY_TASK_ID:-0}"

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Task (Rep): r${REP_ID}"
nvidia-smi || echo "Sem GPU visível via nvidia-smi (PyTorch usará CPU automaticamente)"

for MODE in standard mag mag_pool; do
    echo ""
    echo "=================================================================="
    echo ">>> Treinando Repetição r${REP_ID} | Modo: ${MODE}"
    echo "=================================================================="
    python "$REPO_DIR/src/gnn/train_cv_cgcnn.py" \
        --cgcnn-repo "$CGCNN_REPO" \
        --data-root "$CGCNN_ROOT" \
        --out-dir "$OUT_DIR" \
        --feature-mode "$MODE" \
        --rep "$REP_ID" \
        --epochs "$EPOCHS" \
        --batch-size 64 \
        --h-fea-len 64
done

echo "Repetição r${REP_ID} finalizada para ambos os modos (standard e mag)!"
