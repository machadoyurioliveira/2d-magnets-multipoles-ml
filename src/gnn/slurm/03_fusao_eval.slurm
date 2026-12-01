#!/bin/bash
#SBATCH --job-name=cgcnn_fusao
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=logs/fusao_eval_%j.out
#SBATCH --error=logs/fusao_eval_%j.err
#SBATCH --partition=metano
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p logs

module load miniconda3/22.11.1-gcc-12.2.0-qnqpe5k
eval "$(conda shell.bash hook)"
conda activate cgcnn

REPO_DIR="${REPO_DIR:-$HOME/fm-afm-ml-2d}"
DATA_CSV="${DATA_CSV:-$HOME/dados/dataset_ml_multipolos_com_estrutura_e_composicao.csv}"
CGCNN_ROOT="${CGCNN_ROOT:-$HOME/cgcnn_root}"
OUT_DIR="${OUT_DIR:-$HOME/cgcnn_results}"

echo "=== Avaliando Fusão Out-of-Fold (XGBoost + CGCNN Standard vs. Mag) e Teste t Pareado ==="
python "$REPO_DIR/src/gnn/fusao_xgboost_cgcnn.py" \
    --dataset "$DATA_CSV" \
    --data-root "$CGCNN_ROOT" \
    --oof-dir "$OUT_DIR"
