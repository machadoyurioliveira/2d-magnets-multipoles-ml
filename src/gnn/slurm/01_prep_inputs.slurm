#!/bin/bash
#SBATCH --job-name=cgcnn_prep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/prep_cgcnn_%j.out
#SBATCH --error=logs/prep_cgcnn_%j.err
#SBATCH --partition=grafeno

set -euo pipefail
mkdir -p logs

module load miniconda3/22.11.1-gcc-12.2.0-qnqpe5k
eval "$(conda shell.bash hook)"
conda activate cgcnn

REPO_DIR="${REPO_DIR:-$HOME/fm-afm-ml-2d}"
CGCNN_REPO="${CGCNN_REPO:-$HOME/cgcnn}"
DATA_CSV="${DATA_CSV:-$HOME/dados/dataset_ml_multipolos_com_estrutura_e_composicao.csv}"
POSCARS_DIR="${POSCARS_DIR:-$HOME/poscars_export}"
CGCNN_ROOT="${CGCNN_ROOT:-$HOME/cgcnn_root}"

echo "=== [1/3] Validando dataset CSV contra corrupção do Excel ==="
python "$REPO_DIR/src/utils/validar_dataset.py" "$DATA_CSV"

echo "=== [2/3] Convertendo POSCARs -> CIFs + mag_features.json + cv_folds.csv ==="
python "$REPO_DIR/src/gnn/prepara_inputs_cgcnn.py" \
    --dataset "$DATA_CSV" \
    --poscars "$POSCARS_DIR" \
    --out "$CGCNN_ROOT" \
    --repeats 10

echo "=== [3/3] Copiando atom_init.json do repositório CGCNN ==="
cp "$CGCNN_REPO/data/sample-regression/atom_init.json" "$CGCNN_ROOT/atom_init.json"

echo "Concluído! Arquivos prontos em $CGCNN_ROOT"
