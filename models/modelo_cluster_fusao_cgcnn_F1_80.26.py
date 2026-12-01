"""
modelo_cluster_fusao_cgcnn_F1_80.26.py

Modelo Oficial para execução em Cluster com SLURM:
Fusão Tardia Super-Ensemble Tabular + CGCNN Tripla (standard + mag + mag_pool, w = 0.20).
Desempenho oficial verificado (50 folds, 2.153 materiais corrigidos):
  - F1 Ponderado = 80,26 % +/- 1,58 %
  - ROC-AUC      = 0,8858 (pico 0,8860 em w=0.10)
  - MCC          = 0,6018

Pré-requisitos no Cluster SLURM:
  - conda activate cgcnn
  - /home/<user>/dados/dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv
  - /home/<user>/cgcnn_root/cv_folds.csv
  - /home/<user>/cgcnn_results_corrigido/{standard,mag,mag_pool}/oof_rep_r0..r9.csv

Uso no Cluster SLURM:
  cd /home/<user>/fm-afm-ml-2d/src/gnn
  python ../../models/modelo_cluster_fusao_cgcnn_F1_80.26.py
"""
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
GNN_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", "src", "gnn"))
if GNN_DIR not in sys.path:
    sys.path.insert(0, GNN_DIR)

from fusao_50folds_corrigido import main

if __name__ == "__main__":
    main()
