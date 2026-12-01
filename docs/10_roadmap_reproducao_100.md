# Roadmap de Reprodução 100 % Ponta a Ponta (`fm-afm-ml-2d`)

Este guia descreve **todas as etapas**, **pré-requisitos**, **onde rodar** (**PC Local** vs. **Cluster SLURM**) e **quais scripts executar** para reproduzir integralmente o projeto — desde o `.db` do C2DB e cálculos DFT no VASP até os modelos finais de Machine Learning, CGCNN, SHAP e análise de *spin splitting*.

> **Atalho:** Se o objetivo for apenas reproduzir as métricas finais de ML (**F1 = 80,19 %** local ou **80,26 %** com CGCNN), pule direto para a **Fase 5** usando o CSV oficial já processado (`data/dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv`).

---

## Fase 0 — Insumos e Ambiente (Pré-requisitos)

| Requisito | Onde precisa | Para que serve |
| :--- | :--- | :--- |
| **Python 3.10+** (`numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `matplotlib`) | Local e Cluster | Treino tabular, SHAP e gráficos |
| **`ase`, `pymatgen`, `matminer`** | Local (ou nó CPU do Cluster) | Leitura do `.db`, geração de `POSCAR`s, `ExchPath`, `CoordFP`, `Magpie`, `GKA`, `ELEC`/`OXI` |
| **`c2db-2022-11-30.db`** *(solicitar ao projeto C2DB)* | Local (ou Cluster) | Estruturas 2D de partida (Fase 1) |
| **Licença VASP + `potpaw_PBE.54` + VASPKIT + SLURM** | Cluster CPU | Apenas se for refazer os cálculos DFT (Fase 2) |
| **PyTorch + CUDA (GPU)** | Cluster GPU | Apenas se for retreinar a CGCNN do zero (Fase 5B) |

---

## Fase 1 — Extração do `.db`, Filtro Magnético e Multipolos Locais
- **Onde rodar:** PC Local (CPU) ou nó CPU do Cluster.
- **Necessário:** `c2db-2022-11-30.db` + `ase`, `numpy`, `pandas`.
- **Script:** [`src/dataset/extrai_c2db_etapa0.py`](../src/dataset/extrai_c2db_etapa0.py)
  ```bash
  python src/dataset/extrai_c2db_etapa0.py --db "/caminho/para/c2db-2022-11-30.db" --out-csv data/dataset_ml_multipolos_pronto.csv --poscar-dir data/poscars
  ```
- **O que gera:** `POSCAR_<ID>` e o CSV base (`ID` como `str`, `Layer_Group`, `Dipolo_*`, `Quadrupolo_*`, `Octopolo_*`, `*_Mag`, `MAGMOM_Inicial_*`), já com o cálculo do raio de platô e remoção de sistemas não-magnéticos (`NM`/`N/A` com `MagMom == 0`).

---

## Fase 2 — Cálculos DFT no VASP *(Opcional — só se for gerar os rótulos FM/AFM do zero)*

### 2.1 Geração dos inputs VASP (`INCAR`, `KPOINTS`, `POTCAR`, `MAGMOM`, `LDAU`)
- **Onde rodar:** PC Linux Local ou nó de login do Cluster (requer `potpaw_PBE.54` e `vaspkit`).
- **Scripts:** [`src/dft_setup/run_vaspkit_workflow_v3.py`](../src/dft_setup/run_vaspkit_workflow_v3.py) e [`src/dft_setup/run_all.py`](../src/dft_setup/run_all.py)
  - Ajuste `POT_LIB_ROOT` em `run_vaspkit_workflow_v3.py` para o caminho da sua pasta `potpaw_PBE.54`.
  - Organiza as pastas em `batch_1` a `batch_5` (por número de átomos) com `SCF_FM_v2`, `SCF_AFM_v2` e `BANDS_*`.

### 2.2 Submissão dos SCFs FM/AFM e Bandas via SLURM
- **Onde rodar:** Cluster com **SLURM** (nós CPU com VASP).
- **Scripts:** [`src/dft_setup/submit_vasp_array.slurm`](../src/dft_setup/submit_vasp_array.slurm) e [`src/dft_setup/run_material.sh`](../src/dft_setup/run_material.sh)
  - Veja [`src/dft_setup/README.md`](../src/dft_setup/README.md) para adaptar `#SBATCH -p`, módulos `openmpi`/`vasp`, `--mem-per-cpu=4G` e limite de array (`%3`) contra estouro de RAM (OOM).

### 2.3 Auditoria de Convergência DFT, `|MAGMOM|` e *Spin Splitting*
- **Onde rodar:** Cluster (onde estão os `OUTCAR`/`INCAR`/`EIGENVAL`).
- **Scripts:**
  1. [`src/dft_audit/extrair_magmom_sem_leakage.py`](../src/dft_audit/extrair_magmom_sem_leakage.py) $\rightarrow$ lê `INCAR` neutro e gera `magmom_processado_cluster.csv`.
  2. [`src/dft_audit/generate_summary_table.py`](../src/dft_audit/generate_summary_table.py) $\rightarrow$ lê `OUTCAR`/`POSCAR`, compara $E_f$ e estado magnético convergido, gerando `tabela_resumo.txt` (`OK`, `COLAPSO_NM`, `INVERTEU`, `MIXED`).
  3. [`src/dft_audit/generate_summary_table_2.py`](../src/dft_audit/generate_summary_table_2.py) $\rightarrow$ resolve os casos que trocaram de estado durante o SCF (`trocaram_gs_convergido.txt`).
  4. *(Bandas / Altermagnetos)* [`src/dft_audit/plot_splitting_batch.py`](../src/dft_audit/plot_splitting_batch.py) e [`src/dft_audit/plot_splitting_summary.py`](../src/dft_audit/plot_splitting_summary.py) $\rightarrow$ gráficos `*_splitting.png`, `splitting_summary.csv` e `splitting_summary.png`.

---

## Fase 3 — Engenharia de Descritores Físicos (Zero DFT na Inferência)
- **Onde rodar:** PC Local (CPU) ou nó CPU do Cluster (`pymatgen`, `matminer`).
- **Ordem sequencial:**
  1. **Estrutura (`ExchPath_*`, `CoordFP_*`, `Simetria_*`):** [`src/dataset/extrai_descritores_estruturais.py`](../src/dataset/extrai_descritores_estruturais.py)
  2. **Composição Magpie (`MagpieData_*`):** [`src/dataset/adiciona_element_property.py`](../src/dataset/adiciona_element_property.py) *(manter `n_jobs=1`)*
  3. **Desacoplamento GKA v1 (`GKA_*`):** [`src/gnn/cv50_gka_oficial.py`](../src/gnn/cv50_gka_oficial.py)
  4. **Física Eletrônica, Oxidação & GKA v2 (`ELEC_*`, `OXI_*`, `GKA2_*`):** [`src/gnn/test_fisica_eletronica_gka2.py`](../src/gnn/test_fisica_eletronica_gka2.py) $\rightarrow$ gera `dataset_ml_multipolos_estrut_comp_gka_v2.csv`.

---

## Fase 4 — Correção dos Rótulos DFT (`255 INVERTEU`)
- **Onde rodar:** Cluster ou PC Local (CPU).
- **Necessário:** CSV da Fase 3 + `tabela_resumo.txt` (da Fase 2.3).
- **Script:** [`src/gnn/final_corrigido_super_ensemble_cgcnn.py`](../src/gnn/final_corrigido_super_ensemble_cgcnn.py)
- **Saída oficial:** `data/dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv` (2.153 materiais × 474 colunas).

---

## Fase 5 — Treino e Validação Oficial (50 Folds Aninhados)

### Caminho A — PC Local (100 % CPU, ~5–10 min)
- **Necessário:** apenas `data/dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv`.
- **Comando:**
  ```bash
  python models/modelo_local_super_ensemble_F1_80.19.py
  ```
- **Resultado esperado:** **F1 = 80,19 % ± 1,54 %** | **ROC-AUC = 0,8849** | **MCC = 0,6002** (`results/modelo_local_super_ensemble_F1_80.19_folds.csv`).

### Caminho B — Cluster SLURM com GPU (Super-Ensemble + CGCNN Tripla)
- **Necessário:** PyTorch + CUDA em GPU, `pymatgen` e os `.cif`/POSCARs.
- **Passo 5B.1 (CPU):** gerar grafos e features atômicas magnéticas (`standard`, `mag`, `mag_pool`) + `cv_folds.csv`:
  ```bash
  python src/gnn/prepara_cgcnn_corrigido.py
  ```
- **Passo 5B.2 (GPU SLURM):** treinar a CGCNN nos 3 modos × 10 repetições (`r0..r9` = 50 folds) com [`src/gnn/train_cv_cgcnn.py`](../src/gnn/train_cv_cgcnn.py) via [`src/gnn/slurm/02_cgcnn_cv_array.slurm`](../src/gnn/slurm/02_cgcnn_cv_array.slurm) (ajustando partição GPU e caminhos do cluster).
- **Passo 5B.3 (CPU):** executar a fusão tardia (`w = 0,20`):
  ```bash
  cd src/gnn
  python ../../models/modelo_cluster_fusao_cgcnn_F1_80.26.py
  ```
- **Resultado esperado:** **F1 = 80,26 % ± 1,58 %** | **ROC-AUC = 0,8858** | **MCC = 0,6018**.

---

## Fase 6 — Interpretabilidade Física (SHAP) e Livro Didático
- **Onde rodar:** PC Local (CPU, ~2 min).
- **Scripts:**
  1. [`src/experiments/gerar_interpretabilidade_shap.py`](../src/experiments/gerar_interpretabilidade_shap.py) $\rightarrow$ gera `results/shap_interpretabilidade_50folds.csv` e as figuras em `docs/figuras/`.
  2. [`src/experiments/gerar_livro_didatico_pdf.py`](../src/experiments/gerar_livro_didatico_pdf.py) $\rightarrow$ gera [`docs/Livro_Didatico_Interpretabilidade_Fisica_2D_Yuri_Machado.pdf`](../docs/Livro_Didatico_Interpretabilidade_Fisica_2D_Yuri_Machado.pdf).
