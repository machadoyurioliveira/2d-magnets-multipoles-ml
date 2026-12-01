# Roadmap de Reprodução 100 % Ponta a Ponta (`fm-afm-ml-2d`)

Este guia está dividido em **duas partes independentes**:
1. **Parte 1 — Projeto de Iniciação Científica (IC):** reproduz integralmente o `.pdf` do Relatório Final de IC (triagem multipolar no C2DB, Hamiltonianos efetivos e campanha DFT no VASP).
2. **Parte 2 — Extensão para Machine Learning, CGCNN e SHAP:** reproduz o pipeline de aprendizado de máquina, descritores GKA/eletrônicos, auditoria dos 255 rótulos `INVERTEU` e modelos finais (`80,19 %` local / `80,26 %` cluster).

---

# Parte 1 — Reprodução do Relatório Final de IC (`.pdf`)

## 1.0 Pré-requisitos da Parte 1
| Requisito | Onde precisa | Para que serve |
| :--- | :--- | :--- |
| **`c2db-2022-11-30.db`** *(solicitar ao projeto C2DB)* | Local | Banco estrutural de partida (15.733 entradas) |
| **Python 3.10+** (`ase`, `numpy`, `pandas`, `matplotlib`) | Local e Cluster | Triagem multipolar, Hamiltonianos, auditoria e bandas |
| **Licença VASP + `potpaw_PBE.54` + VASPKIT + SLURM** | Cluster CPU | Geração de inputs e execução SCF FM/AFM + Bandas |

## 1.1 Triagem Multipolar e Raio de Platô $R_{\max}$ *(Local CPU)*
- **Script:** [`src/ic_screening/triagem_multipolos_plato.py`](../src/ic_screening/triagem_multipolos_plato.py)
- **O que faz:** Lê `c2db-2022-11-30.db`, identifica centros magnéticos, determina $R_{\max}$ pelo platô do octopolo (tolerância `0,005`), separa por paridade (`par` vs. `ímpar`) e divergência local (`diferentes` vs. `iguais` em `tresh = 1e-5`), reproduzindo o funil **15.733 $\rightarrow$ 7.872 $\rightarrow$ 2.413** da Figura 2 do `.pdf`.
- **Saída principal:** `multipolos_mag_diferentes_par_tresh_1e5.txt`.

## 1.2 Construção dos Hamiltonianos Efetivos $f(\mathbf{k})$ *(Local CPU)*
- **Script:** [`src/ic_screening/gera_hamiltonianos_fk.py`](../src/ic_screening/gera_hamiltonianos_fk.py)
- **Necessário:** `multipolos_mag_diferentes_par_tresh_1e5.txt` + pastas com `POSCAR` e `MAGMOM` (ajuste `IC_TXT_PATH`, `IC_POSCARS_DIR` e `IC_HAMILTONIANOS_OUT` via variáveis de ambiente se desejar).
- **Saída:** `hamiltonianos_fk.txt` com os 2.413 Hamiltonianos simbólicos da Equação (1) / Tabela 4 do `.pdf`.

## 1.3 Geração dos Inputs VASP e Execução DFT no Cluster
- **Preparação dos inputs *(Local Linux ou nó de login do Cluster)*:**
  - Scripts: [`src/dft_setup/run_vaspkit_workflow_v3.py`](../src/dft_setup/run_vaspkit_workflow_v3.py) e [`src/dft_setup/run_all.py`](../src/dft_setup/run_all.py)
  - Necessário: biblioteca `potpaw_PBE.54` (ajuste `POT_LIB_ROOT`) e `vaspkit`. Gera `batch_1..batch_5` com `SCF_FM_v2`, `SCF_AFM_v2` (`MAGMOM`, `LDAU`, `KPOINTS`, `POTCAR`) e `BANDS_*`.
- **Execução SCF + Bandas *(Cluster SLURM CPU)*:**
  - Scripts: [`src/dft_setup/submit_vasp_array.slurm`](../src/dft_setup/submit_vasp_array.slurm) e [`src/dft_setup/run_material.sh`](../src/dft_setup/run_material.sh)
  - Consulte [`src/dft_setup/README.md`](../src/dft_setup/README.md) para ajustar fila, módulos, `--mem-per-cpu=4G` e limite de array (`%3`) contra estouro de RAM (OOM).

## 1.4 Auditoria das Tabelas DFT e *Spin Splitting* *(Cluster)*
- **Scripts:**
  1. [`src/dft_audit/generate_summary_table.py`](../src/dft_audit/generate_summary_table.py) $\rightarrow$ compara $E_f$ e estado magnético convergido no `OUTCAR`, gerando `tabela_resumo.txt`, `nao_trocaram.txt`, `trocaram.txt` e `delta_ef_nao_trocaram.txt`.
  2. [`src/dft_audit/generate_summary_table_2.py`](../src/dft_audit/generate_summary_table_2.py) $\rightarrow$ resolve os casos que trocaram de estado no SCF (`trocaram_gs_convergido.txt`).
  3. [`src/dft_audit/extrair_magmom_sem_leakage.py`](../src/dft_audit/extrair_magmom_sem_leakage.py) $\rightarrow$ extrai `MAGMOM_Inicial_Soma_Abs` e `Media_Abs` direto do `INCAR` neutro (`magmom_processado_cluster.csv`).
  4. *(Análise de bandas)* [`src/dft_audit/plot_splitting_batch.py`](../src/dft_audit/plot_splitting_batch.py) e [`src/dft_audit/plot_splitting_summary.py`](../src/dft_audit/plot_splitting_summary.py) $\rightarrow$ gráficos `*_splitting.png`, `splitting_summary.csv` e `splitting_summary.png`.

---

# Parte 2 — Extensão para Machine Learning, CGCNN e SHAP

> **Atalho:** Para apenas rodar ou avaliar os modelos finais sem refazer a Parte 1 nem a engenharia de features, pule direto para a **Etapa 2.3** usando `data/dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv`.

## 2.0 Pré-requisitos da Parte 2
| Requisito | Onde precisa | Para que serve |
| :--- | :--- | :--- |
| **Python 3.10+** (`numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `matplotlib`) | Local e Cluster | Treino tabular, CV 50-folds, SHAP e gráficos |
| **`ase`, `pymatgen`, `matminer`** | Local CPU | Etapas 0–4 de extração de features sem vazamento |
| **PyTorch + CUDA (GPU)** | Cluster GPU | Apenas se for retreinar a CGCNN do zero (Caminho B) |

## 2.1 Construção do Dataset Tabular sem Vazamento *(Local CPU)*
Execute na ordem a partir da raiz `fm-afm-ml-2d/`:
1. **Etapa 0 (`.db` $\rightarrow$ multipolos + `POSCAR_<ID>` + filtro `NM`):** [`src/dataset/extrai_c2db_etapa0.py`](../src/dataset/extrai_c2db_etapa0.py)
   ```bash
   python src/dataset/extrai_c2db_etapa0.py --db "/caminho/para/c2db-2022-11-30.db" --out-csv data/dataset_ml_multipolos_pronto.csv --poscar-dir data/poscars
   ```
2. **Etapa 1 (`POSCAR` $\rightarrow$ `ExchPath_*`, `CoordFP_*`, `Simetria_*`):** [`src/dataset/extrai_descritores_estruturais.py`](../src/dataset/extrai_descritores_estruturais.py)
3. **Etapa 2 (Fórmula $\rightarrow$ `MagpieData_*`):** [`src/dataset/adiciona_element_property.py`](../src/dataset/adiciona_element_property.py) *(manter `n_jobs=1`)*
4. **Etapa 3 (Desacoplamento GKA v1 `GKA_*`):** [`src/gnn/cv50_gka_oficial.py`](../src/gnn/cv50_gka_oficial.py)
5. **Etapa 4 (Física Eletrônica, Oxidação & GKA v2 `ELEC_*`, `OXI_*`, `GKA2_*`):** [`src/gnn/test_fisica_eletronica_gka2.py`](../src/gnn/test_fisica_eletronica_gka2.py)

## 2.2 Auditoria dos 255 Rótulos `INVERTEU` *(Cluster / Local CPU)*
- **Script:** [`src/gnn/final_corrigido_super_ensemble_cgcnn.py`](../src/gnn/final_corrigido_super_ensemble_cgcnn.py)
- **O que faz:** Cruza o dataset da Etapa 4 com `tabela_resumo.txt` (Parte 1.4), corrige os 255 casos `INVERTEU` para o estado real `Convergido` e gera o arquivo oficial `data/dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv` (2.153 materiais × 474 colunas).

## 2.3 Treino e Validação Oficial (50 Folds Aninhados)

### Caminho A — PC Local *(100 % CPU, ~5–10 min)*
```bash
python models/modelo_local_super_ensemble_F1_80.19.py
```
- **Saída:** **F1 = 80,19 % ± 1,54 %** | **ROC-AUC = 0,8849** | **MCC = 0,6002** (`results/modelo_local_super_ensemble_F1_80.19_folds.csv`).

### Caminho B — Cluster SLURM com GPU *(Super-Ensemble + CGCNN Tripla)*
1. **CPU:** preparar grafos `.cif` e `mag_features.json`:
   ```bash
   python src/gnn/prepara_cgcnn_corrigido.py
   ```
2. **GPU (SLURM):** treinar `standard`, `mag` e `mag_pool` (`r0..r9`) com [`src/gnn/train_cv_cgcnn.py`](../src/gnn/train_cv_cgcnn.py) via [`src/gnn/slurm/02_cgcnn_cv_array.slurm`](../src/gnn/slurm/02_cgcnn_cv_array.slurm).
3. **CPU:** executar fusão tardia (`w = 0,20`):
   ```bash
   cd src/gnn
   python ../../models/modelo_cluster_fusao_cgcnn_F1_80.26.py
   ```
- **Saída:** **F1 = 80,26 % ± 1,58 %** | **ROC-AUC = 0,8858** | **MCC = 0,6018**.

## 2.4 Interpretabilidade Física (SHAP) e Livro Didático *(Local CPU)*
1. [`src/experiments/gerar_interpretabilidade_shap.py`](../src/experiments/gerar_interpretabilidade_shap.py) $\rightarrow$ `results/shap_interpretabilidade_50folds.csv` + figuras em `docs/figuras/`.
2. [`src/experiments/gerar_livro_didatico_pdf.py`](../src/experiments/gerar_livro_didatico_pdf.py) $\rightarrow$ [`docs/Livro_Didatico_Interpretabilidade_Fisica_2D_Yuri_Machado.pdf`](../docs/Livro_Didatico_Interpretabilidade_Fisica_2D_Yuri_Machado.pdf).
