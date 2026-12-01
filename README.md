# `fm-afm-ml-2d` — Classificação FM vs. AFM em Materiais 2D (Zero DFT na Inferência)

Pipeline de Aprendizado de Máquina para classificar o estado fundamental magnético colinear (`0` = **FM**, `1` = **AFM**) em materiais bidimensionais do **C2DB**, usando exclusivamente estrutura cristalina (`POSCAR`/`.cif`), composição química e `|MAGMOM|` inicial.

---

## 1. Modelos Prontos (com F1-Score no Nome)

| Ambiente | Arquivo | F1 Ponderado (50 folds) | ROC-AUC | MCC |
| :--- | :--- | :---: | :---: | :---: |
| **PC Local (CPU)** | [`models/modelo_local_super_ensemble_F1_80.19.py`](models/modelo_local_super_ensemble_F1_80.19.py) | **80,19 % ± 1,54 %** | 0,8849 | 0,6002 |
| **Cluster SLURM (GPU + CPU)** | [`models/modelo_cluster_fusao_cgcnn_F1_80.26.py`](models/modelo_cluster_fusao_cgcnn_F1_80.26.py) | **80,26 % ± 1,58 %** | 0,8858 | 0,6018 |

### 1.1 Como rodar no PC Local (apenas Dataset CSV + `.py`)
Requisitos mínimos em Python 3.10+: `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`.

1. Garanta que o dataset oficial corrigido está em:
   `data/dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv`
2. Execute na raiz `fm-afm-ml-2d/`:
   ```bash
   python models/modelo_local_super_ensemble_F1_80.19.py
   ```
   - Roda 100 % em CPU (~5–10 min), executa os 50 folds (`RepeatedStratifiedKFold(5, 10, random_state=42)`) do **Super-Ensemble** (`XGB_Orig + XGB_GKA1 + XGB_Camp + HistGBM + ExtraTrees`) e salva os resultados por fold em `results/modelo_local_super_ensemble_F1_80.19_folds.csv`.

### 1.2 Como rodar em qualquer Cluster com SLURM (Super-Ensemble + CGCNN Tripla)
Pré-requisitos no cluster (ajuste `/home/<user>/` nos scripts em `src/gnn/` e `src/gnn/slurm/*.slurm` conforme o seu usuário e nome da fila GPU):
- Ambiente Conda `cgcnn` ativo (`conda activate cgcnn`) com PyTorch + CUDA + `pymatgen`
- Dataset em `/home/<user>/dados/dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv`
- `cv_folds.csv` em `/home/<user>/cgcnn_root/cv_folds.csv`
- Predições Out-of-Fold da CGCNN em `/home/<user>/cgcnn_results_corrigido/{standard,mag,mag_pool}/oof_rep_r0..r9.csv`

```bash
conda activate cgcnn
cd /home/<user>/fm-afm-ml-2d/src/gnn
python ../../models/modelo_cluster_fusao_cgcnn_F1_80.26.py
```

*(Para retreinar a CGCNN do zero via SLURM em GPU: rode `python prepara_cgcnn_corrigido.py`, ajuste `#SBATCH --partition=<sua_fila_gpu>` nos arquivos `src/gnn/slurm/*.slurm` e submeta com `sbatch src/gnn/slurm/02_cgcnn_cv_array.slurm` nos modos `standard`, `mag` e `mag_pool` para `r0..r9`.)*

---

## 2. Como Generalizar para um Novo Conjunto de Materiais

Se você gerar um novo CSV com as mesmas colunas de entrada (sem precisar de `Target_GS` para novos materiais desconhecidos):
1. Treine os 5 modelos do Super-Ensemble usando 100 % das 2.153 linhas de `data/dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv` (aplicando `engenharia_features(df)` de `src/gnn/fusao_xgboost_cgcnn.py` e as top features selecionadas por `selecionar_top_k_fast`).
2. Aplique `engenharia_features(df_novo)` no novo CSV e combine as probabilidades previstas com os mesmos pesos do Super-Ensemble:
   `p_afm = 0.25*p_orig + 0.30*p_gka1 + 0.25*p_camp + 0.10*p_hgb + 0.10*p_et`
   (`p_afm >= 0.5` $\rightarrow$ **AFM**, caso contrário **FM**).

---

## 3. Passo a Passo Completo: Do `.db` (C2DB) até o Modelo Final

> **Aviso importante:** O arquivo bruto `.db` do C2DB (`c2db-2022-11-30.db`) **não** está incluído neste repositório. Caso queira reproduzir o passo a passo 100 % do zero a partir da Etapa 0, é necessário obter/solicitar o `.db` diretamente junto ao projeto oficial do **C2DB** (Computational 2D Materials Database). Para apenas treinar ou avaliar os modelos finais (Seção 1), utilize diretamente o dataset CSV oficial já processado.

Para reproduzir todo o pipeline desde a origem (Relatório de IC) até o dataset final em um ambiente limpo, execute as etapas na ordem abaixo a partir da raiz `fm-afm-ml-2d/`:

### Etapa 0 — Extração do `.db` + Multipolos Elétricos
- Script: [`src/dataset/extrai_c2db_etapa0.py`](src/dataset/extrai_c2db_etapa0.py)
- Conecta ao banco ASE SQLite do C2DB, filtra sistemas não-magnéticos (`NM`/`N/A` com `MagMom == 0`), calcula o raio de platô por centro magnético, extrai os tensores de Dipolo/Quadrupolo/Octopolo + `MAGMOM_Inicial_*`, exporta `POSCAR_<ID>` e gera o CSV base:
  ```bash
  python src/dataset/extrai_c2db_etapa0.py --db "/caminho/para/c2db-2022-11-30.db" --out-csv data/dataset_ml_multipolos_pronto.csv --poscar-dir data/poscars
  ```

### Etapa 1 — Descritores Estruturais do `POSCAR`
- Script: [`src/dataset/extrai_descritores_estruturais.py`](src/dataset/extrai_descritores_estruturais.py)
- Lê `data/dataset_ml_multipolos_pronto.csv` e `data/poscars/POSCAR_<ID>`, adicionando `ExchPath_*` (pontes M–X–M até 4,0 Å), `CoordFP_*` (CrystalNN) e `Simetria_*`:
  ```bash
  python src/dataset/extrai_descritores_estruturais.py
  ```

### Etapa 2 — Composição Química Magpie
- Script: [`src/dataset/adiciona_element_property.py`](src/dataset/adiciona_element_property.py)
- Adiciona os descritores `MagpieData_*` via `matminer` (`ElementProperty`, com `n_jobs=1`):
  ```bash
  python src/dataset/adiciona_element_property.py
  ```

### Etapa 3 — Desacoplamento Físico GKA v1 (`GKA_*`)
- Script: [`src/gnn/cv50_gka_oficial.py`](src/gnn/cv50_gka_oficial.py)
- Separa Metal Magnético vs. Ligante nos `.cif`/`POSCAR`s e calcula distâncias $M\text{–}M$ até 6,5 Å (`GKA_d_MM_*`), $M\text{–}X$ (`GKA_d_MX_*`), $\Delta\chi_{MX}$ (`GKA_delta_chi_MX`) e ângulos M–X–M estendidos:
  ```bash
  python src/gnn/cv50_gka_oficial.py
  ```

### Etapa 4 — Física Eletrônica, Oxidação & GKA v2 (`ELEC_*`, `OXI_*`, `GKA2_*`)
- Script: [`src/gnn/test_fisica_eletronica_gka2.py`](src/gnn/test_fisica_eletronica_gka2.py)
- Calcula `ELEC_Zval_por_atomo`, `OXI_spin_hund_ion_M`, `GKA2_ratio_d2_d1_MM`, `GKA2_espessura_z_MX`, etc., gerando `dataset_ml_multipolos_estrut_comp_gka_v2.csv`:
  ```bash
  python src/gnn/test_fisica_eletronica_gka2.py
  ```

### Etapa 5 — Auditoria dos Rótulos DFT + Treino Final
- Setup e execução DFT no cluster SLURM (VASP + ajuste de RAM/OOM por cluster): [`src/dft_setup/README.md`](src/dft_setup/README.md), [`submit_vasp_array.slurm`](src/dft_setup/submit_vasp_array.slurm) e [`run_material.sh`](src/dft_setup/run_material.sh).
- Origem dos rótulos DFT e `|MAGMOM|` inicial (a partir dos cálculos VASP): [`src/dft_audit/generate_summary_table.py`](src/dft_audit/generate_summary_table.py), [`src/dft_audit/generate_summary_table_2.py`](src/dft_audit/generate_summary_table_2.py) e [`src/dft_audit/extrair_magmom_sem_leakage.py`](src/dft_audit/extrair_magmom_sem_leakage.py).
- Script de consolidação: [`src/gnn/final_corrigido_super_ensemble_cgcnn.py`](src/gnn/final_corrigido_super_ensemble_cgcnn.py)
- Cruza com `tabela_resumo.txt` para corrigir os 255 casos `INVERTEU` para `Convergido`, gerando `data/dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv`.
- Em seguida, rode o modelo desejado (Etapa 1.1 no PC local ou Etapa 1.2 no Cluster SLURM).

---

## 4. Documentação e Interpretabilidade
- **Relatório Final de Iniciação Científica (IC):** [`docs/Relatorio_Final_IC_Yuri_Machado.pdf`](docs/Relatorio_Final_IC_Yuri_Machado.pdf)
- **Scripts da Triagem Multipolar & Hamiltonianos Efetivos da IC:** [`src/ic_screening/triagem_multipolos_plato.py`](src/ic_screening/triagem_multipolos_plato.py) e [`src/ic_screening/gera_hamiltonianos_fk.py`](src/ic_screening/gera_hamiltonianos_fk.py)
- **Roadmap de Reprodução 100 % (Local vs. Cluster):** [`docs/10_roadmap_reproducao_100.md`](docs/10_roadmap_reproducao_100.md)
- **Nomenclatura, Rótulos e Convenções:** [`docs/11_nomenclatura_e_rotulos.md`](docs/11_nomenclatura_e_rotulos.md)
- **Livro Didático (SHAP Top-20 + Modelos):** [`docs/Interpretabilidade_SHAP.pdf`](docs/Interpretabilidade_SHAP.pdf)
- **Economia Computacional DFT:** [`docs/09_economia_computacional.md`](docs/09_economia_computacional.md)
- **Script SHAP OOF 50 folds:** [`src/experiments/gerar_interpretabilidade_shap.py`](src/experiments/gerar_interpretabilidade_shap.py)
