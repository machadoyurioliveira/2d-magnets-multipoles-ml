# Nomenclatura, Rótulos e Convenções do Projeto (`fm-afm-ml-2d`)

Guia de referência rápida para todos os rótulos, códigos de auditoria DFT, nomes de pastas, prefixos de features e siglas de modelagem criados ao longo do projeto.

---

## 1. Rótulos de Estado Magnético (`GS` e `Target_GS`)

| Rótulo | Valor (`Target_GS`) | Critério Físico (`M_THRESHOLD = 0,20 μ_B`) |
| :--- | :---: | :--- |
| **`FM`** (Ferromagnético) | `0` | Todos os centros magnéticos acima do limiar têm o **mesmo sinal** (`pos > 0, neg == 0` ou `neg > 0, pos == 0`). |
| **`AFM`** (Antiferromagnético) | `1` | Centros magnéticos com sinais **opostos e balanceados** (`pos > 0, neg > 0` e `|pos - neg| <= 1`). |
| **`NM`** (Não-Magnético) | *(filtrado)* | Nenhum centro magnético com `|m| > 0,20 μ_B` (no `.db`, `magstate in {'NM','N/A'}` com `|magmom| < 1e-5`). |
| **`MIXED`** (Misto / Ferrimagnético) | *(alerta)* | Sinais opostos desbalanceados (`|pos - neg| > 1`). |

---

## 2. Códigos de Auditoria DFT (`tabela_resumo.txt` e `src/dft_audit/`)

Gerados por [`generate_summary_table.py`](../src/dft_audit/generate_summary_table.py) e [`generate_summary_table_2.py`](../src/dft_audit/generate_summary_table_2.py):

| Código / Arquivo | Significado |
| :--- | :--- |
| **`OK`** | O estado magnético convergido no `OUTCAR` coincide com a configuração inicial de menor $E_f$ (`FM->FM` ou `AFM->AFM`). |
| **`⚠ INVERTEU (GS->Convergido)`** | O SCF iniciado em uma configuração relaxou para a oposta (ex.: `AFM->FM`). Na Etapa 5, os **255 casos** foram corrigidos para o estado real `Convergido`. |
| **`⚠ COLAPSO_NM`** | O cálculo magnético perdeu magnetização e convergiu para `NM`. |
| **`⚠ MIXED`** | O cálculo convergiu para estado misto desbalanceado. |
| **`MISSING` / `FAILED` / `SEM_DADOS` / `INDETERMINADO`** | Ausência de `OUTCAR`/`POSCAR`, falha na leitura de `magnetization (x)` ou nenhum estado magnético válido convergido. |
| **`nao_trocaram.txt` / `delta_ef_nao_trocaram.txt`** | Subconjunto em que `FM->FM` ou `AFM->AFM` convergiu como esperado (com $\Delta E_f = E_f(\text{AFM}) - E_f(\text{FM})$ em meV/átomo). |
| **`trocaram.txt` / `trocaram_gs_convergido.txt`** | Subconjunto em que a configuração inicial não convergiu no estado esperado, resolvido pelo estado convergido de menor $E_f$ (`best_input`, `ef_best`). |

---

## 3. Estrutura de Pastas e Lotes DFT (`batches_dft/`)

Organizada por [`run_vaspkit_workflow_v3.py`](../src/dft_setup/run_vaspkit_workflow_v3.py):

| Nomenclatura | Significado |
| :--- | :--- |
| **`ID_<id>_<formula>`** | Pasta individual de cada material (ex.: `ID_1892_CrCl`). |
| **`batch_1` … `batch_5`** | Divisão por tamanho de célula: `batch_1` ($\le 4$ átomos), `batch_2` ($\le 6$), `batch_3` ($\le 12$), `batch_4` ($\le 20$), `batch_5` ($> 20$). |
| **`batch_3_307` / `batch_3_faltantes`** | Lotes de reexecução após ajustes de memória (OOM) ou pendentes. |
| **`batch_top10` (`top5_ef` / `top5_mag`)** | Seleção dos Top-5 por estabilidade ($E_f$) e Top-5 por momento/splitting para cálculos de bandas (`plot_splitting_batch.py`). |
| **`SCF_FM_v2` / `SCF_AFM_v2`** | Pastas dos cálculos VASP SCF colineares FM e AFM. |
| **`BANDS_FM_v2` / `BANDS_AFM_v2`** | Pastas do cálculo não-autoconsistente de estrutura de bandas (`CHGCAR`/`WAVECAR` copiados do `SCF_*` vencedor). |

---

## 4. Prefixos das Features Tabulares (Etapas 0–4)

Detalhes completos das colunas em [`03_dicionario_de_dados.md`](03_dicionario_de_dados.md).

| Prefixo / Bloco | Etapa | Significado Físico |
| :--- | :---: | :--- |
| **`Dipolo_*`, `Quadrupolo_*`, `Octopolo_*`, `*_Mag`** | 0 | Tensores multipolares elétricos locais (cargas formais sobre centros magnéticos até o raio de platô) e suas normas L2/Frobenius. |
| **`MAGMOM_Inicial_Soma_Abs`, `*_Media_Abs`** | 0 | Soma e média dos valores **absolutos** de `MAGMOM` inicial (sem sinal AFM, zero vazamento). |
| **`ExchPath_*`** | 1 | Caminhos de superexchange M–X–M até 4,0 Å via `CrystalNN` (`Angulo_Max`, `Dist_MM_Min`, `NumPares`, etc.). |
| **`CoordFP_*`** | 1 | Impressões digitais de geometria de coordenação local (`CrystalNNFingerprint`). |
| **`Simetria_*`** | 1 | Descritores globais de simetria cristalina (`GlobalSymmetryFeatures`). |
| **`MagpieData_*`** | 2 | Estatísticas composicionais dos elementos químicos (`ElementProperty` / Magpie). |
| **`GKA_*`** | 3 | Desacoplamento físico **Goodenough–Kanamori–Anderson v1**: separa Metal Magnético ($M$) vs. Ligante ($X$) até 6,5 Å + ângulos M–X–M estendidos. |
| **`ELEC_*`, `OXI_*`, `GKA2_*`** | 4 | Física eletrônica ($Z_{\text{val}}$ por átomo, paridade), estado de oxidação / spin de Hund (`OXI_spin_hund_ion_M`) e razões geométricas GKA v2 (`GKA2_ratio_d2_d1_MM`). |
| **`Razao_*`, `Densidade_*`, `Anisotropia_Relativa_Quad`** | Treino | Features cruzadas geradas em tempo de treino por `engenharia_features(df)` (multipolos $\times$ `MAGMOM_Inicial_*`). |

---

## 5. Nomenclatura de Modelagem, CV e CGCNN

| Termo | Significado |
| :--- | :--- |
| **`r0` … `r9`** | As 10 repetições do protocolo `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)` (total = **50 folds**). |
| **`OOF` (*Out-of-Fold*)** | Predições ou embeddings gerados estritamente no fold de validação (nunca vistos no treino). |
| **`standard`** | CGCNN com 92 features atômicas padrão por nó. |
| **`mag`** | CGCNN com 96 features atômicas (92 padrão + 4 flags magnéticos por sítio via `mag_features.json`). |
| **`mag_pool`** | `MagneticPoolCGCNN`: Dual Pooling que agrega separadamente centros magnéticos e ligantes. |
| **`Super-Ensemble`** | Combinação ponderada tabular: `0.25*XGB_Orig + 0.30*XGB_GKA1 + 0.25*XGB_Camp + 0.10*HistGBM + 0.10*ExtraTrees`. |
| **`Fusão Tardia (w=0.20)`** | Combinação final no cluster: `0.80 * p_SuperEnsemble + 0.20 * p_CGCNN_Tripla`. |
