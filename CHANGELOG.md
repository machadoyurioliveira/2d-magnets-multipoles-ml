# Changelog

Formato inspirado em [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/). 

## [Não lançado]
### Adicionado
- (2026-12-01) `src/ic_screening/`: Versionados o funil multipolar com platô da IC (`triagem_multipolos_plato.py`) e o gerador de Hamiltonianos efetivos simbólicos $f(\mathbf{k})$ (`gera_hamiltonianos_fk.py`).
- (2026-12-01) `src/dft_setup/` e `src/dft_audit/`: Versionados scripts VASP/SLURM (`run_vaspkit_workflow_v3.py`, `run_all.py`, `run_material.sh`, `submit_vasp_array.slurm`) e análise de bandas/spin splitting (`plot_splitting_batch.py`, `plot_splitting_summary.py`).
- (2026-12-01) `src/dft_audit/`: Versionados `extrair_magmom_sem_leakage.py`, `generate_summary_table.py` e `generate_summary_table_2.py` (auditoria DFT dos rótulos FM/AFM e extração sem vazamento de `|MAGMOM|`).
- (2026-12-01) `src/dataset/extrai_c2db_etapa0.py`: Script unificado da Etapa 0 (`.db` do C2DB $\rightarrow$ filtro não-magnético, raio de platô, tensores multipolares locais, `POSCAR_<ID>` e CSV base compatível com `extrai_descritores_estruturais.py`), validado nos IDs 16, 18 e 26 de `c2db-2022-11-30.db`.
- (2026-11-30) `src/gnn/fusao_50folds_corrigido.py`: Fusão final 50 folds no dataset corrigido (`2.153` mat.) com CGCNN Tripla retreinada (`75,58 %`, `AUC 0,8359`) atingiu **F1 = 80,26 % ± 1,58 %** (+0,53 pp vs. baseline `79,73 %`, $p = 0,00037$, 35/50 vitórias), **ROC-AUC = 0,8858** (pico `0,8860` em `w=0,1`) e **MCC = 0,6018**.
- (2026-11-29) `src/gnn/final_corrigido_super_ensemble_cgcnn.py` e `docs/09_economia_computacional.md`: Dataset oficial corrigido salvo (`2.153` materiais). Em 50 folds: Baseline `79,73 %` (`AUC 0,8778`), `XGB + GKA1 + 8 Campeãs` = **80,23 % ± 1,60 %** (`AUC 0,8805`, `MCC 0,6010`, $p = 0,00311$), `Super-Ensemble` = **80,19 % ± 1,54 %** (`AUC 0,8849`, 32/50 vitórias, $p = 0,00298$). Documentada economia de **4.415 h** (triagem multipolar) + **~252 h** (auditoria sem recálculo) + **~13×–14,5×** com ML pré-DFT.
- (2026-11-29) `src/gnn/teste_rotulos_corrigidos_inverteu.py`: Correção dos 255 rótulos `INVERTEU` para o estado real `Convergido` de `tabela_resumo.txt` elevou o F1 nos **2.153 materiais completos** (50 folds) de 76,35 % para **80,23 % ± 1,60 %** (+3,88 pp, $t = +16,800, p < 10^{-5}$, 49/50 vitórias) e ROC-AUC de 0,8491 para **0,8805**.
- (2026-11-29) `src/gnn/benchmark_regime_nao_degenerado.py`: Benchmark 50 folds no regime $|\Delta E_f| \ge 2\text{ meV/at}$ (1.380 mat.) atingiu **80,41 % ± 2,04 %** (AUC 0,8841) e em `OK & |\Delta E_f| \ge 2` (1.337 mat.) atingiu **80,84 % ± 2,25 %** (AUC **0,8913**).
- (2026-11-29) `src/gnn/fusao_50folds_late.py`: Fusão tardia 50 folds (`r0..r9`) XGBoost GKA + CGCNN Tripla (`standard+mag+mag_pool`) atingiu **F1 = 76,67 % ± 2,08 %** (+0,97 pp vs. baseline 75,71 %, $p = 0,00013$, 37/50 vitórias) e **ROC-AUC = 0,8532** (pico 0,8537 em `w=0,2`). Contribuição líquida da CGCNN sobre o mesmo tabular: +0,14 pp F1 ($p = 0,279$) e +0,0018 AUC ($p = 0,00451$).
- (2026-11-29) `src/gnn/opcao_b_subconjunto_limpo.py`: Opção B concluída. Completo 76,33 % | treino completo→teste limpo 76,30 % | treino limpo→teste limpo 78,10 % (AUC 0,866; +1,81 pp, p<1e-5). Oficial segue sendo o completo.
- (2026-11-29) `src/gnn/stage2_colapso_xgb.py`: Opção A concluída, sem ganho de F1 (76,33→76,38 %, p=0,76; estágio 1 AUC 0,850; colapso+pesos AUC +0,0033, p=0,004). Auditoria: 255 rótulos `INVERTEU` = config. de entrada; Super-Ensemble 76,57 %. **Pendente: Opção B (subconjunto limpo, a pedido do usuário).**
- **Validação Oficial 5×10 (50 folds, CV aninhada sem viés) do Desacoplamento Físico GKA (`cv50_gka_oficial.py`)**: superou significativamente o baseline original de 50 folds (`76,12 % ± 1,95 %`, AUC `0,8443`, MCC `0,5203`), atingindo **F1 = 76,56 % ± 1,97 %** ($t = +2,504, p = 0,01565$, 35/50 vitórias) no `XGB_GKA` e **F1 = 76,64 % ± 2,07 %** ($t = +3,938, p = 0,00026$, 36/50 vitórias, **ROC-AUC = 0,8515** com $p < 10^{-5}$, **MCC = 0,5307**) no Ensemble Físico.
- Desacoplamento Físico GKA (`GKA_*`, 32 descritores separando Metal Magnético vs. Ligante + geometria 3D estendida dos CIFs): elevou a cobertura de ângulos de superexchange M–X–M de 57,8 % para 86,3 %, subindo o F1 em CV aninhada (10 folds `r0, r1`) de 76,74 % para **77,46 % ± 1,72 %** (8/10 vitórias) e o ROC-AUC da fusão com o CGCNN Triplo para **0,8565** ($p = 0,0003$).
- `MagneticPoolCGCNN` (`--feature-mode mag_pool`): Dual Pooling separando centros magnéticos de ligantes; ensemble triplo do CGCNN (`standard + mag + mag_pool`) atingiu **72,54 % ± 2,43 %** (ROC-AUC = 0,8104) usando apenas os `.cif`.
### Corrigido
- Ambiente GPU na Carbono (`gn01`, NVIDIA A30): instalado `torch-2.6.0+cu124` compatível com o driver CUDA 12.6.
- `src/gnn/fusao_xgboost_cgcnn.py`: substituído `shap.TreeExplainer` pelo cálculo nativo de TreeSHAP em C++ do próprio XGBoost (`booster.predict(xgb.DMatrix(X), pred_contribs=True)`), corrigindo o bug `ValueError: could not convert string to float: '[5.377468E-1]'` do `XGBoost >= 2.0` e acelerando a seleção de features por fold em ~5x.
### Adicionado
- Resultados parciais do CGCNN na Carbono (`r0` e `r1`, 10 folds): `CGCNN standard` = 70,82 % ± 1,77 %; `CGCNN mag` = 71,11 % ± 2,68 % (com picos de F1 = 75,39 % e ROC-AUC = 0,824 só com estrutura + flag magnético, superando o XGBoost estrutural top-30 de 70,4 %).
- `AGENTS.md` na raiz do workspace para memória compacta (~400 tokens) e protocolo de atualização incremental automática sem desperdício de contexto.
- `src/gnn/train_cv_cgcnn.py`: treinador CV pareado para o CGCNN com suporte a modo dual (`standard` vs. `mag`), cache de grafos em RAM, PyTorch forward hook na penúltima camada e geração de embeddings Out-of-Fold (`oof_rep_r*.csv`).
- `src/gnn/fusao_xgboost_cgcnn.py`: fusão sem vazamento dos embeddings OOF do CGCNN com as features tabulares no XGBoost (CV aninhada SHAP e stacking top-50 + top-10 GNN) com teste *t* pareado.
- `src/gnn/slurm/{01_prep_inputs,02_cgcnn_cv_array,03_fusao_eval}.slurm`: scripts configurados para o cluster Carbono (UFABC), usando `miniconda3/22.11.1-gcc-12.2.0-qnqpe5k`, fila CPU `grafeno` e fila GPU `metano` (`gpu:a30`).
- `src/gnn/prepara_inputs_cgcnn.py`: atualizado para gerar também `mag_features.json` (4 features magnéticas por sítio atômico) além dos `.cif`, `id_prop.csv` e `cv_folds.csv`.
- `src/model/relatorio_metricas.py`: F1 (ponderado, macro, por classe), AUC, MCC, acurácia balanceada, matriz de confusão e probabilidades fora-da-amostra.
- `docs/07_relatorio_atual.md`, `docs/08_handoff_cluster.md` e ADRs 017–018 em `docs/04_decisoes_de_engenharia.md`.
### Planejado
- CGCNN (grafo de cristal) no cluster Carbono e fusão de embeddings com o XGBoost (ver `docs/06_roadmap.md`).
- Validação com `GroupKFold` (por elemento magnético / protótipo) para testar generalização.
- Versionar os scripts de montante do pipeline (multipolos, filtros, inputs VASP, SLURM, ΔEf).

## [0.5.0] — 2026-11
### Adicionado
- Estrutura de repositório, documentação e `validar_dataset.py`.
- Caminhos configuráveis via `FMAFM_DATA_DIR` / `FMAFM_DATASET` (antes eram caminhos fixos de Windows/Fedora).
- Guarda contra células convertidas em data (artefato do Excel) em `modelo_final.py`.
### Corrigido
- `.xlsx` corrompia números (datas, valores ~1e16): o fluxo oficial passa a ser somente CSV (`sep=';'`).
- LIME não interrompe mais o script quando o discretizador falha (incompatibilidade com `scipy`).

## [0.4.0] — 2026-09
### Adicionado
- Descritores composicionais Magpie (matminer `ElementProperty`), ≈132 colunas a partir da fórmula química.
- Seleção de features por SHAP validada com CV aninhada; platô entre 50 e 300 features; K = 50 adotado.
- Re-otimização de hiperparâmetros (Optuna, 100 trials) para o conjunto final.
### Resultado
- F1 ponderado ≈ 75,6 % (CV aninhada); 76,7 % ± 1,8 % (CV 5×10 com lista de features pré-fixada, levemente otimista).

## [0.3.0] — 2026-09
### Adicionado
- Descritores estruturais a partir do `POSCAR`: `ExchPath_*` (heurística própria M–X–M), `CoordFP_*` (CrystalNNFingerprint), `Simetria_*`.
- `collect_poscars.sh` para reunir 1 POSCAR por sistema no cluster (2430 sistemas, 2410 POSCARs, 20 IDs duplicados entre batches, 0 divergências FM/AFM).
### Resultado
- F1 (CV 5×10) 68,9 % → 70,0 % (p = 0,0008); com top-30 e CV aninhada, 70,4 %.
### Corrigido
- Paralelismo aninhado (`n_jobs=-1` no `cross_val_score` + XGBoost) gerava NaN silencioso no Windows.
- Merge por `ID` entre `int64` e `object`.

## [0.2.0] — 2026-09
### Alterado
- Métrica oficial passa de **split único 80/20** para **CV estratificada repetida 5×10**. O modelo "campeão" de 73,55 % rende 68,9 % sob CV.
### Adicionado
- Baseline `DummyClassifier`, teste t pareado entre configurações.

## [0.1.0] — histórico
- XGBoost + features cruzadas de multipolos/MAGMOM, hiperparâmetros do Optuna, SHAP e LIME; F1 = 73,55 % em split único.
- Estratégias testadas e descartadas (split único): RFE via SHAP (73,08 %), stacking XGB+RF+ET (72,30 %), SMOTETomek (71,27 %), sample weighting (71,15 %), ajuste de limiar p = 0,37 (66,31 %).
