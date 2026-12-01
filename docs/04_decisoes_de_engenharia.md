# 04 — Decisões de engenharia

Registro no formato **ADR** (*Architecture Decision Record*): contexto → decisão → consequências. Cada decisão cita a evidência que a sustenta. Novas decisões entram no fim; decisões superadas são marcadas, não apagadas.

| # | Decisão | Status |
|---|---|---|
| 001 | Métrica oficial = CV estratificada repetida 5×10 (não split único) | Aceita |
| 002 | F1 ponderado como métrica principal | Aceita |
| 003 | Sem balanceamento sintético, pesos de amostra ou ajuste de limiar | Aceita |
| 004 | XGBoost com `NaN` nativo (sem imputação) | Aceita |
| 005 | Features estruturais vêm do POSCAR (geometria única FM/AFM) | Aceita |
| 006 | `ExchPath_*` como heurística própria sobre o `CrystalNN` | Aceita (com limitações) |
| 007 | `CrystalNNFingerprint` ("ops") agregado por 4 estatísticas | Aceita |
| 008 | Composição via Magpie na fórmula inteira | Aceita (com limitações) |
| 009 | Seleção de features por SHAP, validada por CV aninhada; K = 50 | Aceita |
| 010 | Hiperparâmetros fixos (Optuna); re-tuning só com ganho comprovado | Aceita |
| 011 | `n_jobs=1` dentro de CV / matminer | Aceita |
| 012 | `ID` como texto em merges | Aceita |
| 013 | Datasets só em CSV (`;`), nunca Excel | Aceita |
| 014 | LIME opcional e tolerante a falha; SHAP é a explicação principal | Aceita |
| 015 | Coleta de POSCARs: 1 por sistema, primeiro encontrado vence | Aceita |
| 016 | Definição do estado fundamental por energia de formação | Aceita (ΔEf pendente) |
| 017 | Fusão CGCNN + XGBoost via embeddings estritamente Out-of-Fold (OOF) | Aceita |
| 018 | CGCNN em modo dual (`standard` vs. `mag` com features magnéticas no nó) | Aceita |

---

## ADR-001 — Métrica oficial: CV 5×10, não split único

**Contexto.** O modelo inicial reportava F1 = 73,55 % em um único split 80/20 (`random_state=42`). Com ~430 amostras de teste, diferenças de 1–2 pontos entre estratégias (73,04 % vs. 73,55 % vs. 73,08 %) estão dentro do ruído de amostragem.

**Decisão.** A métrica oficial é o F1 ponderado médio ± desvio padrão de uma **validação cruzada estratificada 5-fold × 10 repetições** (50 estimativas). O split único só é usado para gerar gráficos (matriz de confusão, SHAP, LIME).

**Evidência.** O mesmo modelo "campeão" rende **68,9 ± 2,1 %** em CV: o 73,55 % era um split favorável. Comparações entre configurações usam **teste t pareado** sobre os 50 folds.

**Consequências.** Números menores, porém honestos. Todo resultado novo precisa de desvio padrão; "melhor fold" não é resultado.

## ADR-002 — F1 ponderado

**Contexto.** Classes quase balanceadas (46 % FM / 54 % AFM).

**Decisão.** F1 **ponderado** como métrica principal; o `classification_report` por classe acompanha o split de visualização.

**Consequências.** Não há ênfase especial em AFM. Se o objetivo mudar (ex.: não perder AFM em triagem), reavaliar com F1 da classe AFM ou recall.

## ADR-003 — Sem SMOTE, pesos de amostra ou ajuste de limiar

**Contexto.** Testadas no estágio inicial (split único): SMOTETomek (71,27 %), *sample weighting* (71,15 %), ajuste de limiar p = 0,37 (66,31 %) — todas abaixo do baseline (73,04 %).

**Decisão.** Não usar. SMOTETomek cria "materiais sintéticos" sem sentido físico; pesos e limiar distorcem a fronteira de decisão.

**Consequências.** Com classes já quase balanceadas, não há ganho esperado; evita-se ruído físico artificial.

## ADR-004 — `NaN` nativo no XGBoost

**Contexto.** Cerca de 42 % das amostras não têm caminho de exchange identificado (`ExchPath_*` = `NaN`), e ≈ 6 % têm `NaN` em `CoordFP_*`.

**Decisão.** Não imputar; o XGBoost aprende o melhor ramo para valores ausentes.

**Consequências.** A ausência pode carregar sinal (ex.: células com um único centro magnético). Excluem-se do LIME (que não aceita `NaN`). Alternativa a testar: indicador explícito `ExchPath_Ausente`.

## ADR-005 — Features estruturais do POSCAR (sem vazamento)

**Contexto.** O rótulo vem do DFT; descritores que usem resultados do SCF (momentos finais, energias) vazariam a resposta.

**Decisão.** Estrutura vem **somente do POSCAR**. Verificou-se que o POSCAR é **idêntico** em `SCF_FM_v2` e `SCF_AFM_v2` para os 2.430 sistemas (0 divergências).

**Consequências.** As features são independentes do rótulo por construção. O MAGMOM é o *inicial*, em valor absoluto (ver dicionário).

## ADR-006 — `ExchPath_*`: heurística própria sobre o `CrystalNN`

**Contexto.** O matminer não tem featurizer pronto para "ângulo M–X–M entre centros magnéticos que compartilham ligante". As regras GKA tornam esse ângulo central.

**Decisão.** Implementar: (1) vizinhos de cada sítio via `CrystalNN`; (2) para cada par M–M a ≤ 4,0 Å, a **interseção** das vizinhanças não magnéticas define as pontes; (3) ângulo com `Structure.get_angle`; (4) agregação (média, mín., máx., desvio, nº de pares).

**Evidência.** `ExchPath_Angulo_Max` é a feature nº 1 no SHAP em todas as execuções.

**Consequências / limitações.**
- É uma aproximação nossa, **não** um método padrão citável; descrever como tal na metodologia.
- Sem estados de oxidação, o `CrystalNN` usa raios covalentes (daí os *warnings*); pode errar a vizinhança em casos incomuns. Melhoria possível: `BVAnalyzer`.
- Raio de corte de 4,0 Å é arbitrário (não otimizado).
- ≈ 42 % das amostras ficam sem par (ver ADR-004).

## ADR-007 — `CrystalNNFingerprint` ("ops") agregado

**Decisão.** Usar o preset `"ops"` por sítio magnético e agregar manualmente (média, desvio, mín., máx.) em vez de `SiteStatsFingerprint`, para controlar quais sítios entram (só os magnéticos).

**Consequências.** 244 colunas, muitas redundantes; resolvido por seleção de features (ADR-009).

## ADR-008 — Composição via Magpie

**Contexto.** Após as features estruturais o F1 ficou em ~70 %; o ganho foi pequeno apesar de fisicamente motivado.

**Decisão.** Adicionar Magpie (`ElementProperty`) calculado só da **fórmula** (barato, sem POSCAR).

**Evidência.** Maior ganho do projeto: ≈ 70,4 % → ≈ 75,6 % (CV aninhada).

**Consequências / limitações.**
- Propriedades de **elementos puros** agregadas pela fórmula inteira (inclui ligantes) — diluem o sinal do metal magnético. Alternativa não testada: Magpie só dos elementos magnéticos.
- Há risco de o modelo usar "identidade química" como atalho; ver ameaças à validade (GroupKFold pendente).

## ADR-009 — Seleção de features por SHAP + CV aninhada; K = 50

**Contexto.** 356 features (e mais ≈132 com Magpie) para ~1.700 amostras de treino por fold elevam a variância.

**Decisão.** Ranquear por |SHAP| médio e manter as K mais importantes. Para evitar viés, a **CV aninhada** recalcula o ranking **dentro de cada fold de treino**.

**Evidência.** Com estrutura: pico em K = 30 (70,4 %). Com composição: platô em K = 50–300 (75,2–75,6 %); K = 50 e K = 100 empatam dentro do desvio.

**Decisão final.** K = 50 (menor custo, mesma performance).

**Consequências.** A lista final de 50 features foi escolhida em 80 % dos dados que depois entram nos folds da CV 5×10 de `modelo_final.py` → número levemente otimista (ver README, nota ¹). Para reportar sem viés, usar a CV aninhada.

## ADR-010 — Hiperparâmetros fixos; re-tuning só se pagar

**Decisão.** Optuna (100 trials, CV 5×3 no treino, holdout de 20 % intocado). Hiperparâmetros vencedores (trial 41) ficam fixos em `modelo_final.py`.

**Evidência.** Re-tuning no conjunto estrutural: 70,07 % vs. 70,39 % (sem ganho). No conjunto com composição: 75,83 % na busca interna vs. ≈ 75,6 % na CV aninhada (ganho marginal).

**Consequências.** Esforço adicional de otimização rende pouco; o teto atual é de informação (features), não de hiperparâmetro.

## ADR-011 — `n_jobs=1` dentro de CV e no matminer

**Contexto.** (a) `cross_val_score(n_jobs=-1)` com `XGBClassifier(n_jobs=-1)` produziu **NaN em todos os folds** no Windows (paralelismo aninhado; `error_score` padrão converte a exceção em NaN silencioso). (b) `featurize_dataframe` do matminer abriu processos *spawn* que reimportam scipy/pymatgen e estouraram memória.

**Decisão.** XGBoost com `n_jobs=1` dentro de CV (paraleliza-se nos folds); matminer com `featurizer.set_n_jobs(1)`.

**Consequências.** Um pouco mais lento por fold, estável. Sempre inspecionar a saída da CV: `nan` é bug, não resultado.

## ADR-012 — `ID` como texto em merges

**Contexto.** O CSV de multipolos tinha `ID` inteiro; o ID extraído do nome do arquivo (`POSCAR_<id>`) é texto → `ValueError` no `merge`.

**Decisão.** Converter ambos para `str` antes do merge. Após o merge pode haver `ID_x`/`ID_y`; ambos são ignorados como feature.

## ADR-013 — Somente CSV (`;`), nunca Excel

**Contexto.** Cópias `.xlsx` do dataset chegaram com **301 células convertidas em data** (249 linhas) e valores absurdos (~1e16) em centenas de colunas — o Excel/LibreOffice reinterpreta números (`1.5` vira data; separadores decimal/milhar são trocados).

**Decisão.** Datasets trafegam apenas em CSV com `sep=';'`. `modelo_final.py` interrompe se encontrar datas; `validar_dataset.py` detecta datas e valores |x| > 1e6.

**Consequências.** Nunca abrir/salvar os CSVs no Excel. Para inspecionar, usar pandas ou um editor de texto.

## ADR-014 — LIME opcional; SHAP principal

**Contexto.** O LIME falha de duas formas: não aceita `NaN`, e o discretizador quebra (`truncnorm: scale must be positive`). O segundo erro foi **reproduzido com dados sintéticos limpos** (Python 3.14, scipy recente), o que indica incompatibilidade entre `lime` e o `scipy` instalado, não problema do dataset.

**Decisão.** SHAP é a explicação oficial (global e por amostra). LIME roda dentro de `try/except` e escolhe uma amostra sem `NaN`; se falhar, apenas avisa.

## ADR-015 — Coleta de POSCARs

**Decisão.** `collect_poscars.sh` pega o POSCAR de `SCF_FM_v2` (fallback `SCF_AFM_v2`), nomeia `POSCAR_<id>` e, em IDs repetidos entre batches, mantém o **primeiro** encontrado, registrando em `duplicados.log`.

**Evidência.** 2.430 sistemas encontrados; 2.410 copiados; 20 duplicados; 0 faltantes; 0 divergentes.

**Pendência.** Confirmar se, nos 20 duplicados, a versão correta é a primeira ou a do reprocessamento.

## ADR-016 — Estado fundamental por energia de formação

**Decisão.** GS = fase de menor energia de formação por átomo (referência: átomos isolados, mesmo DFT+U), com limiar de degenerescência de 0,2 meV/átomo e limiar de momento de 0,20 µB.

**Pendência.** Convenção de sinal do ΔEf (provável `E_AFM − E_FM`) e tratamento dos pares sob o limiar de degenerescência — confirmar no código.

## ADR-017 — Fusão CGCNN + XGBoost via embeddings estritamente Out-of-Fold (OOF)

**Contexto.** Ao extrair embeddings da penúltima camada do CGCNN (`conv_to_fc_softplus`, 64 dimensões) e a probabilidade `cgcnn_proba_afm` para alimentar o XGBoost, usar uma rede GNN treinada em todo o dataset vazaria o rótulo (`Target_GS`) para os vetores de treino do XGBoost, inflando artificialmente o F1.

**Decisão.** Em `src/gnn/train_cv_cgcnn.py`, para cada repetição `r` (`r0..r9`) e cada fold `k` (`0..4`) de `cv_folds.csv`, o modelo CGCNN é treinado apenas nos 4 folds de treino (com 12,5 % separados para early stopping/checkpoint de validação) e extrai os embeddings exclusivamente para o fold `k` de teste. Ao final dos 5 folds da repetição `r`, grava-se `oof_rep_r{r}.csv`, onde 100 % dos embeddings são fora-da-amostra. O script `src/gnn/fusao_xgboost_cgcnn.py` consome `oof_rep_r{r}.csv` respeitando a mesma divisão de treino/teste por fold e selecionando features via SHAP apenas dentro do fold de treino.

**Consequências.** Zero vazamento entre GNN e XGBoost; comparação fold-a-fold 100 % compatível com teste *t* pareado (`scipy.stats.ttest_rel`) e paralelizável por repetição via SLURM Job Array (`--array=0-9`).

## ADR-018 — CGCNN em modo dual (`standard` vs. `mag` com features magnéticas por sítio)

**Contexto.** O CGCNN original (`txie-93/cgcnn`) inicializa cada nó apenas com propriedades do elemento químico (`atom_init.json`, 92 dimensões) e aplica *mean pooling* uniforme sobre todos os átomos da célula unitária, diluindo os centros magnéticos em meio aos ligantes não magnéticos.

**Decisão.** Estruturar `prepara_inputs_cgcnn.py` para exportar `mag_features.json` contendo 4 descritores por sítio (na ordem exata do `.cif` salvo, sem vazamento de rótulo conforme ADR-005): `[is_magnetic, is_mag * MAGMOM_Inicial_Media_Abs_norm, is_mag * MAGMOM_Inicial_Soma_Abs_norm, frac_mag]`. Em `train_cv_cgcnn.py`, a classe `ExtendedCIFWrapper` envolve o `CIFData` original sem alterar o repositório do CGCNN, permitindo rodar `--feature-mode standard` (92 dims) e `--feature-mode mag` (96 dims) e comparar ambos estatisticamente em `fusao_xgboost_cgcnn.py`.

**Consequências.** Permite testar de forma controlada e pareada o efeito de informar à GNN quais sítios são magnéticos e a escala do momento magnético inicial, mantendo o baseline do CGCNN puro intacto.
