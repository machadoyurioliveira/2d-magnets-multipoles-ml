# 07 — Relatório do estado atual (2026-11-28)

Este documento resume **onde o projeto está** e **como o modelo se comporta** hoje. É um retrato datado: ao atualizar resultados, copie esta página como `07_relatorio_AAAA-MM-DD.md` e edite a nova.

## Resumo executivo

- **Tarefa:** classificar o estado fundamental (FM = 0, AFM = 1) de 2.153 materiais magnéticos 2D do C2DB, sem rodar DFT, com XGBoost sobre multipolos, estrutura (POSCAR) e composição (Magpie).
- **Desempenho honesto:** **F1 ponderado ≈ 75,6 % ± 2,4 %** (CV aninhada 5×5, seleção de features refeita em cada fold). A configuração final (50 features fixas + hiperparâmetros do Optuna) dá **76,7 % ± 1,8 %** (CV 5×10), **levemente otimista**.
- **Ganho real sobre o baseline:** só multipolos = 68,9 %; baseline aleatório = 50,9 %. O maior salto veio da **composição** (≈ 70,4 → ≈ 75,6 %).
- **Teto atual:** seleção de features e re-tuning de hiperparâmetros **saturaram**; melhorar exige informação nova (grafo de cristal, estados de oxidação, propriedades eletrônicas) ou uma meta de generalização mais exigente (`GroupKFold`).
- **O que falta antes de publicar números:** teste de generalização por elemento/protótipo, diagnóstico de erro × |ΔEf| e confirmação das definições marcadas com ⚠️.
- **Meta original:** ~80 %. Estamos a ≈ 3–4 pontos.

## Parte A — Status do projeto

| Frente | Estado | Observação |
|---|---|---|
| Triagem por multipolos (C2DB → 2.413 candidatos) | ☑ | scripts a versionar |
| DFT FM/AFM no Carbono (2.413 candidatos) | ☑ | 995 FM, 1.165 AFM, 224 indeterminados, 29 ausentes (auditoria) |
| Dataset de ML (2.153 × ≈ 437) | ☑ | só CSV (`;`); `.xlsx` corrompe (ADR-013) |
| Descritores estruturais (POSCAR) | ☑ | `ExchPath_*` (heurística própria), `CoordFP_*`, `Simetria_*` |
| Descritores composicionais (Magpie) | ☑ | maior ganho individual |
| Seleção de features (SHAP) + CV aninhada | ☑ | K = 50 |
| Re-otimização de hiperparâmetros (Optuna) | ☑ | ganho marginal |
| Validação por grupos (`GroupKFold`) | ☐ | **ameaça à validade nº 2** |
| Diagnóstico de erro × |ΔEf| | ☐ | pode revelar teto físico |
| Convenção de sinal do ΔEf confirmada no código | ☐ | ver `01_contexto.md` |
| CGCNN no cluster | ◐ | Inputs gerados na Carbono (`2.153` CIFs, `0` falhas, `mag_features.json` e `cv_folds.csv` prontos); iniciando treino CV em GPU |
| Repositório com pipeline a montante | ◐ | faltam scripts de multipolos, filtros, VASP, SLURM, MAGMOM |

## Parte B — Desempenho do modelo

### B.1 Números medidos

| Estimativa | F1 ponderado | Validação |
|---|---|---|
| Baseline aleatório estratificado | 50,9 ± 1,9 % | CV 5×10 |
| Só multipolos | 68,9 ± 2,1 % | CV 5×10 |
| + estrutura (356 features) | 70,0 ± 2,1 % | CV 5×10 |
| + estrutura, top-30 | 70,4 ± 1,9 % | CV aninhada 5×5 |
| + composição, top-50 | 75,6 ± 2,4 % | CV aninhada 5×5 |
| + composição, top-100 | 75,6 ± 2,1 % | CV aninhada 5×5 |
| Busca Optuna (trial 41) | 75,8 % | CV interna 5×3 (treino 80 %) |
| **Baseline Trial 41 sem viés (top-50 por fold)** | **76,12 ± 1,95 %** | CV aninhada 5×10 (50 folds; ROC-AUC = 0,8443, MCC = 0,5203) |
| **+ Desacoplamento GKA (Metal vs. Ligante + CIF 6,5 Å)** | **76,56 ± 1,97 %** | CV aninhada 5×10 ($p = 0,01565$, 35/50 vitórias; ROC-AUC = 0,8515) |
| **+ Ensemble Físico (`0,4*Orig + 0,6*GKA`)** | **76,64 ± 2,07 %** | CV aninhada 5×10 (**$p = 0,00026$**, 36/50 vitórias; ROC-AUC = 0,8515, MCC = 0,5307) |
| **Final (50 features fixas, original)** | **76,7 ± 1,8 %** | CV 5×10 (levemente otimista) |
| Final, split único de visualização | 77,2 % | 431 amostras de teste |

Faixa dos 50 folds do modelo final: veja `relatorio_metricas.csv` (gerado por `src/model/relatorio_metricas.py`). Em CV com estrutura, folds individuais variaram de 64,6 % a 74,7 %: **espere ±2 pontos entre splits**.

### B.2 Por classe (split único, n = 431)

| Classe | Precisão | Recall | F1 | Suporte |
|---|---|---|---|---|
| FM (0) | 0,773 | 0,719 | 0,745 | 199 |
| AFM (1) | 0,772 | 0,819 | 0,795 | 232 |
| Acurácia / F1 ponderado | 0,773 | 0,773 | 0,772 | 431 |

Matriz de confusão correspondente (reconstruída a partir do relatório acima):

| | Previsto FM | Previsto AFM |
|---|---|---|
| **Real FM** | 143 | 56 |
| **Real AFM** | 42 | 190 |

O modelo acerta melhor AFM (recall 0,82) do que FM (recall 0,72): tende a classificar FM como AFM (56 casos) mais do que o contrário (42).

### B.3 Métricas ainda não medidas

ROC-AUC, MCC, acurácia balanceada, calibração das probabilidades e métricas por classe sob CV (não só no split único) **não foram medidas**. O script `src/model/relatorio_metricas.py` calcula todas, com a CV 5×10, e grava `relatorio_metricas.md`. Cole o resultado aqui:

```
<!-- colar a saída de relatorio_metricas.md -->
ROC-AUC = ?    MCC = ?    Acurácia balanceada = ?    F1 macro = ?
```

### B.4 O que o modelo usa (SHAP)

Top-5: `ExchPath_Angulo_Max` (0,28), `MagpieData_mean_MeltingT` (0,19), `MagpieData_mean_NdUnfilled` (0,19), `MagpieData_mean_GSmagmom` (0,18), `CoordFP_pentagonal pyramidal CN_6_Max` (0,17). Lista completa e interpretação em [`05_resultados_e_validacao.md`](05_resultados_e_validacao.md).

## Parte C — Como citar os resultados (guia rápido)

| Pode afirmar | Não afirme |
|---|---|
| "F1 ponderado ≈ 75–77 % em CV 5×10 sobre 2.153 materiais do C2DB" | "O modelo atinge 80 %" |
| "A composição elevou o F1 em ≈ 5 pontos; a estrutura, ≈ 1,5" | "O modelo generaliza para materiais novos" (não testado) |
| "O ângulo M–X–M é a feature mais importante, coerente com GKA" | "O ponto de fusão causa o ordenamento" (hipótese de *proxy*) |
| "73,55 % do relatório inicial era um split favorável; sob CV o mesmo modelo dá 68,9 %" | usar o melhor fold ou o melhor split como resultado |

## Parte D — Riscos e pendências que mudam os números

1. **Viés de seleção residual** (ver `05`, ameaça 1): o 76,7 % pode cair ≈ 1 ponto numa avaliação totalmente sem viés.
2. **Generalização química:** com `GroupKFold` por elemento magnético ou protótipo, o F1 pode cair bem mais.
3. **Rótulos quase degenerados:** limiar de 0,2 meV/átomo; o ruído do DFT limita o F1 alcançável.
4. **Cobertura de `ExchPath_*`:** ≈ 42 % das amostras sem caminho de exchange.
5. **Definições ⚠️** (dicionário de dados) ainda não confirmadas contra o código de origem.
