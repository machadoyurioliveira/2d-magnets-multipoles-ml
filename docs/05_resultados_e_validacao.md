# 05 — Resultados e validação

Todos os números são **F1 ponderado**. "CV 5×10" = validação cruzada estratificada com 5 folds e 10 repetições (50 estimativas); "CV aninhada 5×5" = 25 folds, com a seleção de features refeita **dentro** de cada fold de treino.

## 1. Evolução do desempenho

| # | Configuração | Features | Validação | F1 (média ± desvio) | Observação |
|---|---|---|---|---|---|
| 0 | Baseline aleatório estratificado | — | CV 5×10 | 50,9 ± 1,9 % | piso de referência |
| 1 | Só multipolos (+ MAGMOM inicial, layer group) | 96 | CV 5×10 | 68,9 ± 2,1 % | referência para o teste pareado |
| 2 | + estrutura (POSCAR), todas | 356 | CV 5×10 | 70,0 ± 2,1 % | mín. 64,6 % / máx. 74,7 %; melhor que (1) em 34 de 50 folds, **p = 0,0008** (t pareado) |
| 3 | + estrutura, top-30 SHAP | 30 | CV aninhada 5×5 | 70,4 ± 1,9 % | pico entre K = 15…50 |
| 4 | + estrutura, top-30 + Optuna | 30 | CV 5×10 (treino) | 70,1 ± 1,9 % | **sem ganho** do re-tuning; holdout 20 %: 72,6 % |
| 5 | + composição (Magpie), top-50 | 50 | CV aninhada 5×5 | 75,6 ± 2,4 % | salto de ≈ 5 pontos |
| 6 | + composição, top-100 | 100 | CV aninhada 5×5 | 75,6 ± 2,1 % | melhor média, empatada com K = 50 |
| 7 | Final: top-50 fixas + Optuna (trial 41) | 50 | CV 5×10 | **76,7 ± 1,8 %** | levemente otimista (ver §4) |

### CV aninhada: F1 por tamanho do subconjunto K

| K | só estrutura | + composição |
|---|---|---|
| 15 | 69,0 % | 74,8 % |
| 20 | 69,6 % | 75,0 % |
| 25 | 70,0 % | 75,1 % |
| 30 | **70,4 %** | 75,3 % |
| 40 | 70,3 % | 75,3 % |
| 50 | 69,9 % | **75,6 %** |
| 75 | — | 75,6 % |
| 100 | — | **75,6 %** |
| 150 | — | 75,2 % |
| 200 | — | 75,4 % |
| 300 | — | 75,4 % |

Leitura: com composição, o F1 **satura** entre 50 e 300 features; a seleção deixou de ser a alavanca.

### Histórico em split único (superado pela ADR-001)

Estratégias testadas sobre o XGBoost inicial (split 80/20, `random_state=42`):

| Estratégia | F1 |
|---|---|
| XGBoost + Optuna ("campeão" original) | 73,55 % |
| Baseline XGBoost + features cruzadas | 73,04 % |
| Seleção por SHAP (RFE, top 85 %) | 73,08 % |
| Stacking XGB + RF + ExtraTrees | 72,30 % |
| SMOTETomek | 71,27 % |
| Sample weighting | 71,15 % |
| Ajuste de limiar (p = 0,37) | 66,31 % |

Esses números **não** foram refeitos sob CV; servem só como histórico. O 73,55 % equivale a ≈ 68,9 % sob CV (linha 1 acima).

## 2. Modelo final — desempenho por classe (split de visualização, 431 amostras de teste)

| Classe | Precisão | Recall | F1 | Suporte |
|---|---|---|---|---|
| FM (0) | 0,773 | 0,719 | 0,745 | 199 |
| AFM (1) | 0,772 | 0,819 | 0,795 | 232 |
| Acurácia | | | 0,773 | 431 |
| Média ponderada | 0,773 | 0,773 | 0,772 | |

Um split único tem ruído de ±2 pontos; **o número oficial é a CV** (76,7 ± 1,8 % na configuração final, ≈ 75,6 % sem viés de seleção).

## 3. O que o modelo usa (SHAP, |SHAP| médio no conjunto de teste)

| # | Feature | |SHAP| | Grupo |
|---|---|---|---|
| 1 | `ExchPath_Angulo_Max` | 0,281 | Estrutural |
| 2 | `MagpieData_mean_MeltingT` | 0,193 | Composição |
| 3 | `MagpieData_mean_NdUnfilled` | 0,190 | Composição |
| 4 | `MagpieData_mean_GSmagmom` | 0,176 | Composição |
| 5 | `CoordFP_pentagonal pyramidal CN_6_Max` | 0,174 | Estrutural |
| 6 | `CoordFP_tetrahedral CN_4_Media` | 0,164 | Estrutural |
| 7 | `MagpieData_avg_dev_MeltingT` | 0,143 | Composição |
| 8 | `MagpieData_avg_dev_MendeleevNumber` | 0,138 | Composição |
| 9 | `MagpieData_mean_SpaceGroupNumber` | 0,136 | Composição |
| 10 | `Quadrupolo_YZ` | 0,134 | Multipolar |
| 11 | `Razao_Quad_YZ_Mag` | 0,128 | Multipolar |
| 12 | `MagpieData_avg_dev_Column` | 0,125 | Composição |
| 13 | `MagpieData_mean_NUnfilled` | 0,117 | Composição |
| 14 | `ExchPath_Dist_MM_Media` | 0,111 | Estrutural |
| 15 | `CoordFP_octahedral CN_6_Std` | 0,108 | Estrutural |

Valores variam levemente entre execuções/splits; a lista completa das 50 sai em `importancia_shap_modelo_final.csv` e `config_modelo_final.json`.

**Interpretação física (hipóteses, não conclusões):**

- **Ângulo M–X–M** no topo é coerente com as regras GKA (geometria do caminho de superexchange define o tipo de acoplamento).
- **Preenchimento da camada *d*** (`NdUnfilled`, `NUnfilled`) e **momento atômico de referência** (`GSmagmom`) refletem o ingrediente eletrônico das mesmas regras.
- **Ponto de fusão (média e dispersão)** foi inesperado. Hipótese: *proxy* do grau de covalência/força da ligação metal–ligante, que modula a integral de troca; também pode estar agindo como "identidade química". Merece teste dedicado (ablação).
- A presença de `Quadrupolo_YZ` e sua razão pelo MAGMOM indica que parte do sinal multipolar original persiste mesmo competindo com estrutura e composição.

Características estruturais e composicionais respondem pela maior parte do ganho (13 das 15 principais).

## 4. Ameaças à validade (leia antes de citar os números)

1. **Viés de seleção residual no 76,7 %.** A lista das 50 features e os hiperparâmetros foram escolhidos usando 80 % dos mesmos dados que depois entram nos folds de `modelo_final.py`. Reporte **≈ 75,6 %** (CV aninhada) como estimativa sem esse viés, ou meça o holdout de 20 % que o `otimiza_hiperparametros_com_composicao.py` mantém intocado (resultado ainda a registrar: ⚠️ preencher).
2. **Vazamento por similaridade química (não testado).** O C2DB tem muitas famílias de materiais quase idênticas (mesmo protótipo, elementos vizinhos). Em CV aleatória, parentes próximos caem em treino e teste. Como o Magpie funciona em parte como "identidade química", o desempenho em **composições/protótipos novos** pode ser pior. Teste pendente: `GroupKFold` por elemento magnético ou por protótipo (ver roadmap).
3. **Rótulos perto da degenerescência.** Com limiar de 0,2 meV/átomo, materiais com ΔEf muito pequeno têm rótulo sensível a ruído numérico do DFT; podem impor um **teto físico** ao F1. Diagnóstico pendente: relacionar os erros do modelo com |ΔEf|.
4. **Seleção prévia por triagem.** O dataset é um subconjunto filtrado por multipolos/momento local; a proporção FM/AFM (46/54) e a distribuição de composições não representam o C2DB inteiro.
5. **Cobertura do `ExchPath_*`.** ≈ 42 % das amostras não têm caminho de exchange (o recurso mais importante está ausente para quase metade do dataset).
6. **Um único banco e um único funcional** (PBE + U do projeto). Sem validação externa.
7. **Definição de `Dipolo_Mag` etc. e fonte exata do MAGMOM inicial** ainda precisam ser confirmadas contra o código de origem (ver dicionário).

## 5. Como reproduzir os números

```bash
export FMAFM_DATA_DIR=/caminho/para/dados

python src/experiments/compara_cv_antigo_vs_novo.py        # linhas 1 e 2 (CV 5x10, t pareado)
python src/experiments/nested_cv_selecao_features.py       # linhas 3, 5, 6 (CV aninhada)
python src/experiments/otimiza_hiperparametros_top30.py    # linha 4
python src/experiments/otimiza_hiperparametros_com_composicao.py   # hiperparâmetros + holdout
python src/model/modelo_final.py                           # linha 7 + gráficos + SHAP
```

Observação: o `nested_cv_selecao_features.py` do repositório está configurado para o dataset **com composição** e K ∈ {50, 75, 100, 150, 200, 300}. Para reproduzir a coluna "só estrutura", aponte para o CSV sem Magpie e use K ∈ {15, 20, 25, 30, 40, 50}.
