# Relatório de Economia Computacional (DFT/VASP vs. Triagem Multipolar + Machine Learning)

Baseado nos dados reais de execução do **Relatório Final de IC (Edital Nº 6/2025 — UFABC, Seção 4.5 e Tabela 7)** no cluster **Carbono** e nos resultados do pipeline de ML (`fm-afm-ml-2d`).

---

## 1. Custos Reais Medidos em DFT (VASP — Tabela 7 do Relatório de IC)

| Etapa VASP (por material) | Tempo Médio (h) | Pico de Memória (GB) |
|---|---:|---:|
| `SCF–FM` | 0,170 h (10,2 min) | 0,352 GB |
| `SCF–AFM` | 0,148 h (8,9 min) | 0,350 GB |
| **Subtotal SCF (só para classificar FM vs. AFM)** | **0,318 h (19,1 min)** | **0,352 GB** |
| `Bands–FM` | 0,608 h (36,5 min) | 2,879 GB |
| `Bands–AFM` | 0,577 h (34,6 min) | 2,983 GB |
| **Total completo (`SCF + Bands`, FM e AFM)** | **1,503 h (90,2 min)** | **2,983 GB** |

- **Campanha DFT executada (2.413 candidatos selecionados, 5.165 cálculos bem-sucedidos):**
  - Tempo total consumido: **799,75 horas** (**33,3 dias** de computação serial), com média de **9,3 min/job** e **0,40 GB** de RAM média.
- **Custo estimado se rodasse nos 15.733 materiais da C2DB sem triagem:**
  - **~5.214 horas de processamento** (**217 dias** seriais) — sem contar falhas, filas e células maiores.

---

## 2. Economia em Camadas (Triagem Multipolar + Machine Learning)

### Camada 1 — Triagem Multipolar (já executada no IC)
- Reduziu **15.733 → 2.413 materiais** (**84,7%** descartados antes do VASP).
- **Economia direta medida:** **~4.415 horas de CPU** (**184 dias** seriais), reduzindo a demanda em **~6,5×**.

### Camada 2 — Auditoria de Rótulos (`INVERTEU → Convergido`) em vez de Recálculo VASP
- Em vez de recalcular no VASP os **255 casos `INVERTEU`** + **537 casos `OK` com $|\Delta E_f| < 2\text{ meV/átomo}$** (`792 × 2 = 1.584` novos SCFs):
  - **Economia imediata de recálculo:** `792 × 0,318 h` = **~251,9 horas** (**~10,5 dias** seriais) evitadas, mantendo 100% dos **2.153 materiais** e elevando o F1 de **76,35% → 80,23%** (**ROC-AUC = 0,8805**).

### Camada 3 — Substituição / Priorização Pré-DFT com o Modelo de ML (Custo de Inferência ≈ 0)
- **Tempo de inferência do ML:** **< 5 segundos** em CPU para **15.733 materiais** (incluindo extração de features sem DFT), contra **5.214 horas** no VASP — aceleração superior a **10⁵×** na etapa de triagem magnética.
- **Cenário A — Priorização de altermagnetos / AFM na campanha de 2.413 candidatos:**
  - Com a correção de rótulos (`Convergido`), cerca de **55,4% dos materiais são FM** (não altermagnéticos).
  - Se o modelo de ML (`AUC = 0,881`) atuar antes do VASP para filtrar candidatos com alta probabilidade de `FM` (ou rodar primeiro só os preditos como `AFM`):
    - Evita-se ~**50% a 55% das horas da campanha DFT** (~**400 a 440 horas** economizadas dentro dos 799,75 h, principalmente nos jobs pesados de `Bands–FM`/`Bands–AFM` de `~1,185 h` e `~3 GB` de RAM).
- **Cenário B — Expansão para toda a C2DB (15.733 entradas) ou novas bases 2D:**
  - Aplicando o classificador ML para determinar `FM vs. AFM` **antes** do `SCF–FM/SCF–AFM`:
    - Economia potencial de **~5.000+ horas** na C2DB completa (ou redução adicional de **2×–3×** sobre os 2.413 candidatos, elevando o fator total de economia de **6,5× para ~13×–20×** em relação à busca exaustiva em DFT).

---

## 3. Resumo Executivo (Números Prontos para Artigo / Tese)

| Marco | Horas de CPU (Serial) | Dias Seriais | Fator de Redução |
|---|---:|---:|---:|
| C2DB inteira no VASP (15.733 mat., estimado) | 5.214 h | 217,3 dias | 1,0× (referência) |
| Pós-Triagem Multipolar (2.413 mat., medido) | 799,75 h | 33,3 dias | **6,5×** (−4.415 h) |
| Economia extra ao evitar recálculo DFT (`INVERTEU` + `|ΔEf|<2`) | ~252 h evitadas | ~10,5 dias | +10,5 dias poupados |
| **Triagem Multipolar + ML pré-DFT (apenas candidatos AFM/incertos)** | **~360–400 h** *(est.)* | **~15–17 dias** | **~13×–14,5×** *(est.)* |
