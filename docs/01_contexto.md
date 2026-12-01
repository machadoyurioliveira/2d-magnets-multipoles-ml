# 01 — Contexto

## O problema

Materiais 2D magnéticos são candidatos a aplicações em spintrônica. Para encontrá-los em bancos com milhares de entradas, calcular DFT para todos é caro. Este projeto nasceu de uma triagem baseada em **multipolos elétricos locais** (projeto de Iniciação Científica, UFABC) e, depois que parte dos candidatos foi calculada com DFT, passou a perguntar:

> É possível **prever, sem rodar DFT**, se o estado fundamental de um material 2D é FM ou AFM, usando só informação estrutural e composicional?

Uma resposta útil serve para **priorizar** quais candidatos valem o custo de um cálculo completo.

## De onde vêm os dados

| Etapa | Entrada → saída | Quantidade |
|---|---|---|
| Banco de origem | C2DB (Computational 2D Materials Database) | 15.733 materiais |
| Triagem por multipolos | centros magnéticos pares + divergência entre multipolos locais (limiar 0,001) | → 7.872 |
| Filtro de momento magnético local | limiar de 1e-5 sobre o momento magnético local (por sítio) | → **2.413 candidatos** ¹ |
| DFT (VASP, FM e AFM) | SCF para cada candidato, no cluster Carbono | 2.153 na tabela principal com rótulo FM/AFM |
| **Dataset de ML** | materiais da tabela principal | **2.153 linhas** (995 FM / 1.158 AFM) |

¹ Versões antigas do relatório citam 2.411 e "3.800"; os valores 15.733 → 7.872 → 2.413 são os verificados no script de triagem.

O dataset de ML contém apenas materiais com rótulo FM ou AFM bem definido. Materiais que colapsaram para não-magnético (NM), não convergiram ou ficaram indeterminados **não entram** (ver [`02_construcao_dataset.md`](02_construcao_dataset.md)). Isso significa que as proporções de classe (≈ 54 % AFM / 46 % FM) refletem **o filtro de triagem**, não a natureza dos 2D em geral.

## Como o rótulo é definido

Para cada material, são rodados dois SCF independentes: um inicializado em **FM** e outro em **AFM**.

- **Estado fundamental (GS)**: a fase de **menor energia de formação por átomo**, calculada em relação a átomos isolados com as mesmas configurações de DFT+U.
- **Limiar de degenerescência**: pares com diferença abaixo de **0,2 meV/átomo** são tratados como energeticamente indistinguíveis.
- **Limiar de momento magnético**: 0,20 µB para distinguir solução magnética de não-magnética; um sítio é FM quando todos os momentos locais têm o mesmo sinal.
- **Codificação**: `Target_GS = 0` → FM, `Target_GS = 1` → AFM.

> ⚠️ **Convenção de sinal do ΔEf (pendente).** Pela Tabela 3 do relatório (todos os FM têm ΔEf > 0), a convenção provável é `ΔEf = E_f(AFM) − E_f(FM)` (positivo ⇒ FM mais estável). Isso é inferido do padrão dos dados, **não** confirmado no código. Antes de fechar este ponto, conferir a fórmula literal no script que gera a coluna.

> ⚠️ Também não está documentado o destino dos pares abaixo do limiar de 0,2 meV/átomo (se viram "indeterminado" ou recebem o rótulo do menor ΔEf mesmo assim).

## Por que estas features (a física)

As regras de **Goodenough–Kanamori–Anderson (GKA)** dizem que o tipo de acoplamento por superexchange depende de:

1. o **ângulo M–X–M** do caminho metal–ligante–metal (≈ 180° favorece AFM forte; ≈ 90° favorece FM);
2. a **geometria de coordenação** do centro magnético (desdobramento do campo cristalino ⇒ quais orbitais *d* participam);
3. a **ocupação dos orbitais *d*** e a covalência da ligação.

Daí vieram os três grupos de descritores:

| Grupo | Captura | Origem |
|---|---|---|
| Multipolos (`Dipolo_*`, `Quadrupolo_*`, `Octopolo_*`) | assimetria do ambiente elétrico local | estrutura + cargas formais |
| Estrutura (`ExchPath_*`, `CoordFP_*`, `Simetria_*`) | geometria do exchange e coordenação | `POSCAR` |
| Composição (`MagpieData_*`) | preenchimento *d*, eletronegatividade, força de ligação | fórmula química |

## Garantia contra vazamento do rótulo

O rótulo é uma propriedade do **cálculo DFT**; as features são funções da **estrutura de entrada** e da **composição**:

- O `POSCAR` é **idêntico** nas pastas `SCF_FM_v2` e `SCF_AFM_v2` de cada sistema (verificado: 0 divergências em 2.430 sistemas), logo a geometria não "sabe" qual fase venceu.
- Os multipolos são calculados da estrutura com **cargas formais** fixas por elemento (Tabela 1 do relatório), sem usar o resultado do SCF.
- O MAGMOM usado é o **inicial** (entrada do cálculo), agregado em **valor absoluto**.

> ⚠️ Confirmar no código de origem que nenhuma coluna usa informação pós-SCF (ex.: momentos finais do `OUTCAR`). O script `extrair_magmom_sem_leakage.py` existe justamente para isso, mas ainda não foi versionado aqui.

## Visão geral do pipeline

```mermaid
flowchart TD
    A["C2DB<br/>15.733 materiais 2D"] --> B["Multipolos locais<br/>dipolo, quadrupolo, octupolo<br/>(cargas formais, raio de plateau Rmax)"]
    B --> C["Filtros de triagem<br/>7.872 → 2.413 candidatos"]
    C --> D["DFT no cluster Carbono<br/>SCF FM e AFM (VASP, DFT+U)"]
    D --> E["Rótulo: estado fundamental<br/>Target_GS = 0 (FM) / 1 (AFM)"]
    C --> F["MAGMOM inicial<br/>soma e média em valor absoluto"]
    D --> G["collect_poscars.sh<br/>1 POSCAR por sistema"]
    G --> H["extrai_descritores_estruturais.py<br/>ExchPath, CoordFP, Simetria"]
    E --> I["dataset_ml_multipolos_pronto.csv"]
    F --> I
    B --> I
    H --> J["dataset ... com_estrutura.csv"]
    I --> J
    J --> K["adiciona_element_property.py<br/>Magpie a partir da fórmula"]
    K --> L["dataset ... com_estrutura_e_composicao.csv<br/>2.153 linhas"]
    L --> M["validar_dataset.py"]
    M --> N["modelo_final.py<br/>XGBoost + CV 5x10 + SHAP"]
```

## Glossário

| Termo | Significado |
|---|---|
| FM / AFM / NM | ferromagnético / antiferromagnético / não-magnético |
| GS | *ground state*, estado fundamental |
| SCF | cálculo de campo autoconsistente (um passo do DFT) |
| ΔEf | diferença de energia de formação entre as fases FM e AFM (meV/átomo) |
| GKA | regras de Goodenough–Kanamori–Anderson (superexchange) |
| CV aninhada | validação cruzada em que a seleção de features é refeita dentro de cada fold de treino |
| SHAP | valores de Shapley para explicar a contribuição de cada feature |
| Magpie | conjunto de propriedades elementares (matminer) agregadas por composição |
