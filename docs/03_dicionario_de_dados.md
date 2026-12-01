# 03 — Dicionário de dados

Dataset final: `dataset_ml_multipolos_com_estrutura_e_composicao.csv` — **2.153 linhas** (uma por material), separador `;`.

Legenda: ⚠️ = definição inferida ou ainda a confirmar com o autor/código de origem.

## Resumo de dimensões

| Bloco | Prefixo / colunas | Nº de colunas | Origem |
|---|---|---|---|
| Identificação | `ID`, `Sistema`, `Layer_Group` | 3 | C2DB |
| Multipolos (componentes) | `Dipolo_*`, `Quadrupolo_*`, `Octopolo_*` | 3 + 9 + 27 = 39 | estrutura + cargas formais |
| Multipolos (magnitudes) | `Dipolo_Mag`, `Quadrupolo_Mag`, `Octopolo_Mag` | 3 | derivadas dos anteriores ⚠️ |
| Rótulo | `GS`, `Target_GS` | 2 | DFT |
| MAGMOM inicial | `MAGMOM_Inicial_*` | 2 | entrada do DFT |
| **Subtotal "pronto"** | | **49** | |
| Exchange path | `ExchPath_*` | 7 | POSCAR |
| Coordenação | `CoordFP_*` | 244 | POSCAR |
| Simetria global | `Simetria_*` | 5 | POSCAR |
| **Subtotal "com estrutura"** | | **305** | |
| Composição (Magpie) | `MagpieData_*` | ≈ 132 | fórmula química |
| **Total "com estrutura e composição"** | | **≈ 437** | |

Colunas **não** usadas como feature: `ID`, `Sistema`, `GS`, `Target_GS`. As demais passam por `pd.get_dummies(..., drop_first=True)` (afeta `Layer_Group`, `Simetria_crystal_system` e booleanos), o que leva o dataset "com estrutura" a **356 features** no treino.

---

## 1. Identificação

| Coluna | Tipo | Descrição |
|---|---|---|
| `ID` | inteiro | Identificador numérico do material (prefixo `ID_<num>_` das pastas de cálculo). ⚠️ confirmar que coincide com o índice do C2DB. |
| `Sistema` | texto | Fórmula química (ex.: `Mn2Zr4Cl6N4`). É a entrada do Magpie. |
| `Layer_Group` | categórico (47 valores) | *Layer group* (grupo de simetria de camada, notação Hermann–Mauguin), ex.: `p4/nmm`, `p-3m1`, `pmmn`, `p1`. Mais frequentes: `p4/nmm` (214), `p-3m1` (212), `pmmn` (148). |

## 2. Multipolos elétricos locais

Calculados a partir das posições atômicas relativas ao centro magnético e de **cargas formais** fixas por elemento (tabela do relatório), segundo as Eqs. (2)–(4) do relatório:

- Dipolo: `p = Σ q · r'`
- Quadrupolo: `Q_jk = Σ q (x'_j x'_k − δ_jk r²)`
- Octupolo: `O_jkl = Σ q x'_j x'_k x'_l`

Unidades: e·Å (dipolo), e·Å² (quadrupolo), e·Å³ (octupolo).

> ⚠️ Confirmar: (i) como os multipolos dos vários centros magnéticos de uma célula são combinados (o relatório fala em "resultante" por material); (ii) se o código implementa exatamente a forma de `Q_jk` acima ou a forma usual sem traço (`3 x_j x_k − δ_jk r²`).

| Colunas | Qtde | Descrição |
|---|---|---|
| `Dipolo_X`, `Dipolo_Y`, `Dipolo_Z` | 3 | componentes cartesianas do vetor dipolo |
| `Quadrupolo_XX`, `_XY`, `_XZ`, `_YX`, `_YY`, `_YZ`, `_ZX`, `_ZY`, `_ZZ` | 9 | tensor 3×3 (simétrico: `XY = YX`, etc.) |
| `Octopolo_XXX` … `Octopolo_ZZZ` | 27 | tensor 3×3×3 (`Octopolo_<i><j><k>`, i,j,k ∈ {X,Y,Z}) |
| `Dipolo_Mag`, `Quadrupolo_Mag`, `Octopolo_Mag` | 3 | magnitude escalar de cada multipolo. ⚠️ definição exata (norma L2 / Frobenius?) a confirmar; `validar_dataset.py` imprime o desvio em relação a essa hipótese. |

## 3. Rótulo

| Coluna | Tipo | Descrição |
|---|---|---|
| `GS` | texto (`FM` / `AFM`) | Estado fundamental atribuído pelo DFT (menor energia de formação por átomo; ver [`01_contexto.md`](01_contexto.md)). |
| `Target_GS` | inteiro (0/1) | `0` = FM, `1` = AFM. **Variável-alvo.** Distribuição: 995 FM (46,2 %) / 1.158 AFM (53,8 %). |

## 4. MAGMOM inicial

| Coluna | Descrição |
|---|---|
| `MAGMOM_Inicial_Soma_Abs` | Soma dos valores **absolutos** dos momentos magnéticos *iniciais* (entrada do SCF) ⚠️ sobre os átomos/centros magnéticos da célula. Faixa observada: ≈ 1–40 µB. |
| `MAGMOM_Inicial_Media_Abs` | Média dos valores absolutos do MAGMOM inicial ⚠️. |

O valor absoluto é usado para o padrão de sinais do AFM não revelar o rótulo. ⚠️ Origem: `extrair_magmom_sem_leakage.py` → `magmom_processado_cluster.csv` (no cluster; a versionar).

## 5. Features cruzadas (criadas em tempo de treino)

Geradas por `engenharia_features()` em `modelo_final.py`; **não** estão no CSV. `eps = 1e-6`.

| Feature | Fórmula |
|---|---|
| `Razao_Quad_YZ_Mag` | `Quadrupolo_YZ / (MAGMOM_Inicial_Media_Abs + eps)` |
| `Razao_Oct_YYY_Mag` | `Octopolo_YYY / (MAGMOM_Inicial_Media_Abs + eps)` |
| `Densidade_Dip_Mag` | `Dipolo_Mag × MAGMOM_Inicial_Soma_Abs` |
| `Densidade_Quad_Mag` | `Quadrupolo_Mag × MAGMOM_Inicial_Soma_Abs` |
| `Densidade_Oct_Mag` | `Octopolo_Mag × MAGMOM_Inicial_Soma_Abs` |
| `Anisotropia_Relativa_Quad` | `Quadrupolo_Mag / (MAGMOM_Inicial_Soma_Abs + eps)` |

## 6. Exchange path — `ExchPath_*` (7 colunas)

Heurística própria (ADR-006). Para cada **par de centros magnéticos** a até `RAIO_CORTE_MM = 4,0 Å`, procura **ligantes não magnéticos vizinhos de ambos** (interseção das vizinhanças do `CrystalNN`) e calcula o ângulo metal–ligante–metal **M–X–M**. Agrega sobre todos os pares/pontes da célula.

| Coluna | Descrição |
|---|---|
| `ExchPath_Angulo_Max` | **maior** ângulo M–X–M (graus). *Feature mais importante do modelo.* |
| `ExchPath_Angulo_Min` | menor ângulo M–X–M |
| `ExchPath_Angulo_Media` | média dos ângulos |
| `ExchPath_Angulo_Std` | desvio padrão dos ângulos |
| `ExchPath_Dist_MM_Media` | distância média M–M (Å) entre pares com ponte |
| `ExchPath_Dist_MM_Min` | menor distância M–M (Å) entre pares com ponte |
| `ExchPath_NumPares` | número de pontes (ângulos) encontradas na célula |

**Valores ausentes:** se a célula tem < 2 centros magnéticos ou nenhum par dentro de 4 Å compartilha um ligante, `ExchPath_NumPares = 0` e as demais ficam `NaN`. Isso ocorre em ≈ 42 % das amostras (medido numa cópia .xlsx; confirme com `validar_dataset.py` no CSV). O XGBoost trata `NaN` nativamente; a própria ausência pode ser informativa.

## 7. Coordenação local — `CoordFP_*` (244 colunas)

`CrystalNNFingerprint` (matminer, preset `"ops"`), calculado **em cada centro magnético** e agregado sobre os centros da célula. Formato do nome:

```
CoordFP_<motivo> CN_<k>_<estatística>
```

- **61 motivos** × **4 estatísticas** (`Media`, `Std`, `Min`, `Max`) = 244.
- `<motivo> CN_<k>`: pontuação de semelhança do ambiente com uma geometria de referência de número de coordenação `k`, ponderada pela probabilidade que o `CrystalNN` atribui àquele `k`. Exemplos: `octahedral CN_6`, `tetrahedral CN_4`, `square pyramidal CN_5`, `pentagonal pyramidal CN_6`, `trigonal planar CN_3`, `linear CN_2`.
- `wt CN_<k>` (k = 1…24): peso (probabilidade) atribuído ao número de coordenação `k`.
- `q2/q4/q6 CN_<k>` (k = 9…12): parâmetros de ordem do tipo Steinhardt para coordenações altas.
- Valores `NaN` (≈ 6 % das amostras) ocorrem quando não há centro magnético identificado ou o `CrystalNN` falha no sítio.

Ver a documentação do matminer (`CrystalNNFingerprint`) para a lista completa de motivos.

## 8. Simetria global — `Simetria_*` (5 colunas)

`GlobalSymmetryFeatures` (matminer) aplicado à **célula 3D com vácuo** (não é o *layer group*).

| Coluna | Descrição |
|---|---|
| `Simetria_spacegroup_num` | número do grupo espacial (1–230) da célula periódica |
| `Simetria_crystal_system` | sistema cristalino (texto): `triclinic`, `monoclinic`, `orthorhombic`, `tetragonal`, `trigonal`, `hexagonal` (não aparece `cubic` em 2D) |
| `Simetria_crystal_system_int` | o mesmo, codificado como inteiro |
| `Simetria_is_centrosymmetric` | booleano: tem centro de inversão |
| `Simetria_n_symmetry_ops` | número de operações de simetria (1–48 na amostra) |

## 9. Composição — `MagpieData_*` (≈ 132 colunas)

`ElementProperty.from_preset("magpie")` (matminer) sobre a fórmula. Formato: `MagpieData_<estatística>_<propriedade>`.

- **6 estatísticas** sobre os elementos da fórmula: `minimum`, `maximum`, `range`, `mean`, `avg_dev` (desvio absoluto médio) e `mode`; `mean` e `avg_dev` levam em conta as frações atômicas.
- **22 propriedades elementares:**

| Propriedade | Significado |
|---|---|
| `Number` | número atômico |
| `MendeleevNumber` | posição na tabela de Mendeleev (ordenação por similaridade química) |
| `AtomicWeight` | massa atômica |
| `MeltingT` | ponto de fusão (proxy de força de ligação/covalência) |
| `Column`, `Row` | grupo e período da tabela periódica |
| `CovalentRadius` | raio covalente |
| `Electronegativity` | eletronegatividade (Pauling) |
| `NsValence`, `NpValence`, `NdValence`, `NfValence`, `NValence` | nº de elétrons de valência nos orbitais s, p, d, f e total |
| `NsUnfilled`, `NpUnfilled`, `NdUnfilled`, `NfUnfilled`, `NUnfilled` | nº de vagas nos orbitais s, p, d, f e total (`NdUnfilled`: elétrons que faltam para fechar a camada d) |
| `GSvolume_pa` | volume atômico no estado fundamental do elemento puro |
| `GSbandgap` | gap do elemento puro (estado fundamental) |
| `GSmagmom` | momento magnético do elemento puro no estado fundamental (referência atômica, **não** do material) |
| `SpaceGroupNumber` | grupo espacial do elemento puro (propriedade do elemento) |

**Atenção ao interpretar:** são propriedades de **elementos puros** agregadas pela composição **inteira** (incluindo ligantes). Elas **diluem** o sinal do metal magnético e funcionam em parte como "identidade química" do material.

## 10. As features que o modelo final usa

O modelo final usa as **50** features de maior importância SHAP (calculadas no treino). A lista exata e os hiperparâmetros são salvos em `config_modelo_final.json` a cada execução de `modelo_final.py`. As 15 mais importantes da última execução estão em [`05_resultados_e_validacao.md`](05_resultados_e_validacao.md).
