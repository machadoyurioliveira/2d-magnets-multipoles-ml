# 02 — Como construir o dataset

Este guia descreve o fluxo completo, da base C2DB ao CSV usado no treino. Os passos **A–C** acontecem a montante (cálculo de multipolos e DFT) e cujos scripts ainda **não** estão versionados aqui; os passos **D–G** têm scripts neste repositório.

> **Regra de ouro:** todos os arquivos de dados trafegam em **CSV com `sep=';'`**. Nunca abra nem salve em Excel/LibreOffice — números são convertidos em datas e valores são alterados (ADR-013). Use `src/utils/validar_dataset.py` depois de qualquer cópia entre máquinas.

## Visão geral e contagens esperadas

| Passo | Resultado | Contagem de referência |
|---|---|---|
| A. Multipolos + triagem sobre o C2DB | lista de candidatos + tensores | 15.733 → 7.872 → **2.413** |
| B. DFT (SCF FM e AFM) no cluster | pastas `ID_<id>_<fórmula>/SCF_{FM,AFM}_v2` | 2.430 pastas de sistema (inclui 20 IDs repetidos entre batches) |
| C. Rótulo + MAGMOM inicial | `Target_GS`, `MAGMOM_Inicial_*` | 2.153 materiais com rótulo FM/AFM na tabela principal |
| D. Coleta de POSCARs | `poscars_export/POSCAR_<id>` | 2.410 arquivos, 0 faltantes, 0 divergências FM×AFM |
| E. Descritores estruturais | `..._com_estrutura.csv` | 2.153 × 305 colunas |
| F. Descritores composicionais | `..._com_estrutura_e_composicao.csv` | + ≈ 132 colunas Magpie |
| G. Validação | relatório do `validar_dataset.py` | 0 erros |

## Pré-requisitos

- Python 3.14 (testado) e `pip install -r requirements.txt`.
- Acesso ao cluster onde estão os cálculos (passo D). Exemplo de acesso por *jump host* (substitua pelos seus dados):
  ```bash
  ssh -J <usuario>@<jump-host> <usuario>@<cluster>
  ```
- Defina a pasta de dados local:
  ```bash
  export FMAFM_DATA_DIR=/caminho/para/dados      # PowerShell: $env:FMAFM_DATA_DIR = "C:\caminho\para\dados"
  ```

## A. Multipolos e triagem (C2DB → candidatos)

Resumo do que o passo faz (código a ser versionado):

1. **Selecionar centros magnéticos** (metais de transição) e atribuir **cargas formais** por elemento (tabela no relatório; usada como entrada das somas locais).
2. **Raio de plateau `Rmax` por centro magnético**: varre o raio de 0,5 Å a 11 Å em passos de 0,1 Å até que as flutuações dos multipolos fiquem abaixo de 0,005 (tolerância adimensional/absoluta — ⚠️ confirmar unidade).
3. **Calcular dipolo, quadrupolo e octupolo** locais (Eqs. 2–4 do relatório) e sua resultante por material.
4. **Filtros de triagem**: paridade do número de centros magnéticos, divergência entre multipolos locais, cancelamento do dipolo total, limiar de 1e-5 sobre o momento magnético local → 2.413 candidatos.
5. **Hamiltonianos efetivos** (Eq. 1) gerados por um script separado (fora do escopo do ML).

## B. DFT no cluster

- Inputs (`POSCAR`, `INCAR`, `POTCAR`, `KPOINTS`) gerados por script com `pymatgen` + VASPKIT.
- Cálculos organizados em **batches** e submetidos como *job arrays* SLURM (até ~1.001 materiais por batch; 48 núcleos por tarefa na partição usada).
- Para cada material, **dois SCF**: `SCF_FM_v2` e `SCF_AFM_v2` (e, depois, `BANDS_*_v2` para materiais selecionados).
- Layout no cluster:

```
batches_dft/
├── batch_1 … batch_5, batch_3_307, batch_3_faltantes, batch_4_primeiros20
│   ├── ID_<id>_<fórmula>/
│   │   ├── SCF_FM_v2/    POSCAR INCAR KPOINTS OUTCAR …
│   │   ├── SCF_AFM_v2/   POSCAR INCAR KPOINTS OUTCAR …
│   │   ├── BANDS_FM_v2/
│   │   └── BANDS_AFM_v2/
│   ├── submit_*.slurm
│   └── materials_retry.list
└── scripts/, logs/, …
```

- Problemas já tratados: erro de simetria de rede em alguns CIFs do C2DB (resolvido com `SYMPREC` mais apertado no `INCAR`); falhas de memória e de fila (batch inicial dividido em 5).

## C. Rótulo e MAGMOM inicial

- **Rótulo** (`GS`, `Target_GS`): a partir das energias de formação dos dois SCF, com os limiares descritos em [`01_contexto.md`](01_contexto.md). Materiais com SCF não convergido, colapso para NM ou estado indeterminado ficam **fora** do dataset de ML.
- **`MAGMOM_Inicial_Soma_Abs` / `MAGMOM_Inicial_Media_Abs`**: derivados do MAGMOM **inicial** (entrada do cálculo), em valor absoluto, por script dedicado (`extrair_magmom_sem_leakage.py`, que gera `magmom_processado_cluster.csv`). Usar valor absoluto evita que o padrão de sinais do AFM revele o rótulo.
- **Montagem do `dataset_ml_multipolos_pronto.csv`**: junção por `ID` dos multipolos (42 componentes + 3 magnitudes), `Layer_Group`, rótulo e MAGMOM. Resultado: 2.153 × 49 colunas.

## D. Coleta de POSCARs (no cluster)

Reúne **um** POSCAR por sistema (de `SCF_FM_v2`, com fallback para `SCF_AFM_v2`), nomeado `POSCAR_<id_numérico>`, e registra anomalias.

```bash
cd ~/batches_dft
bash /caminho/do/repo/src/dataset/collect_poscars.sh
# saída: ~/poscars_export/ com POSCAR_<id> + faltantes.log, duplicados.log, divergentes.log
```

- IDs repetidos entre batches (reprocessamentos): **vale o primeiro encontrado** (ordem `batch_1 … batch_5`); os demais vão para `duplicados.log`. Se a regra correta for "a versão mais recente vence", inverta a ordem em `BATCHES`.
- `divergentes.log` lista sistemas cujo POSCAR de FM difere do de AFM — esperado: vazio.

Baixe para a máquina local (de lá):

```bash
scp -J <usuario>@<jump-host> -r <usuario>@<cluster>:~/poscars_export "$FMAFM_DATA_DIR/poscars"
```

## E. Descritores estruturais (local)

```bash
python src/dataset/extrai_descritores_estruturais.py
```

- Entrada: `poscars/POSCAR_*` + `dataset_ml_multipolos_pronto.csv`.
- Saída: `dataset_ml_multipolos_com_estrutura.csv` (adiciona `ExchPath_*`, `CoordFP_*`, `Simetria_*`).
- Tempo: o `CrystalNN` por sítio é a parte mais lenta (depende da máquina; rode uma amostra pequena antes, ex.: `arquivos[:10]`). Os *warnings* "No oxidation states specified" / "cannot locate an appropriate radius" são esperados (ADR-006).
- Parâmetros a ajustar no topo do script: `ELEMENTOS_MAGNETICOS` e `RAIO_CORTE_MM` (4,0 Å).

## F. Descritores composicionais (local)

```bash
python src/dataset/adiciona_element_property.py
```

- Entrada: o CSV do passo E (usa só a coluna `Sistema`, a fórmula química).
- Saída: `dataset_ml_multipolos_com_estrutura_e_composicao.csv`.
- Não precisa de POSCAR. Roda em segundos.

## G. Validação

```bash
python src/utils/validar_dataset.py
```

Falha (código de saída 1) se encontrar: células convertidas em data, valores absurdos (|x| > 1e6), IDs duplicados, `Target_GS` inconsistente com `GS`, colunas obrigatórias ausentes. Também informa a proporção de NaN por bloco (ex.: ≈ 42 % das amostras não têm nenhum caminho de exchange M–X–M, `ExchPath_NumPares = 0`).

## H. Inputs para o CGCNN (grafo de cristal) — opcional, próxima etapa

```bash
python src/gnn/prepara_inputs_cgcnn.py --poscars "$FMAFM_DATA_DIR/poscars" --out "$FMAFM_DATA_DIR/cgcnn_root"
cp <repo-do-cgcnn>/data/sample-regression/atom_init.json "$FMAFM_DATA_DIR/cgcnn_root/"
```

Gera um `.cif` por material, `id_prop.csv` (`ID,label`, sem cabeçalho; label 0 = FM, 1 = AFM) e `cv_folds.csv` (folds idênticos aos da CV do XGBoost, para comparação pareada). Detalhes e plano de treino em [`08_handoff_cluster.md`](08_handoff_cluster.md).

> Nota: **a geração dos inputs do VASP** (`INCAR`, `KPOINTS`, `POTCAR`, DFT+U) **não está documentada aqui** — o script que faz isso ainda precisa ser versionado (ver lista abaixo).

## Scripts ainda não versionados

Para o repositório ficar reproduzível de ponta a ponta, falta adicionar (em `src/upstream/` ou similar):

- [ ] cálculo dos multipolos a partir do C2DB (raio de plateau `Rmax`, cargas formais);
- [ ] filtros de triagem (paridade, divergência local, limiar 1e-5 no momento magnético);
- [ ] geração dos Hamiltonianos efetivos;
- [ ] geração dos inputs VASP (`pymatgen` + VASPKIT) e `INCAR` usado (DFT+U, `SYMPREC`);
- [ ] scripts SLURM (`submit_*.slurm`) e lista de retentativas;
- [ ] `extrair_magmom_sem_leakage.py` (gera `magmom_processado_cluster.csv`);
- [ ] script de classificação/auditoria (cálculo do ΔEf, `GS`, tabelas de resultados e de troubleshooting);
- [ ] montagem do `dataset_ml_multipolos_pronto.csv`.

## Problemas comuns

| Sintoma | Causa | Solução |
|---|---|---|
| `TypeError: ... datetime.datetime and float` | dataset passou pelo Excel | usar o CSV original; rodar `validar_dataset.py` |
| `ValueError: ... int64 and object columns for key 'ID'` | tipos diferentes no merge | converter ambos para `str` (já feito nos scripts) |
| `BaseFeaturizer.featurize_dataframe() got an unexpected keyword argument 'n_jobs'` | `n_jobs` não é argumento de `featurize_dataframe` | usar `featurizer.set_n_jobs(1)` (já feito) |
| `OpenBLAS ... Memory allocation failed` ao rodar o matminer | `multiprocessing` com *spawn* no Windows | `set_n_jobs(1)` (já feito) |
| CV devolvendo `nan` em todos os folds | `n_jobs=-1` no `cross_val_score` + `n_jobs=-1` no XGBoost | XGBoost com `n_jobs=1` dentro de CV (já feito) |
| `scp: No such file or directory` | script de coleta ainda não rodou / pasta em outro lugar | conferir `ls ~/poscars_export` no cluster |
| LIME: `scale parameter must be positive` | incompatibilidade `lime` × `scipy` (reproduzida com dados sintéticos) | o script segue sem LIME (opcional) |
