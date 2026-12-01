# 08 — Passagem de contexto: escalar no cluster com grafos de cristal (CGCNN)

Documento **autocontido** para iniciar um novo chat (ou um colaborador) na próxima etapa. Cole o conteúdo da seção "Prompt para o novo chat" no início da conversa e anexe, se possível: este arquivo, `docs/03_dicionario_de_dados.md`, `docs/05_resultados_e_validacao.md` e `src/gnn/prepara_inputs_cgcnn.py`.

> Itens marcados **[não verificado]** são suposições que o novo chat deve confirmar com o usuário antes de agir.

## 1. Objetivo da próxima etapa

Treinar um **CGCNN** (rede convolucional em grafo de cristal) no cluster Carbono para classificar FM (0) × AFM (1) a partir **só do POSCAR**, e depois **fundir** o *embedding* aprendido com as features tabulares no XGBoost. O objetivo é superar o baseline abaixo de forma **estatisticamente comprovada** (mesmos folds, teste t pareado), caminhando para F1 ≈ 80 %.

## 2. Estado atual (resumo)

- Dataset: **2.153 materiais** C2DB (995 FM / 1.158 AFM); CSV com ≈ 437 colunas (multipolos + estrutura + composição).
- Modelo atual: XGBoost, 50 features selecionadas por SHAP.
- **Baselines a superar** (F1 ponderado):

| Referência | F1 | Observação |
|---|---|---|
| Só multipolos | 68,9 ± 2,1 % | CV 5×10 |
| Estrutura + multipolos (top-30, CV aninhada) | 70,4 ± 1,9 % | |
| **Multipolos + estrutura + composição (top-50, CV aninhada)** | **≈ 75,6 ± 2,4 %** | número sem viés |
| Configuração final (CV 5×10) | 76,7 ± 1,8 % | levemente otimista |

- O GNN verá **apenas geometria e identidade dos elementos** (sem multipolos, sem MAGMOM). Espera-se que fique **abaixo** do XGBoost sozinho; o ganho provável está na **fusão**.

## 3. Dados e onde estão

| Item | Onde | Observação |
|---|---|---|
| POSCARs (1 por sistema) | cluster: `~/poscars_export/POSCAR_<id>` | 2.410 arquivos **[existência atual a confirmar com `ls`]**; gerados por `src/dataset/collect_poscars.sh` |
| Cálculos DFT | cluster: `~/batches_dft/batch_*/ID_<id>_<fórmula>/SCF_{FM,AFM}_v2/` | layout em `docs/02` |
| Dataset de ML (CSV `;`) | **máquinas locais** (Windows/Fedora) | **não** está no cluster; só `ID` e `Target_GS` são necessários para o CGCNN → `scp` |
| Código | este repositório | `FMAFM_DATA_DIR` define a pasta de dados |

Acesso ao cluster por *jump host* (preencher): `ssh -J <usuario>@<jump-host> <usuario>@<cluster>`.

## 4. Ambiente do cluster (confirmado em 2026-11-28)

- **Acesso SSH (via jump host):** `ssh -J m.yuri@hpc.ufabc.edu.br m.yuri@carbono`
- **POSCARs confirmados:** `/home/m.yuri/poscars_export/POSCAR_<id>`
- **Módulo Conda confirmado:** `module load miniconda3/22.11.1-gcc-12.2.0-qnqpe5k` (ambiente `cgcnn` com Python 3.10).
- **Partições SLURM (`sinfo -o "%P %G %l"`):**
  - **CPU (5 dias):** `grafeno`, `nanotubo`, `fulereno`
  - **GPU:** `metano` (`gpu:a30:2`, 3 dias), `etileno` (`gpu:a40:2` / `gpu:l40s:2`, 1 dia), `benzeno` (`gpu:l40s:4`, 1 dia), `grafite` (`gpu:a30:2` / `gpu:a40:2`, 1 hora)
- **Pipeline GNN pronto em `src/gnn/`:**
  - `prepara_inputs_cgcnn.py`: gera `.cif`, `id_prop.csv`, `cv_folds.csv` e `mag_features.json` (4 features magnéticas por sítio).
  - `train_cv_cgcnn.py`: treina por repetição (`--rep $SLURM_ARRAY_TASK_ID`) nos modos `standard` e `mag` e extrai probabilidades e embeddings Out-of-Fold (`oof_rep_r*.csv`).
  - `fusao_xgboost_cgcnn.py`: avalia a fusão XGBoost + CGCNN OOF e executa o teste *t* pareado.
  - Scripts SLURM prontos em `src/gnn/slurm/01_prep_inputs.slurm`, `02_cgcnn_cv_array.slurm` e `03_fusao_eval.slurm`.

## 5. Plano passo a passo

### 5.1 Preparar o ambiente
```bash
# no cluster
git clone https://github.com/txie-93/cgcnn.git ~/cgcnn
conda create -n cgcnn python=3.9 -y && conda activate cgcnn      # [versões a validar]
conda install pytorch scikit-learn pymatgen pandas -c pytorch -c conda-forge -y
```

### 5.2 Gerar os inputs do CGCNN (script já escrito e testado com dados sintéticos)
```bash
# 1. do PC local: levar o CSV do dataset para o cluster
scp -J <usuario>@<jump-host> dataset_ml_multipolos_com_estrutura_e_composicao.csv <usuario>@<cluster>:~/dados/

# 2. no cluster, a partir da raiz do repositório
python src/gnn/prepara_inputs_cgcnn.py \
    --dataset ~/dados/dataset_ml_multipolos_com_estrutura_e_composicao.csv \
    --poscars ~/poscars_export \
    --out ~/cgcnn_root

# 3. atom_init.json (embedding dos elementos), do repositório do CGCNN
cp ~/cgcnn/data/sample-regression/atom_init.json ~/cgcnn_root/
```
Resultado em `~/cgcnn_root/`: `<ID>.cif`, `id_prop.csv` (`ID,label`, **sem cabeçalho**), `atom_init.json`, `cv_folds.csv`.

- `cv_folds.csv`: colunas `r0 … r9` com o fold (0–4) em que cada material é **teste**, igual à CV `RepeatedStratifiedKFold(5, 10, random_state=42)` dos scripts do XGBoost → permite **comparação pareada**. A coluna `convertido` indica quais materiais geraram CIF.

### 5.3 Treino de referência (sem CV, só para ver se aprende)
```bash
python main.py --task classification --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 \
    --epochs 100 --batch-size 64 ~/cgcnn_root
```
Sem `--disable-cuda` ele usa GPU se houver. Ponto de partida: hiperparâmetros padrão do repositório; ajustar `--atom-fea-len`, `--h-fea-len`, `--n-conv` depois.

### 5.4 Template de job SLURM **[não testado; ajustar partição, módulos e tempo]**
```bash
#!/bin/bash
#SBATCH --job-name=cgcnn_fmafm
#SBATCH --partition=<PARTICAO>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
##SBATCH --gres=gpu:1            # descomente se houver GPU
#SBATCH --time=04:00:00
#SBATCH --output=logs/cgcnn_%j.out

source ~/.bashrc && conda activate cgcnn
cd ~/cgcnn
python main.py --task classification --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 \
    --epochs 100 --batch-size 64 --workers 8 ~/cgcnn_root
```

### 5.5 Avaliação comparável (o que realmente conta)
O `main.py` do CGCNN faz **um split aleatório**. Para comparar com o XGBoost é preciso um *wrapper* que, para cada repetição `r` e fold `k` de `cv_folds.csv`: teste = materiais com `r{r} == k`; validação = ~10 % do restante (estratificado); treino = o resto; treina, prediz o teste e guarda `proba_AFM`. Depois: F1 ponderado por fold e **teste t pareado** contra o XGBoost nos **mesmos** folds (`src/experiments/compara_cv_antigo_vs_novo.py` mostra o padrão). Começar com 1–2 repetições (5–10 treinos) antes das 10.

### 5.6 Fusão com o XGBoost
Extrair o vetor da penúltima camada do CGCNN (saída de `conv_to_fc`/`fc` antes do classificador), **calculado fora-da-amostra** (embedding de cada material vindo de um modelo que **não** o viu no treino) e acrescentá-lo como features ao XGBoost. **Atenção ao vazamento:** usar embeddings treinados no fold de treino para o fold de teste; nunca embeddings treinados com todos os dados.

## 6. Armadilhas já enfrentadas (não repetir)

- **Excel/`.xlsx` corrompe o dataset** (datas, valores ~1e16): trafegar só CSV (`;`). Rodar `src/utils/validar_dataset.py` após qualquer cópia.
- **`ID` é inteiro no CSV e texto nos arquivos** (`POSCAR_<id>`): comparar como `str`.
- **Paralelismo aninhado** dá `nan` silencioso em `cross_val_score` (ADR-011); no matminer usar `set_n_jobs(1)`.
- **LIME** quebra com o `scipy` recente; não depender dele.
- **IDs duplicados entre batches** (20): o coletor mantém o primeiro encontrado.
- **POSCAR de FM = POSCAR de AFM** (verificado): a geometria não vaza o rótulo.

## 7. Decisões já tomadas (não revisitar sem evidência)

Métrica oficial = F1 ponderado em CV 5×10 (ADR-001); sem SMOTE/pesos/limiar (ADR-003); XGBoost com NaN nativo (ADR-004); CSV só (ADR-013). Detalhes em `docs/04_decisoes_de_engenharia.md`.

## 8. Perguntas para o usuário (o novo chat deve fazer antes de começar)

1. Há **GPU** no cluster? Quais partições e limites de tempo?
2. Qual **conda/módulo** de Python/PyTorch está disponível? Há acesso à internet nos nós (para `pip`/`git`)?
3. Os POSCARs em `~/poscars_export` **ainda existem**? (se não, rodar `collect_poscars.sh`).
4. Usar **CGCNN original** ou um fork/implementação moderna (ex.: PyTorch Geometric)? O original é antigo.
5. Incluir os **momentos magnéticos iniciais** como feature de átomo no grafo? (o CGCNN padrão só conhece o elemento; seria uma modificação do `atom_init`/`CIFData`).
6. Qual o **orçamento de tempo** (nº de treinos) para a comparação pareada?

## 9. Critérios de sucesso

- CGCNN sozinho: reportar F1 ± desvio sob os mesmos folds; **não** se espera superar 75 %.
- Fusão (XGBoost + embedding): superar **75,6 %** (CV aninhada) com **p < 0,05** no teste t pareado, sem vazamento do embedding.
- Qualquer resultado: registrar em `docs/05`, atualizar o `CHANGELOG.md` e abrir uma ADR se houver decisão nova.

---

## Prompt para o novo chat (copie e cole)

```
Estou continuando um projeto de ML: classificar FM (0) vs AFM (1) em 2.153 materiais
magnéticos 2D do C2DB. O modelo atual é XGBoost (multipolos + estrutura do POSCAR +
composição Magpie), F1 ponderado ≈ 75,6 ± 2,4 % (CV aninhada) / 76,7 ± 1,8 % (CV 5x10,
levemente otimista); só multipolos dá 68,9 %. Quero subir para o cluster SLURM "Carbono"
(UFABC) e treinar um CGCNN a partir dos POSCARs (~/poscars_export/POSCAR_<id>, 2.410
arquivos), depois fundir o embedding com o XGBoost, comparando nos MESMOS folds
(cv_folds.csv, teste t pareado). Já tenho src/gnn/prepara_inputs_cgcnn.py (gera CIFs,
id_prop.csv sem cabeçalho e cv_folds.csv) testado só com dados sintéticos. Não sei se há GPU,
qual conda/módulo usar nem os limites da fila. Leia o documento de handoff anexo, faça as
perguntas da seção 8 e depois me guie, passo a passo, a: preparar o ambiente, rodar um
treino de referência, escrever o wrapper de CV pareada e extrair embeddings sem vazamento.
Regras: só CSV (nunca Excel); ID como string; n_jobs=1 dentro de CV; F1 ponderado sob CV
é a métrica oficial.
```
