import os
import re
import pandas as pd

from matminer.featurizers.conversions import StrToComposition
from matminer.featurizers.composition import ElementProperty

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("FMAFM_DATA_DIR", os.path.join(os.getcwd(), "data"))  # pasta dos CSVs (defina FMAFM_DATA_DIR para mudar)
CSV_ENTRADA = os.path.join(DATA_DIR, "dataset_ml_multipolos_com_estrutura.csv")
CSV_SAIDA = os.path.join(DATA_DIR, "dataset_ml_multipolos_com_estrutura_e_composicao.csv")
COLUNA_FORMULA = "Sistema"  # ajuste se sua coluna de fórmula química tiver outro nome

# ---------------------------------------------------------------------------
# 1. Carregar dados
# ---------------------------------------------------------------------------
df = pd.read_csv(CSV_ENTRADA, sep=';')
print(f"Dataset carregado: {df.shape}")

if COLUNA_FORMULA not in df.columns:
    raise KeyError(
        f"Coluna '{COLUNA_FORMULA}' não encontrada. Colunas disponíveis: {list(df.columns)}"
    )

# ---------------------------------------------------------------------------
# 2. Converter fórmula química (texto) -> objeto Composition do pymatgen
# ---------------------------------------------------------------------------
print("Convertendo fórmulas em objetos de composição...")
conversor = StrToComposition(target_col_id="composition")
conversor.set_n_jobs(1)
df = conversor.featurize_dataframe(df, COLUNA_FORMULA, ignore_errors=True)

n_falhas_composicao = df["composition"].isna().sum()
if n_falhas_composicao:
    print(f"[AVISO] {n_falhas_composicao} fórmulas não puderam ser interpretadas "
          f"(coluna '{COLUNA_FORMULA}') — confira manualmente essas linhas.")

# ---------------------------------------------------------------------------
# 3. Extrair descritores composicionais (Magpie)
# ---------------------------------------------------------------------------
print("Extraindo descritores composicionais (Magpie)...")
ep_featurizer = ElementProperty.from_preset("magpie")
ep_featurizer.set_n_jobs(1)
df = ep_featurizer.featurize_dataframe(df, col_id="composition", ignore_errors=True)

# renomeia colunas para evitar espaços/parênteses (mais seguro para XGBoost/pandas)
def sanitizar(nome):
    nome = re.sub(r'[^0-9a-zA-Z_]+', '_', nome)
    return nome

df.columns = [sanitizar(c) if c.startswith('MagpieData') else c for c in df.columns]

df = df.drop(columns=["composition"])  # objeto Composition não é serializável em CSV

n_colunas_magpie = sum(c.startswith('MagpieData') for c in df.columns)
print(f"\n{n_colunas_magpie} colunas Magpie adicionadas.")

n_falhas_magpie = df.filter(like='MagpieData').isna().any(axis=1).sum()
print(f"Sistemas com algum NaN em colunas Magpie: {n_falhas_magpie}")

df.to_csv(CSV_SAIDA, sep=';', index=False)
print(f"\nDataset salvo em: {CSV_SAIDA}")
print(f"Shape final: {df.shape}")
