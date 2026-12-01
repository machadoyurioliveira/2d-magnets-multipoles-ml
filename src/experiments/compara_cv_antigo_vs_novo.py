import os
import pandas as pd
import numpy as np
from scipy import stats

from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("FMAFM_DATA_DIR", os.path.join(os.getcwd(), "data"))  # pasta dos CSVs (defina FMAFM_DATA_DIR para mudar)
CSV_ANTIGO = os.path.join(DATA_DIR, "dataset_ml_multipolos_pronto.csv")
CSV_NOVO = os.path.join(DATA_DIR, "dataset_ml_multipolos_com_estrutura.csv")

PARAMS_XGB = dict(
    n_estimators=300,
    max_depth=7,
    learning_rate=0.01577861074450017,
    subsample=0.7522694296609498,
    colsample_bytree=0.9171855074758749,
    gamma=0.315264140655732,
    min_child_weight=4,
    reg_alpha=0.002841413649157962,
    reg_lambda=0.01656444798974192,
    eval_metric='logloss',
    random_state=42,
    n_jobs=1,  # evita paralelismo aninhado com o cross_val_score
)

eps = 1e-6


def engenharia_features(df):
    if 'Quadrupolo_YZ' in df.columns:
        df['Razao_Quad_YZ_Mag'] = df['Quadrupolo_YZ'] / (df['MAGMOM_Inicial_Media_Abs'] + eps)
    if 'Octopolo_YYY' in df.columns:
        df['Razao_Oct_YYY_Mag'] = df['Octopolo_YYY'] / (df['MAGMOM_Inicial_Media_Abs'] + eps)
    if 'Dipolo_Mag' in df.columns:
        df['Densidade_Dip_Mag'] = df['Dipolo_Mag'] * df['MAGMOM_Inicial_Soma_Abs']
    if 'Quadrupolo_Mag' in df.columns:
        df['Densidade_Quad_Mag'] = df['Quadrupolo_Mag'] * df['MAGMOM_Inicial_Soma_Abs']
    if 'Octopolo_Mag' in df.columns:
        df['Densidade_Oct_Mag'] = df['Octopolo_Mag'] * df['MAGMOM_Inicial_Soma_Abs']
    if 'Quadrupolo_Mag' in df.columns:
        df['Anisotropia_Relativa_Quad'] = df['Quadrupolo_Mag'] / (df['MAGMOM_Inicial_Soma_Abs'] + eps)
    return df


def preparar_xy(caminho_csv):
    df = pd.read_csv(caminho_csv, sep=';')
    df = engenharia_features(df)

    colunas_ignorar = ['ID', 'ID_x', 'ID_y', 'Sistema', 'GS', 'Target_GS']
    colunas_ignorar = [c for c in colunas_ignorar if c in df.columns]
    features = [c for c in df.columns if c not in colunas_ignorar]

    X = pd.get_dummies(df[features], drop_first=True)
    y = df['Target_GS']
    return df, X, y


print("Carregando dataset ANTIGO (só multipolos)...")
df_antigo, X_antigo, y_antigo = preparar_xy(CSV_ANTIGO)
print(f"  {X_antigo.shape[0]} amostras, {X_antigo.shape[1]} features")

print("Carregando dataset NOVO (multipolos + estrutura)...")
df_novo, X_novo, y_novo = preparar_xy(CSV_NOVO)
print(f"  {X_novo.shape[0]} amostras, {X_novo.shape[1]} features")

if X_antigo.shape[0] != X_novo.shape[0]:
    print(
        f"\n[AVISO] Os dois datasets têm números diferentes de amostras "
        f"({X_antigo.shape[0]} vs {X_novo.shape[0]}). A comparação pareada "
        "fold-a-fold assume a MESMA ordem e MESMAS amostras nos dois — "
        "com contagens diferentes ela não é válida. Rodando mesmo assim "
        "as médias de CV separadas abaixo, mas ignore a parte pareada."
    )

# Mesmo objeto de CV (mesmo random_state) usado nos dois, para que os folds
# sejam comparáveis posição-a-posição quando os datasets têm a mesma ordem
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)

print("\nRodando CV no modelo ANTIGO...")
scores_antigo = cross_val_score(
    XGBClassifier(**PARAMS_XGB), X_antigo, y_antigo, cv=cv, scoring='f1_weighted'
)

print("Rodando CV no modelo NOVO...")
scores_novo = cross_val_score(
    XGBClassifier(**PARAMS_XGB), X_novo, y_novo, cv=cv, scoring='f1_weighted'
)

print("\n" + "=" * 60)
print("RESULTADO")
print("=" * 60)
print(f"ANTIGO (só multipolos):        F1 = {scores_antigo.mean():.4f} +/- {scores_antigo.std():.4f}  (min={scores_antigo.min():.4f}, max={scores_antigo.max():.4f})")
print(f"NOVO (multipolos + estrutura): F1 = {scores_novo.mean():.4f} +/- {scores_novo.std():.4f}  (min={scores_novo.min():.4f}, max={scores_novo.max():.4f})")
print(f"Diferença de médias: {scores_novo.mean() - scores_antigo.mean():+.4f}")

if X_antigo.shape[0] == X_novo.shape[0]:
    # teste t pareado: cada um dos 50 folds do "novo" é comparado com o
    # fold correspondente (mesma posição) do "antigo"
    estat, p_valor = stats.ttest_rel(scores_novo, scores_antigo)
    n_melhoras = (scores_novo > scores_antigo).sum()
    print(f"\nTeste t pareado: estatística={estat:.3f}, p-valor={p_valor:.4f}")
    print(f"Novo superou antigo em {n_melhoras} de {len(scores_novo)} folds")
    if p_valor < 0.05:
        print(">> Diferença estatisticamente significativa (p < 0.05).")
    else:
        print(">> Diferença NÃO é estatisticamente significativa ao nível de 5% — "
              "pode ser ruído, não uma melhora real.")
