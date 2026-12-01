import os
import pandas as pd
import numpy as np
import shap

from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("FMAFM_DATA_DIR", os.path.join(os.getcwd(), "data"))  # pasta dos CSVs (defina FMAFM_DATA_DIR para mudar)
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
    n_jobs=1,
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


print("Carregando dataset...")
df = pd.read_csv(CSV_NOVO, sep=';')
df = engenharia_features(df)

colunas_ignorar = ['ID', 'ID_x', 'ID_y', 'Sistema', 'GS', 'Target_GS']
colunas_ignorar = [c for c in colunas_ignorar if c in df.columns]
features = [c for c in df.columns if c not in colunas_ignorar]

X = pd.get_dummies(df[features], drop_first=True)
y = df['Target_GS']
print(f"{X.shape[0]} amostras, {X.shape[1]} features")

# ---------------------------------------------------------------------------
# 1. Ranking de importância via SHAP (treino único em todos os dados, só
#    para gerar o ranking -- não é a estimativa de performance final)
# ---------------------------------------------------------------------------
print("\nCalculando ranking de importância SHAP...")
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
modelo_ranking = XGBClassifier(**PARAMS_XGB)
modelo_ranking.fit(X_tr, y_tr)

explainer = shap.TreeExplainer(modelo_ranking)
shap_values = explainer(X_te)
importancia = np.abs(shap_values.values).mean(axis=0)

ranking = pd.Series(importancia, index=X.columns).sort_values(ascending=False)

# ---------------------------------------------------------------------------
# 2. Testar diferentes tamanhos de subconjunto (top-K por importância) via CV
# ---------------------------------------------------------------------------
tamanhos = [30, 50, 75, 100, 150, 200, 300, X.shape[1]]
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)

resultados = []
print("\nTestando estabilidade por tamanho de subconjunto de features...")
for k in tamanhos:
    k = min(k, X.shape[1])
    top_features = ranking.head(k).index.tolist()
    X_sub = X[top_features]

    scores = cross_val_score(
        XGBClassifier(**PARAMS_XGB), X_sub, y, cv=cv, scoring='f1_weighted'
    )
    resultados.append({
        'n_features': k,
        'f1_media': scores.mean(),
        'f1_std': scores.std(),
        'f1_min': scores.min(),
        'f1_max': scores.max(),
    })
    print(f"  top-{k:>4}: F1 = {scores.mean():.4f} +/- {scores.std():.4f} "
          f"(min={scores.min():.4f}, max={scores.max():.4f})")

df_resultados = pd.DataFrame(resultados)
print("\n" + "=" * 60)
print("RESUMO")
print("=" * 60)
print(df_resultados.to_string(index=False))

melhor = df_resultados.loc[df_resultados['f1_min'].idxmax()]
print(f"\nMelhor 'pior caso' (maior f1_min): top-{int(melhor['n_features'])} features "
      f"(F1 = {melhor['f1_media']:.4f} +/- {melhor['f1_std']:.4f}, min={melhor['f1_min']:.4f})")

caminho_ranking = os.path.join(DATA_DIR, "ranking_shap_completo.csv")
ranking.to_csv(caminho_ranking, header=['importancia_shap'])
print(f"\nRanking completo de importância salvo em: {caminho_ranking}")

caminho_resultados = os.path.join(DATA_DIR, "resultados_selecao_features.csv")
df_resultados.to_csv(caminho_resultados, index=False)
print(f"Resultados por tamanho salvos em: {caminho_resultados}")
