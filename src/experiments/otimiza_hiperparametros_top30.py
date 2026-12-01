import os
import pandas as pd
import numpy as np
import optuna

from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from xgboost import XGBClassifier
import shap

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("FMAFM_DATA_DIR", os.path.join(os.getcwd(), "data"))  # pasta dos CSVs (defina FMAFM_DATA_DIR para mudar)
CSV_NOVO = os.path.join(DATA_DIR, "dataset_ml_multipolos_com_estrutura.csv")
N_FEATURES = 30
N_TRIALS_OPTUNA = 100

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

X_completo = pd.get_dummies(df[features], drop_first=True)
y = df['Target_GS'].values
print(f"{X_completo.shape[0]} amostras, {X_completo.shape[1]} features (antes da seleção)")

# ---------------------------------------------------------------------------
# 1. Fixar as top-30 features usando um ranking SHAP feito só no treino
#    (80%), guardando 20% intocado para a avaliação final honesta
# ---------------------------------------------------------------------------
X_train_full, X_holdout, y_train_full, y_holdout = train_test_split(
    X_completo, y, test_size=0.2, random_state=42, stratify=y
)

params_base = dict(
    n_estimators=300, max_depth=7, learning_rate=0.0158, subsample=0.75,
    colsample_bytree=0.92, gamma=0.32, min_child_weight=4,
    reg_alpha=0.0028, reg_lambda=0.0166, eval_metric='logloss',
    random_state=42, n_jobs=1,
)
modelo_rank = XGBClassifier(**params_base)
modelo_rank.fit(X_train_full, y_train_full)
explainer = shap.TreeExplainer(modelo_rank)
shap_vals = explainer(X_train_full)
importancia = pd.Series(np.abs(shap_vals.values).mean(axis=0), index=X_completo.columns)
top_features = importancia.sort_values(ascending=False).head(N_FEATURES).index.tolist()

print(f"\nTop-{N_FEATURES} features fixadas (via treino, holdout de 20% intocado):")
for f in top_features:
    print(f"  {f}")

X_train = X_train_full[top_features]
X_test_holdout = X_holdout[top_features]

# ---------------------------------------------------------------------------
# 2. Busca Optuna, otimizando F1 médio de CV DENTRO do treino (nunca toca o holdout)
# ---------------------------------------------------------------------------
cv_busca = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)  # 15 folds, mais rápido para a busca


def objetivo(trial):
    params = dict(
        n_estimators=trial.suggest_int('n_estimators', 100, 600),
        max_depth=trial.suggest_int('max_depth', 2, 8),
        learning_rate=trial.suggest_float('learning_rate', 0.005, 0.2, log=True),
        subsample=trial.suggest_float('subsample', 0.5, 1.0),
        colsample_bytree=trial.suggest_float('colsample_bytree', 0.5, 1.0),
        gamma=trial.suggest_float('gamma', 0.0, 1.0),
        min_child_weight=trial.suggest_int('min_child_weight', 1, 15),
        reg_alpha=trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
        reg_lambda=trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
        eval_metric='logloss',
        random_state=42,
        n_jobs=1,
    )
    scores = cross_val_score(
        XGBClassifier(**params), X_train, y_train_full, cv=cv_busca, scoring='f1_weighted'
    )
    return scores.mean()


print(f"\nRodando Optuna ({N_TRIALS_OPTUNA} trials) sobre as {N_FEATURES} features fixadas...")
study = optuna.create_study(direction='maximize')
study.optimize(objetivo, n_trials=N_TRIALS_OPTUNA, show_progress_bar=True)

print(f"\nMelhor F1 (CV interna, busca): {study.best_value:.4f}")
print("Melhores hiperparâmetros encontrados:")
for k, v in study.best_params.items():
    print(f"  {k}: {v}")

# ---------------------------------------------------------------------------
# 3. Avaliação final: CV completa (5x10) sobre o TREINO com os hiperparâmetros
#    novos, e depois checagem única no holdout nunca visto
# ---------------------------------------------------------------------------
melhores_params = dict(study.best_params)
melhores_params.update(dict(eval_metric='logloss', random_state=42, n_jobs=1))

cv_final = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
scores_finais = cross_val_score(
    XGBClassifier(**melhores_params), X_train, y_train_full, cv=cv_final, scoring='f1_weighted'
)
print("\n" + "=" * 60)
print("RESULTADO FINAL")
print("=" * 60)
print(f"CV completa (5x10) no treino, hiperparâmetros re-otimizados:")
print(f"  F1 = {scores_finais.mean():.4f} +/- {scores_finais.std():.4f} "
      f"(min={scores_finais.min():.4f}, max={scores_finais.max():.4f})")

modelo_teste = XGBClassifier(**melhores_params)
modelo_teste.fit(X_train, y_train_full)
from sklearn.metrics import f1_score, classification_report
y_pred_holdout = modelo_teste.predict(X_test_holdout)
f1_holdout = f1_score(y_holdout, y_pred_holdout, average='weighted')
print(f"\nChecagem única no holdout de 20% nunca visto: F1 = {f1_holdout:.4f}")
print(classification_report(y_holdout, y_pred_holdout, target_names=['FM (0)', 'AFM (1)'], digits=4))

df_top = pd.DataFrame({'feature': top_features})
df_top.to_csv(os.path.join(DATA_DIR, "top30_features_finais.csv"), index=False)
print(f"\nLista das {N_FEATURES} features salvas em: {os.path.join(DATA_DIR, 'top30_features_finais.csv')}")

import json
with open(os.path.join(DATA_DIR, "melhores_hiperparametros.json"), 'w') as f:
    json.dump(study.best_params, f, indent=2)
print(f"Melhores hiperparâmetros salvos em: {os.path.join(DATA_DIR, 'melhores_hiperparametros.json')}")
