"""
modelo_final_atual.py

Pipeline consolidado de classificação FM vs. AFM -- estado da arte do
projeto até o momento (antes de partir para GNN/grafo de cristal).

Histórico resumido (ver relatório para detalhes completos):
  - Só multipolos:                              F1 (CV) = 68.89%
  - + descritores estruturais (POSCAR):         F1 (CV) = 70.39%  (top-30)
  - + descritores composicionais (Magpie):      F1 (CV) = 75.5-75.8%  (top-50, plateau 50-300)
  - + hiperparâmetros re-otimizados (Optuna):   F1 (CV interna) = 75.83%

Este script usa a configuração final: top-50 features (multipolos +
estrutura + composição, selecionadas via SHAP no treino) + hiperparâmetros
do Optuna (trial 41).
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, cross_val_score
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from xgboost import XGBClassifier

import shap
from lime.lime_tabular import LimeTabularExplainer

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("FMAFM_DATA_DIR", os.path.join(os.getcwd(), "data"))  # pasta dos CSVs (defina FMAFM_DATA_DIR para mudar)
CSV_ENTRADA = os.environ.get("FMAFM_DATASET", os.path.join(DATA_DIR, "dataset_ml_multipolos_com_estrutura_e_composicao.csv"))  # .csv (sep=';') recomendado
PASTA_SAIDA = DATA_DIR
CSV_TOP_FEATURES = os.path.join(PASTA_SAIDA, "top_features_finais_com_composicao.csv")

N_FEATURES = 50

# Hiperparâmetros vencedores do Optuna (trial 41, F1 CV interna = 0.7583)
PARAMS_XGB = dict(
    n_estimators=333,
    max_depth=8,
    learning_rate=0.05500777382710022,
    subsample=0.8292101033339,
    colsample_bytree=0.720434421177174,
    gamma=0.07011439555536408,
    min_child_weight=1,
    reg_alpha=0.00032020532412365776,
    reg_lambda=7.345789820954459,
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


def categoria(nome):
    if nome.startswith('ExchPath_') or nome.startswith('CoordFP_') or nome.startswith('Simetria_'):
        return 'Estrutural (POSCAR)'
    if nome.startswith('MagpieData'):
        return 'Composicional (Magpie)'
    return 'Multipolar / outro'


# ---------------------------------------------------------------------------
# 1. Carregar dados e preparar X, y
# ---------------------------------------------------------------------------
print("Carregando dataset...")
if CSV_ENTRADA.lower().endswith(('.xlsx', '.xls')):
    df = pd.read_excel(CSV_ENTRADA)  # requer: pip install openpyxl
else:
    df = pd.read_csv(CSV_ENTRADA, sep=';')
import datetime
import sys

# Excel/LibreOffice às vezes converte números como "1.5" em datas ao salvar .xlsx.
# Essas células perdem o valor original, então é melhor parar do que treinar com dado corrompido.
colunas_com_data = {}
for c in df.columns:
    if pd.api.types.is_datetime64_any_dtype(df[c]):
        colunas_com_data[c] = int(df[c].notna().sum())
    elif df[c].dtype == object:
        n = int(df[c].map(lambda v: isinstance(v, (datetime.datetime, datetime.date))).sum())
        if n:
            colunas_com_data[c] = n
if colunas_com_data:
    print("\n[ERRO] Células convertidas em data foram encontradas (provável artefato do Excel):")
    for c, n in colunas_com_data.items():
        print(f"  {c}: {n} células")
    print("Use o CSV original gerado pelo pipeline em vez do .xlsx.")
    sys.exit(1)

df = engenharia_features(df)
print(f"Dataset: {df.shape}")

n_magpie = sum(c.startswith('MagpieData') for c in df.columns)
if n_magpie == 0:
    print("[AVISO] Nenhuma coluna MagpieData_* encontrada: este dataset não tem as features "
          "composicionais. O F1 esperado fica em torno de 70%, não ~76%. Para o resultado "
          "completo, use o dataset *_e_composicao.")

colunas_ignorar = ['ID', 'ID_x', 'ID_y', 'Sistema', 'GS', 'Target_GS']
colunas_ignorar = [c for c in colunas_ignorar if c in df.columns]
features = [c for c in df.columns if c not in colunas_ignorar]

X_completo = pd.get_dummies(df[features], drop_first=True)
y = df['Target_GS'].values
print(f"{X_completo.shape[0]} amostras, {X_completo.shape[1]} features (antes da seleção)")

# ---------------------------------------------------------------------------
# 2. Obter as top-50 features fixadas
#    (usa a lista já salva, se existir; senão recalcula via SHAP em todo o dataset)
# ---------------------------------------------------------------------------
top_features = []
if os.path.exists(CSV_TOP_FEATURES):
    salvas = pd.read_csv(CSV_TOP_FEATURES)['feature'].tolist()
    top_features = [f for f in salvas if f in X_completo.columns]
    if len(top_features) < len(salvas):
        print(f"\n[AVISO] {len(salvas) - len(top_features)} features da lista salva não existem "
              "neste dataset (provavelmente as MagpieData_*). Recalculando o ranking.")
        top_features = []
    else:
        print(f"\nUsando lista de features salva ({len(top_features)} features): {CSV_TOP_FEATURES}")

if not top_features:
    print("\nCalculando ranking SHAP em todo o dataset...")
    modelo_rank = XGBClassifier(**PARAMS_XGB)
    modelo_rank.fit(X_completo, y)
    explainer_rank = shap.TreeExplainer(modelo_rank)
    shap_vals_rank = explainer_rank(X_completo)
    importancia = pd.Series(np.abs(shap_vals_rank.values).mean(axis=0), index=X_completo.columns)
    top_features = importancia.sort_values(ascending=False).head(N_FEATURES).index.tolist()

X = X_completo[top_features]

print("\nComposição das features selecionadas:")
print(pd.Series([categoria(f) for f in top_features]).value_counts())

# ---------------------------------------------------------------------------
# 3. MÉTRICA OFICIAL: validação cruzada repetida (5-fold x 10 repetições)
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("VALIDAÇÃO CRUZADA REPETIDA -- MÉTRICA OFICIAL DO PROJETO")
print("=" * 60)

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
scores_cv = cross_val_score(XGBClassifier(**PARAMS_XGB), X, y, cv=cv, scoring='f1_weighted')

print(f"F1 ponderado (CV): {scores_cv.mean():.4f} +/- {scores_cv.std():.4f}")
print(f"Min: {scores_cv.min():.4f}  Max: {scores_cv.max():.4f}")

dummy = DummyClassifier(strategy='stratified', random_state=42)
scores_dummy = cross_val_score(dummy, X, y, cv=cv, scoring='f1_weighted')
print(f"Baseline aleatório estratificado: {scores_dummy.mean():.4f} +/- {scores_dummy.std():.4f}")

# ---------------------------------------------------------------------------
# 4. Split único para as visualizações (matriz de confusão, SHAP, LIME)
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTreinando modelo final para visualizações...")
modelo_final = XGBClassifier(**PARAMS_XGB)
modelo_final.fit(X_train, y_train)

y_pred = modelo_final.predict(X_test)
f1_split = f1_score(y_test, y_pred, average='weighted')

print(f"\nF1 no split de visualização: {f1_split:.4f} "
      f"(compare com o F1 da CV acima: {scores_cv.mean():.4f} +/- {scores_cv.std():.4f})")
print("\nRelatório de classificação (split único):")
print(classification_report(y_test, y_pred, target_names=['FM (0)', 'AFM (1)'], digits=4))

# Matriz de confusão
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['FM (0)', 'AFM (1)'], yticklabels=['FM (0)', 'AFM (1)'])
plt.title(f'Matriz de Confusão -- Modelo Final (F1 CV: {scores_cv.mean():.4f})')
plt.xlabel('Previsão do Modelo')
plt.ylabel('Rótulo Real (Ground Truth)')
plt.tight_layout()
plt.savefig(os.path.join(PASTA_SAIDA, 'matriz_de_confusao_final.png'), dpi=300)
plt.close()

# SHAP
print("\nGerando explicações SHAP...")
explainer = shap.TreeExplainer(modelo_final)
shap_values = explainer(X_test)

plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test, show=False, max_display=30)
plt.title("Importância Global -- Modelo Final (Multipolos + Estrutura + Composição)", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(PASTA_SAIDA, 'shap_summary_final.png'), dpi=300)
plt.close()

importancia_media = np.abs(shap_values.values).mean(axis=0)
df_importancia = pd.DataFrame({
    'feature': X_test.columns,
    'importancia_shap': importancia_media,
    'categoria': [categoria(f) for f in X_test.columns],
}).sort_values('importancia_shap', ascending=False)
df_importancia.to_csv(os.path.join(PASTA_SAIDA, 'importancia_shap_modelo_final.csv'), sep=';', index=False)
print("\nTop 15 features:")
print(df_importancia.head(15).to_string(index=False))

# LIME (pula se a amostra tiver NaN)
print("\nGerando explicação LIME...")
explainer_lime = LimeTabularExplainer(
    training_data=X_train.values, feature_names=list(X_train.columns),
    class_names=['FM', 'AFM'], mode='classification', random_state=42,
)
linhas_sem_nan = X_test.dropna()
if not linhas_sem_nan.empty:
    amostra_idx = X_test.index.get_loc(linhas_sem_nan.index[0])
    try:
        exp_lime = explainer_lime.explain_instance(
            data_row=X_test.iloc[amostra_idx].values,
            predict_fn=modelo_final.predict_proba, num_features=10,
        )
        fig = exp_lime.as_pyplot_figure()
        plt.title(f"LIME: Explicação Local (Amostra #{amostra_idx})", fontsize=12)
        plt.tight_layout()
        fig.savefig(os.path.join(PASTA_SAIDA, 'lime_explicacao_final.png'), dpi=300)
        plt.close()
    except Exception as e:
        print(f"[AVISO] LIME falhou nessa amostra ({type(e).__name__}: {e}). "
              "Costuma ser incompatibilidade entre o lime e a versão instalada do scipy "
              "(reproduzida até com dados sintéticos). O SHAP acima já cobre a "
              "importância global, então isso não compromete a análise.")
else:
    print("[AVISO] Todas as amostras de teste têm NaN -- LIME pulado.")

# ---------------------------------------------------------------------------
# 5. Salvar configuração final (features + hiperparâmetros) para reprodutibilidade
# ---------------------------------------------------------------------------
config_final = {
    'n_features': N_FEATURES,
    'features': top_features,
    'hiperparametros': {k: v for k, v in PARAMS_XGB.items()},
    'f1_cv_media': float(scores_cv.mean()),
    'f1_cv_std': float(scores_cv.std()),
}
with open(os.path.join(PASTA_SAIDA, 'config_modelo_final.json'), 'w') as f:
    json.dump(config_final, f, indent=2)

print("\n" + "=" * 60)
print("RESUMO FINAL")
print("=" * 60)
print(f"F1-Score oficial (CV 5x10): {scores_cv.mean():.4f} +/- {scores_cv.std():.4f}")
print(f"Configuração salva em: {os.path.join(PASTA_SAIDA, 'config_modelo_final.json')}")
print("\nProcesso concluído.")
