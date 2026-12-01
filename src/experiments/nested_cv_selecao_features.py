import os
import pandas as pd
import numpy as np
import shap

from sklearn.model_selection import RepeatedStratifiedKFold
from xgboost import XGBClassifier
from sklearn.metrics import f1_score

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("FMAFM_DATA_DIR", os.path.join(os.getcwd(), "data"))  # pasta dos CSVs (defina FMAFM_DATA_DIR para mudar)
CSV_NOVO = os.path.join(DATA_DIR, "dataset_ml_multipolos_com_estrutura_e_composicao.csv")
CSV_RANKING_GLOBAL = os.path.join(DATA_DIR, "ranking_shap_completo.csv")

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


def categoria(nome):
    if nome.startswith('ExchPath_') or nome.startswith('CoordFP_') or nome.startswith('Simetria_'):
        return 'Estrutural (POSCAR)'
    if nome.startswith('MagpieData'):
        return 'Composicional (Magpie)'
    return 'Multipolar / outro'


print("Carregando dataset...")
df = pd.read_csv(CSV_NOVO, sep=';')
df = engenharia_features(df)

colunas_ignorar = ['ID', 'ID_x', 'ID_y', 'Sistema', 'GS', 'Target_GS']
colunas_ignorar = [c for c in colunas_ignorar if c in df.columns]
features = [c for c in df.columns if c not in colunas_ignorar]

X = pd.get_dummies(df[features], drop_first=True)
y = df['Target_GS'].values
print(f"{X.shape[0]} amostras, {X.shape[1]} features")

# ---------------------------------------------------------------------------
# 0. Mostrar composição das top-30 do ranking global (só para inspeção/relatório
#    -- não é usado na validação abaixo, que refaz o ranking por fold)
# ---------------------------------------------------------------------------
try:
    ranking_global = pd.read_csv(CSV_RANKING_GLOBAL, index_col=0).iloc[:, 0]
    top30_global = ranking_global.head(30)
    print("\nTop-30 do ranking global (referência, com viés de seleção):")
    for nome, val in top30_global.items():
        print(f"  [{categoria(nome):<20}] {nome:<45} {val:.4f}")
    print("\nComposição das top-30 globais:")
    print(pd.Series([categoria(n) for n in top30_global.index]).value_counts())
except FileNotFoundError:
    print(f"[AVISO] {CSV_RANKING_GLOBAL} não encontrado, pulando essa parte.")

# ---------------------------------------------------------------------------
# 1. Validação com CV ANINHADA: para cada fold, a seleção de features usa
#    SÓ o treino daquele fold -- sem vazamento do teste para a seleção.
# ---------------------------------------------------------------------------
tamanhos_k = [50, 75, 100, 150, 200, 300]
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)  # 25 folds

splits = list(cv.split(X, y))
resultados_aninhados = {k: [] for k in tamanhos_k}

print(f"\nRodando CV aninhada ({len(splits)} folds x {len(tamanhos_k)} tamanhos de K)...")
for i, (idx_tr, idx_te) in enumerate(splits):
    X_tr, X_te = X.iloc[idx_tr], X.iloc[idx_te]
    y_tr, y_te = y[idx_tr], y[idx_te]

    # ranking de importância usando SÓ o treino deste fold
    modelo_rank = XGBClassifier(**PARAMS_XGB)
    modelo_rank.fit(X_tr, y_tr)
    explainer = shap.TreeExplainer(modelo_rank)
    shap_vals = explainer(X_tr)
    importancia_fold = pd.Series(np.abs(shap_vals.values).mean(axis=0), index=X.columns)
    importancia_fold = importancia_fold.sort_values(ascending=False)

    for k in tamanhos_k:
        top_k = importancia_fold.head(k).index.tolist()
        modelo_final = XGBClassifier(**PARAMS_XGB)
        modelo_final.fit(X_tr[top_k], y_tr)
        y_pred = modelo_final.predict(X_te[top_k])
        f1 = f1_score(y_te, y_pred, average='weighted')
        resultados_aninhados[k].append(f1)

    if (i + 1) % 5 == 0:
        print(f"  fold {i + 1}/{len(splits)} concluído")

print("\n" + "=" * 60)
print("RESULTADO -- CV ANINHADA (sem viés de seleção)")
print("=" * 60)
linhas = []
for k in tamanhos_k:
    scores = np.array(resultados_aninhados[k])
    linhas.append({
        'n_features': k,
        'f1_media': scores.mean(),
        'f1_std': scores.std(),
        'f1_min': scores.min(),
        'f1_max': scores.max(),
    })
    print(f"  top-{k:>3}: F1 = {scores.mean():.4f} +/- {scores.std():.4f} "
          f"(min={scores.min():.4f}, max={scores.max():.4f})")

df_resultado = pd.DataFrame(linhas)
melhor = df_resultado.loc[df_resultado['f1_media'].idxmax()]
print(f"\nMelhor média (CV aninhada): top-{int(melhor['n_features'])} "
      f"(F1 = {melhor['f1_media']:.4f} +/- {melhor['f1_std']:.4f})")

caminho_saida = os.path.join(DATA_DIR, "resultados_cv_aninhada.csv")
df_resultado.to_csv(caminho_saida, index=False)
print(f"\nResultados salvos em: {caminho_saida}")
