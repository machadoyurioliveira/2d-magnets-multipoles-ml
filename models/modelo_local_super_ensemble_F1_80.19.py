"""
modelo_local_super_ensemble_F1_80.19.py

Modelo Tabular Oficial para execução 100% em PC Local (CPU, zero DFT na inferência).
Arquitetura: Super-Ensemble Multi-Família (XGB_Orig + XGB_GKA1 + XGB_Camp + HistGBM + ExtraTrees)
Desempenho oficial verificado (50 folds, 2.153 materiais corrigidos):
  - F1 Ponderado = 80,19 % +/- 1,54 %
  - ROC-AUC      = 0,8849
  - MCC          = 0,6002

Uso:
  python models/modelo_local_super_ensemble_F1_80.19.py
"""
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, matthews_corrcoef
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "gnn"))

from fusao_xgboost_cgcnn import PARAMS_XGB, engenharia_features
from diagnostico_delta_ef_e_colapsos import selecionar_top_k_fast

DATA_PATH = os.path.join(ROOT, "data", "dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv")
OUT_CSV = os.path.join(ROOT, "results", "modelo_local_super_ensemble_F1_80.19_folds.csv")

CAMPEAS = [
    "ELEC_Zval_por_atomo", "OXI_spin_hund_ion_M", "GKA2_ratio_d2_d1_MM",
    "GKA2_desvio_90_mean", "GKA2_espessura_z_MX", "ELEC_gap_X_weighted",
    "GKA2_frac_ang_90", "GKA2_frac_ang_180",
]


def f1w(y, p):
    return f1_score(y, (p >= 0.5).astype(int), average="weighted")


def mcc(y, p):
    return matthews_corrcoef(y, (p >= 0.5).astype(int))


def main():
    t0 = time.time()
    df = pd.read_csv(DATA_PATH, sep=";")
    df["ID"] = df["ID"].astype(str)
    y = df["Target_GS"].values.astype(int)

    X = engenharia_features(df)
    drop = {
        "ID", "Target_GS", "Target_GS_Original", "target", "GS",
        "Sistema", "Layer_Group", "convertido",
    }
    X = X.drop(columns=[c for c in X.columns if c in drop], errors="ignore")
    X = X.select_dtypes(include=[np.number, bool]).astype(float)

    c_gka1 = [c for c in X.columns if c.startswith("GKA_")]
    c_v2 = [c for c in X.columns if c.startswith(("ELEC_", "OXI_", "GKA2_"))]
    c_orig = [c for c in X.columns if c not in c_gka1 and c not in c_v2]
    camp = [c for c in CAMPEAS if c in X.columns]

    X_o = X[c_orig]
    X_g = X[c_orig + c_gka1]
    X_c = X[c_orig + c_gka1 + camp]

    P = dict(PARAMS_XGB)
    P["n_jobs"] = 4

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    rows = []
    for idx, (tr, va) in enumerate(rskf.split(X, y)):
        r, f = divmod(idx, 5)
        seed = 42 + r * 10 + f

        top_o = selecionar_top_k_fast(X_o.iloc[tr], y[tr], k=50, seed=seed)
        po = XGBClassifier(**{**P, "random_state": seed}).fit(X_o.iloc[tr][top_o], y[tr]).predict_proba(X_o.iloc[va][top_o])[:, 1]

        top_g = selecionar_top_k_fast(X_g.iloc[tr], y[tr], k=50, seed=seed)
        pg = XGBClassifier(**{**P, "random_state": seed}).fit(X_g.iloc[tr][top_g], y[tr]).predict_proba(X_g.iloc[va][top_g])[:, 1]

        top_c = selecionar_top_k_fast(X_c.iloc[tr], y[tr], k=52, seed=seed)
        pc = XGBClassifier(**{**P, "random_state": seed}).fit(X_c.iloc[tr][top_c], y[tr]).predict_proba(X_c.iloc[va][top_c])[:, 1]

        med = X_c.iloc[tr][top_c].median()
        Xtr_i = X_c.iloc[tr][top_c].fillna(med)
        Xva_i = X_c.iloc[va][top_c].fillna(med)

        p_hgb = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.03, max_leaf_nodes=31,
            min_samples_leaf=15, l2_regularization=1.0, random_state=seed,
        ).fit(Xtr_i, y[tr]).predict_proba(Xva_i)[:, 1]

        p_et = ExtraTreesClassifier(
            n_estimators=400, max_features="sqrt", min_samples_leaf=2,
            n_jobs=4, random_state=seed,
        ).fit(Xtr_i, y[tr]).predict_proba(Xva_i)[:, 1]

        p_sup = 0.25 * po + 0.30 * pg + 0.25 * pc + 0.10 * p_hgb + 0.10 * p_et
        yv = y[va]
        rows.append({
            "rep": r, "fold": f,
            "f1_base": f1w(yv, po), "auc_base": roc_auc_score(yv, po), "mcc_base": mcc(yv, po),
            "f1_super": f1w(yv, p_sup), "auc_super": roc_auc_score(yv, p_sup), "mcc_super": mcc(yv, p_sup),
        })
        if (idx + 1) % 10 == 0:
            print(f"Folds concluídos: {idx + 1}/50 ({time.time() - t0:.1f}s)")

    res = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    res.to_csv(OUT_CSV, sep=";", index=False)

    t_stat, p_val = ttest_rel(res["f1_super"], res["f1_base"])
    wins = int((res["f1_super"] > res["f1_base"]).sum())
    print("\n=== MODELO LOCAL PC — SUPER-ENSEMBLE TABULAR (50 FOLDS) ===")
    print(f"Baseline XGB Orig : F1 = {res['f1_base'].mean()*100:.2f}% +/- {res['f1_base'].std()*100:.2f}% | AUC = {res['auc_base'].mean():.4f}")
    print(f"Super-Ensemble PC : F1 = {res['f1_super'].mean()*100:.2f}% +/- {res['f1_super'].std()*100:.2f}% | AUC = {res['auc_super'].mean():.4f} | MCC = {res['mcc_super'].mean():.4f}")
    print(f"Ganho pareado     : +{(res['f1_super'].mean() - res['f1_base'].mean())*100:.2f} pp (t={t_stat:+.3f}, p={p_val:.5f}, vitórias={wins}/50)")
    print(f"Resultados salvos : {OUT_CSV}")


if __name__ == "__main__":
    main()
