"""
teste_rotulos_corrigidos_inverteu.py

Testa a correcao dos 255 rotulos 'INVERTEU' usando a coluna 'Convergido' de tabela_resumo.txt
(226 INVERTEU (AFM->FM) -> FM=0; 29 INVERTEU (FM->AFM) -> AFM=1) nos mesmos 50 folds de cv_folds.csv.
"""
import os
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import f1_score, roc_auc_score
from xgboost import XGBClassifier

from fusao_xgboost_cgcnn import PARAMS_XGB, engenharia_features
from diagnostico_delta_ef_e_colapsos import (
    carregar_relatorios_dft, selecionar_top_k_fast, DATA_GKA_V2, CGCNN_ROOT, OUT_DIR,
)

warnings.filterwarnings("ignore")
CAMPEAS = [
    "ELEC_Zval_por_atomo", "OXI_spin_hund_ion_M", "GKA2_ratio_d2_d1_MM",
    "GKA2_desvio_90_mean", "GKA2_espessura_z_MX", "ELEC_gap_X_weighted",
    "GKA2_frac_ang_90", "GKA2_frac_ang_180",
]


def f1w(y, p):
    return f1_score(y, (p >= 0.5).astype(int), average="weighted")


def main():
    t0 = time.time()
    df = pd.read_csv(DATA_GKA_V2, sep=";")
    df["ID"] = df["ID"].astype(str)
    folds = pd.read_csv(os.path.join(CGCNN_ROOT, "cv_folds.csv"), sep=None, engine="python")
    folds["ID"] = folds["ID"].astype(str)
    fcols = [f"r{r}" for r in range(10)]
    df = df.merge(folds[["ID"] + fcols], on="ID", how="inner")

    _, _, res_map = carregar_relatorios_dft()
    alerta = df["ID"].map(lambda x: res_map.get(x, {}).get("Alerta_Resumo", "")).values
    conv = df["ID"].map(lambda x: res_map.get(x, {}).get("Convergido_Resumo", "")).values

    y_orig = df["Target_GS"].values.astype(int)
    y_corr = y_orig.copy()
    mask_inv = np.array(["INVERTEU" in a for a in alerta])
    for i in np.where(mask_inv)[0]:
        if conv[i] == "FM":
            y_corr[i] = 0
        elif conv[i] == "AFM":
            y_corr[i] = 1

    print(f"Total={len(df)} | Alterados={int((y_orig != y_corr).sum())} | AFM orig={y_orig.mean():.3f} -> corr={y_corr.mean():.3f}")

    X = engenharia_features(df)
    drop = {"ID", "Target_GS", "target", "GS", "Sistema", "Layer_Group", "convertido"} | set(fcols)
    X = X.drop(columns=[c for c in X.columns if c in drop], errors="ignore")
    X = X.select_dtypes(include=[np.number, bool]).astype(float)
    c_gka1 = [c for c in X.columns if c.startswith("GKA_")]
    c_v2 = [c for c in X.columns if c.startswith(("ELEC_", "OXI_", "GKA2_"))]
    c_orig = [c for c in X.columns if c not in c_gka1 and c not in c_v2]
    camp = [c for c in CAMPEAS if c in X.columns]
    X_c = X[c_orig + c_gka1 + camp]

    P = dict(PARAMS_XGB)
    P["n_jobs"] = 8
    rows = []
    for r in range(10):
        t_rep = time.time()
        fr = df[f"r{r}"].values
        for f in range(5):
            va = np.where(fr == f)[0]
            tr = np.where(fr != f)[0]
            seed = 42 + r * 10 + f

            top_o = selecionar_top_k_fast(X_c.iloc[tr], y_orig[tr], k=52, seed=seed)
            mo = XGBClassifier(**{**P, "random_state": seed}).fit(X_c.iloc[tr][top_o], y_orig[tr])
            po = mo.predict_proba(X_c.iloc[va][top_o])[:, 1]

            top_c = selecionar_top_k_fast(X_c.iloc[tr], y_corr[tr], k=52, seed=seed)
            mc = XGBClassifier(**{**P, "random_state": seed}).fit(X_c.iloc[tr][top_c], y_corr[tr])
            pc = mc.predict_proba(X_c.iloc[va][top_c])[:, 1]

            rows.append({
                "rep": r, "fold": f,
                "f1_orig": f1w(y_orig[va], po), "auc_orig": roc_auc_score(y_orig[va], po),
                "f1_corr": f1w(y_corr[va], pc), "auc_corr": roc_auc_score(y_corr[va], pc),
            })
        d = pd.DataFrame([x for x in rows if x["rep"] == r])
        print(f"  [r{r} {time.time()-t_rep:.0f}s] orig={d.f1_orig.mean():.4f} | corr={d.f1_corr.mean():.4f}")

    res = pd.DataFrame(rows)
    t, p = ttest_rel(res.f1_corr, res.f1_orig)
    print("\n" + "=" * 90)
    print(f"Rotulos originais (2153) : F1 = {res.f1_orig.mean()*100:.2f}% +/- {res.f1_orig.std(ddof=1)*100:.2f}% | AUC = {res.auc_orig.mean():.4f}")
    print(f"INVERTEU -> Convergido   : F1 = {res.f1_corr.mean()*100:.2f}% +/- {res.f1_corr.std(ddof=1)*100:.2f}% | AUC = {res.auc_corr.mean():.4f}")
    print(f"Diferenca: {(res.f1_corr.mean()-res.f1_orig.mean())*100:+.2f} pp (t={t:+.3f}, p={p:.5f}, vit={(res.f1_corr>res.f1_orig).sum()}/50)")
    print(f"Tempo total: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
