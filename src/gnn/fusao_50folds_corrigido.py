"""
fusao_50folds_corrigido.py

Fusao tardia 50 folds (cv_folds.csv, r0..r9) no dataset oficial CORRIGIDO (2.153 materiais):
  - Tabular: Super-Ensemble (XGB_Orig + XGB_GKA1 + XGB_Camp + HistGBM + ExtraTrees)
  - CGCNN Tripla: standard + mag + mag_pool retreinadas em /home/m.yuri/cgcnn_results_corrigido/
  - Fusao: (1-w)*p_tab + w*p_cgcnn (w=0.20 principal + sensibilidade 0.0..0.5)
"""
import os
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import f1_score, roc_auc_score, matthews_corrcoef
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier

from fusao_xgboost_cgcnn import PARAMS_XGB, engenharia_features
from diagnostico_delta_ef_e_colapsos import selecionar_top_k_fast, CGCNN_ROOT, OUT_DIR

warnings.filterwarnings("ignore")
CORR_CSV = "/home/m.yuri/dados/dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv"
CG_CORR_DIR = "/home/m.yuri/cgcnn_results_corrigido"
MODOS = ["standard", "mag", "mag_pool"]
W_MAIN = 0.20
W_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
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
    df = pd.read_csv(CORR_CSV, sep=";")
    df["ID"] = df["ID"].astype(str)
    folds = pd.read_csv(os.path.join(CGCNN_ROOT, "cv_folds.csv"), sep=None, engine="python")
    folds["ID"] = folds["ID"].astype(str)
    fcols = [f"r{r}" for r in range(10)]
    df = df.merge(folds[["ID"] + fcols], on="ID", how="inner")
    assert len(df) == 2153, len(df)
    y = df["Target_GS"].values.astype(int)
    id2i = {k: i for i, k in enumerate(df["ID"])}

    # Carrega OOFs da CGCNN corrigida e valida alinhamento
    cg = np.zeros((10, len(df)))
    for r in range(10):
        ps = []
        for m in MODOS:
            o = pd.read_csv(os.path.join(CG_CORR_DIR, m, f"oof_rep_r{r}.csv"), sep=";")
            o["ID"] = o["ID"].astype(str)
            v = np.full(len(df), np.nan)
            v[o["ID"].map(id2i).values] = o["cgcnn_proba_afm"].values
            assert not np.isnan(v).any(), (m, r)
            ps.append(v)
        cg[r] = np.mean(ps, axis=0)
    print("OOFs da CGCNN corrigida (r0..r9, 3 modos) carregados!")

    X = engenharia_features(df)
    drop = {"ID", "Target_GS", "Target_GS_Original", "target", "GS", "Sistema", "Layer_Group", "convertido"} | set(fcols)
    X = X.drop(columns=[c for c in X.columns if c in drop], errors="ignore")
    X = X.select_dtypes(include=[np.number, bool]).astype(float)
    c_gka1 = [c for c in X.columns if c.startswith("GKA_")]
    c_v2 = [c for c in X.columns if c.startswith(("ELEC_", "OXI_", "GKA2_"))]
    c_orig = [c for c in X.columns if c not in c_gka1 and c not in c_v2]
    camp = [c for c in CAMPEAS if c in X.columns]

    X_o, X_g, X_c = X[c_orig], X[c_orig + c_gka1], X[c_orig + c_gka1 + camp]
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
                n_jobs=8, random_state=seed,
            ).fit(Xtr_i, y[tr]).predict_proba(Xva_i)[:, 1]

            p_tab = 0.25 * po + 0.30 * pg + 0.25 * pc + 0.10 * p_hgb + 0.10 * p_et
            p_cg = cg[r, va]
            yv = y[va]
            row = {
                "rep": r, "fold": f,
                "f1_base": f1w(yv, po), "auc_base": roc_auc_score(yv, po), "mcc_base": mcc(yv, po),
                "f1_cg": f1w(yv, p_cg), "auc_cg": roc_auc_score(yv, p_cg), "mcc_cg": mcc(yv, p_cg),
            }
            for w in W_GRID:
                p = (1 - w) * p_tab + w * p_cg
                row[f"f1_w{w:.1f}"] = f1w(yv, p)
                row[f"auc_w{w:.1f}"] = roc_auc_score(yv, p)
                row[f"mcc_w{w:.1f}"] = mcc(yv, p)
            rows.append(row)
        d = pd.DataFrame([x for x in rows if x["rep"] == r])
        print(f"  [r{r} {time.time()-t_rep:.0f}s] base={d.f1_base.mean():.4f} | cg={d.f1_cg.mean():.4f} | tab={d['f1_w0.0'].mean():.4f} | fus(w{W_MAIN})={d[f'f1_w{W_MAIN:.1f}'].mean():.4f}")

    res = pd.DataFrame(rows)
    print("\n" + "=" * 105)
    print("FUSAO FINAL 50 FOLDS — DATASET CORRIGIDO (Super-Ensemble Tabular + CGCNN Tripla Corrigida)")
    print("=" * 105)
    b, ba = res.f1_base.values, res.auc_base.values
    t0v, t0a = res["f1_w0.0"].values, res["auc_w0.0"].values

    def show(nome, f1v, aucv, mccv):
        _, p = ttest_rel(f1v, b)
        _, pa = ttest_rel(aucv, ba)
        print(f"{nome:45s} | F1 = {f1v.mean()*100:.2f}% +/- {f1v.std(ddof=1)*100:.2f}% ({(f1v.mean()-b.mean())*100:+.2f} pp, p={p:.5f}, vit={(f1v>b).sum()}/50) | AUC = {aucv.mean():.4f} ({aucv.mean()-ba.mean():+.4f}, p={pa:.5f}) | MCC = {mccv.mean():.4f}")

    print(f"{'Baseline XGB Orig (Top-50)':45s} | F1 = {b.mean()*100:.2f}% +/- {b.std(ddof=1)*100:.2f}% | AUC = {ba.mean():.4f} | MCC = {res.mcc_base.mean():.4f}")
    show("CGCNN Tripla Corrigida sozinha", res.f1_cg.values, res.auc_cg.values, res.mcc_cg.values)
    for w in W_GRID:
        tag = " (PRINCIPAL)" if abs(w - W_MAIN) < 1e-9 else ""
        show(f"Fusao SuperEns + CGCNN w={w:.1f}{tag}", res[f"f1_w{w:.1f}"].values, res[f"auc_w{w:.1f}"].values, res[f"mcc_w{w:.1f}"].values)

    fm, am = res[f"f1_w{W_MAIN:.1f}"].values, res[f"auc_w{W_MAIN:.1f}"].values
    _, p_net = ttest_rel(fm, t0v)
    _, pa_net = ttest_rel(am, t0a)
    print(f"\nContribuicao liquida da CGCNN (w={W_MAIN} vs w=0.0): {(fm.mean()-t0v.mean())*100:+.2f} pp F1 (p={p_net:.5f}, vit={(fm>t0v).sum()}/50) | AUC {am.mean()-t0a.mean():+.4f} (p={pa_net:.5f})")

    out_csv = os.path.join(OUT_DIR, "fusao_50folds_corrigido.csv")
    res.to_csv(out_csv, sep=";", index=False)
    print(f"\nSalvo em: {out_csv} (tempo total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
