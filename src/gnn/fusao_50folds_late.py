"""
fusao_50folds_late.py

Fusao tardia (media de probabilidades) XGBoost tabular + CGCNN (std+mag+mag_pool), 50 folds,
usando EXATAMENTE os folds de cv_folds.csv (r0..r9) com que a CGCNN gerou as predicoes OOF
(ADR-017: nenhuma predicao da CGCNN vem de modelo que viu a amostra).

Tabular: p_tab = media( XGB GKA1 Top-50 , XGB GKA1+8 campeas Top-52 ), SHAP dentro do fold de treino.
CGCNN  : p_cg  = media( standard , mag , mag_pool ).
Fusao  : p = (1-w) p_tab + w p_cg ; w PRE-DEFINIDO = 0.30 (principal) + curva de sensibilidade
         w in {0,...,0.6} (nao escolhido nos dados de teste).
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
from diagnostico_delta_ef_e_colapsos import selecionar_top_k_fast, DATA_GKA_V2, CGCNN_ROOT, OUT_DIR

warnings.filterwarnings("ignore")
MODOS = ["standard", "mag", "mag_pool"]
W_MAIN = 0.30
W_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
CAMPEAS = ["ELEC_Zval_por_atomo", "OXI_spin_hund_ion_M", "GKA2_ratio_d2_d1_MM", "GKA2_desvio_90_mean",
           "GKA2_espessura_z_MX", "ELEC_gap_X_weighted", "GKA2_frac_ang_90", "GKA2_frac_ang_180"]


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
    assert len(df) == 2153, len(df)
    y = df["Target_GS"].values.astype(int)
    id2i = {k: i for i, k in enumerate(df["ID"])}

    # Probabilidades OOF da CGCNN: [modo][rep] -> vetor alinhado a df
    cg = {}
    for m in MODOS:
        for r in range(10):
            o = pd.read_csv(os.path.join("/home/m.yuri/cgcnn_results", m, f"oof_rep_r{r}.csv"), sep=";")
            o["ID"] = o["ID"].astype(str)
            v = np.full(len(df), np.nan)
            v[o["ID"].map(id2i).values] = o["cgcnn_proba_afm"].values
            assert not np.isnan(v).any(), (m, r)
            fo = np.full(len(df), -1)
            fo[o["ID"].map(id2i).values] = o["fold"].values
            assert (fo == df[f"r{r}"].values).all(), f"fold desalinhado {m} r{r}"
            cg[(m, r)] = v
    print("OOF da CGCNN carregados e folds alinhados com cv_folds.csv")

    X = engenharia_features(df)
    drop = {"ID", "Target_GS", "target", "GS", "Sistema", "Layer_Group", "convertido"} | set(fcols)
    X = X.drop(columns=[c for c in X.columns if c in drop], errors="ignore")
    X = X.select_dtypes(include=[np.number, bool]).astype(float)
    c_gka1 = [c for c in X.columns if c.startswith("GKA_")]
    c_v2 = [c for c in X.columns if c.startswith(("ELEC_", "OXI_", "GKA2_"))]
    c_orig = [c for c in X.columns if c not in c_gka1 and c not in c_v2]
    camp = [c for c in CAMPEAS if c in X.columns]
    X_o, X_g, X_c = X[c_orig], X[c_orig + c_gka1], X[c_orig + c_gka1 + camp]
    print(f"Features: orig={X_o.shape[1]} gka1={X_g.shape[1]} camp={X_c.shape[1]}")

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
            ps = {}
            for nome, XX, k in [("o", X_o, 50), ("g", X_g, 50), ("c", X_c, 52)]:
                top = selecionar_top_k_fast(XX.iloc[tr], y[tr], k=k, seed=seed)
                mdl = XGBClassifier(**{**P, "random_state": seed})
                mdl.fit(XX.iloc[tr][top], y[tr])
                ps[nome] = mdl.predict_proba(XX.iloc[va][top])[:, 1]
            p_tab = 0.5 * (ps["g"] + ps["c"])
            p_cg = np.mean([cg[(m, r)][va] for m in MODOS], axis=0)
            yv = y[va]
            row = {"rep": r, "fold": f,
                   "f1_base": f1w(yv, ps["o"]), "auc_base": roc_auc_score(yv, ps["o"]),
                   "f1_cgcnn": f1w(yv, p_cg), "auc_cgcnn": roc_auc_score(yv, p_cg)}
            for w in W_GRID:
                p = (1 - w) * p_tab + w * p_cg
                row[f"f1_w{w:.1f}"] = f1w(yv, p)
                row[f"auc_w{w:.1f}"] = roc_auc_score(yv, p)
            rows.append(row)
        d = pd.DataFrame([x for x in rows if x["rep"] == r])
        print(f"  [r{r} {time.time()-t_rep:.0f}s] base={d.f1_base.mean():.4f} cgcnn={d.f1_cgcnn.mean():.4f} "
              f"tab(w0)={d['f1_w0.0'].mean():.4f} fusao(w{W_MAIN})={d['f1_w0.3'].mean():.4f}")

    res = pd.DataFrame(rows)
    print("\n" + "=" * 100)
    print("FUSAO TARDIA XGBoost + CGCNN Tripla - 50 FOLDS (folds de cv_folds.csv)")
    print("=" * 100)
    b, ba = res.f1_base.values, res.auc_base.values
    t0v, t0a = res["f1_w0.0"].values, res["auc_w0.0"].values

    def linha(nome, f1v, aucv):
        t, p = ttest_rel(f1v, b)
        _, pa = ttest_rel(aucv, ba)
        print(f"{nome:44s} | F1 = {f1v.mean()*100:.2f}% +/- {f1v.std(ddof=1)*100:.2f}% ({(f1v.mean()-b.mean())*100:+.2f} pp vs base, "
              f"p={p:.5f}, vit={(f1v>b).sum()}/50) | AUC = {aucv.mean():.4f} ({aucv.mean()-ba.mean():+.4f}, p={pa:.5f})")

    print(f"{'Baseline XGB Orig (Top-50)':44s} | F1 = {b.mean()*100:.2f}% +/- {b.std(ddof=1)*100:.2f}% | AUC = {ba.mean():.4f}")
    linha("CGCNN Tripla sozinha", res.f1_cgcnn.values, res.auc_cgcnn.values)
    for w in W_GRID:
        tag = " (PRINCIPAL)" if abs(w - W_MAIN) < 1e-9 else ""
        linha(f"Fusao w_cgcnn={w:.1f}{tag}", res[f"f1_w{w:.1f}"].values, res[f"auc_w{w:.1f}"].values)

    fm, am = res[f"f1_w{W_MAIN:.1f}"].values, res[f"auc_w{W_MAIN:.1f}"].values
    t, p = ttest_rel(fm, t0v)
    _, pa = ttest_rel(am, t0a)
    print(f"\nContribuicao liquida da CGCNN (w={W_MAIN} vs w=0, mesmo tabular): "
          f"{(fm.mean()-t0v.mean())*100:+.2f} pp F1 (p={p:.5f}, vit={(fm>t0v).sum()}/50) | AUC {am.mean()-t0a.mean():+.4f} (p={pa:.5f})")
    res.to_csv(os.path.join(OUT_DIR, "fusao_50folds_late.csv"), sep=";", index=False)
    print(f"\nSalvo em {OUT_DIR}/fusao_50folds_late.csv (tempo {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
