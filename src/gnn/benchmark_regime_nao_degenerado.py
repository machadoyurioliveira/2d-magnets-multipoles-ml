"""
benchmark_regime_nao_degenerado.py

Avalia o regime fisicamente bem-definido (|Delta_Ef| >= 2.0 meV/atomo, 1.380 materiais,
e tambem OK & |Delta_Ef| >= 2.0, 1.337 materiais) nos 50 folds oficiais de cv_folds.csv:
  1. FULL_all   : treino completo (2.153) -> teste completo (2.153)
  2. FULL_dEf2  : treino completo (2.153) -> teste |Delta_Ef| >= 2
  3. DEF2_dEf2  : treino |Delta_Ef| >= 2  -> teste |Delta_Ef| >= 2 (XGB GKA1 + Camp + Multi-Familia + CGCNN)
  4. OK_DEF2    : treino (OK & |Delta_Ef| >= 2) -> teste (OK & |Delta_Ef| >= 2)
"""
import os
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier

from fusao_xgboost_cgcnn import PARAMS_XGB, engenharia_features
from diagnostico_delta_ef_e_colapsos import (
    carregar_relatorios_dft, selecionar_top_k_fast, DATA_GKA_V2, CGCNN_ROOT, OUT_DIR,
)

warnings.filterwarnings("ignore")
MODOS = ["standard", "mag", "mag_pool"]
CAMPEAS = [
    "ELEC_Zval_por_atomo", "OXI_spin_hund_ion_M", "GKA2_ratio_d2_d1_MM",
    "GKA2_desvio_90_mean", "GKA2_espessura_z_MX", "ELEC_gap_X_weighted",
    "GKA2_frac_ang_90", "GKA2_frac_ang_180",
]


def f1w(y, p):
    return f1_score(y, (p >= 0.5).astype(int), average="weighted")


def treinar_pred_tab(X_g, X_c, y, tr, va, seed, P):
    top_g = selecionar_top_k_fast(X_g.iloc[tr], y[tr], k=50, seed=seed)
    mg = XGBClassifier(**{**P, "random_state": seed})
    mg.fit(X_g.iloc[tr][top_g], y[tr])
    pg = mg.predict_proba(X_g.iloc[va][top_g])[:, 1]

    top_c = selecionar_top_k_fast(X_c.iloc[tr], y[tr], k=52, seed=seed)
    mc = XGBClassifier(**{**P, "random_state": seed})
    mc.fit(X_c.iloc[tr][top_c], y[tr])
    pc = mc.predict_proba(X_c.iloc[va][top_c])[:, 1]

    med = X_c.iloc[tr][top_c].median()
    Xtr_i = X_c.iloc[tr][top_c].fillna(med)
    Xva_i = X_c.iloc[va][top_c].fillna(med)
    hgb = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.03, max_leaf_nodes=31,
        min_samples_leaf=15, l2_regularization=1.0, random_state=seed,
    ).fit(Xtr_i, y[tr])
    et = ExtraTreesClassifier(
        n_estimators=400, max_features="sqrt", min_samples_leaf=2,
        n_jobs=8, random_state=seed,
    ).fit(Xtr_i, y[tr])

    p_xgb = 0.5 * (pg + pc)
    p_sup = 0.35 * pg + 0.35 * pc + 0.15 * hgb.predict_proba(Xva_i)[:, 1] + 0.15 * et.predict_proba(Xva_i)[:, 1]
    return p_xgb, p_sup


def main():
    t0 = time.time()
    df = pd.read_csv(DATA_GKA_V2, sep=";")
    df["ID"] = df["ID"].astype(str)
    folds = pd.read_csv(os.path.join(CGCNN_ROOT, "cv_folds.csv"), sep=None, engine="python")
    folds["ID"] = folds["ID"].astype(str)
    fcols = [f"r{r}" for r in range(10)]
    df = df.merge(folds[["ID"] + fcols], on="ID", how="inner")

    delta_map, _, res_map = carregar_relatorios_dft()
    absd = df["ID"].map(lambda x: abs(delta_map.get(x, {}).get("Delta_Ef_meV", np.nan))).values
    alerta = df["ID"].map(lambda x: res_map.get(x, {}).get("Alerta_Resumo", "")).values
    m_def2 = (~np.isnan(absd)) & (absd >= 2.0)
    m_ok2 = m_def2 & (alerta == "OK")
    y = df["Target_GS"].values.astype(int)
    print(f"Total={len(df)} | |dEf|>=2: {m_def2.sum()} (AFM {y[m_def2].mean():.3f}) | OK & |dEf|>=2: {m_ok2.sum()} (AFM {y[m_ok2].mean():.3f})")

    # Carregar OOF da CGCNN Tripla
    id2i = {k: i for i, k in enumerate(df["ID"])}
    cg = np.zeros((10, len(df)))
    for r in range(10):
        ps = []
        for m in MODOS:
            o = pd.read_csv(os.path.join(OUT_DIR, m, f"oof_rep_r{r}.csv"), sep=";")
            o["ID"] = o["ID"].astype(str)
            v = np.zeros(len(df))
            v[o["ID"].map(id2i).values] = o["cgcnn_proba_afm"].values
            ps.append(v)
        cg[r] = np.mean(ps, axis=0)

    X = engenharia_features(df)
    drop = {"ID", "Target_GS", "target", "GS", "Sistema", "Layer_Group", "convertido"} | set(fcols)
    X = X.drop(columns=[c for c in X.columns if c in drop], errors="ignore")
    X = X.select_dtypes(include=[np.number, bool]).astype(float)
    c_gka1 = [c for c in X.columns if c.startswith("GKA_")]
    c_v2 = [c for c in X.columns if c.startswith(("ELEC_", "OXI_", "GKA2_"))]
    c_orig = [c for c in X.columns if c not in c_gka1 and c not in c_v2]
    camp = [c for c in CAMPEAS if c in X.columns]
    X_g, X_c = X[c_orig + c_gka1], X[c_orig + c_gka1 + camp]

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

            # 1) Treino completo
            p_full_xgb, p_full_sup = treinar_pred_tab(X_g, X_c, y, tr, va, seed, P)
            mv2 = m_def2[va]

            # 2) Treino |dEf| >= 2 -> teste |dEf| >= 2
            tr2, va2 = tr[m_def2[tr]], va[m_def2[va]]
            p_d2_xgb, p_d2_sup = treinar_pred_tab(X_g, X_c, y, tr2, va2, seed, P)
            p_d2_fus = 0.75 * p_d2_sup + 0.25 * cg[r, va2]

            # 3) Treino (OK & |dEf| >= 2) -> teste (OK & |dEf| >= 2)
            tr_ok2, va_ok2 = tr[m_ok2[tr]], va[m_ok2[va]]
            p_ok2_xgb, p_ok2_sup = treinar_pred_tab(X_g, X_c, y, tr_ok2, va_ok2, seed, P)
            p_ok2_fus = 0.75 * p_ok2_sup + 0.25 * cg[r, va_ok2]

            rows.append({
                "rep": r, "fold": f,
                "f1_full_all": f1w(y[va], p_full_xgb), "auc_full_all": roc_auc_score(y[va], p_full_xgb),
                "f1_full_d2": f1w(y[va][mv2], p_full_sup[mv2]), "auc_full_d2": roc_auc_score(y[va][mv2], p_full_sup[mv2]),
                "f1_d2_xgb": f1w(y[va2], p_d2_xgb), "auc_d2_xgb": roc_auc_score(y[va2], p_d2_xgb),
                "f1_d2_sup": f1w(y[va2], p_d2_sup), "auc_d2_sup": roc_auc_score(y[va2], p_d2_sup),
                "f1_d2_fus": f1w(y[va2], p_d2_fus), "auc_d2_fus": roc_auc_score(y[va2], p_d2_fus),
                "f1_ok2_sup": f1w(y[va_ok2], p_ok2_sup), "auc_ok2_sup": roc_auc_score(y[va_ok2], p_ok2_sup),
                "f1_ok2_fus": f1w(y[va_ok2], p_ok2_fus), "auc_ok2_fus": roc_auc_score(y[va_ok2], p_ok2_fus),
            })
        d = pd.DataFrame([x for x in rows if x["rep"] == r])
        print(f"  [r{r} {time.time()-t_rep:.0f}s] full_all={d.f1_full_all.mean():.4f} | full_d2={d.f1_full_d2.mean():.4f} | "
              f"d2_sup={d.f1_d2_sup.mean():.4f} | d2_fus={d.f1_d2_fus.mean():.4f} | ok2_fus={d.f1_ok2_fus.mean():.4f}")

    res = pd.DataFrame(rows)
    print("\n" + "=" * 100)
    print("BENCHMARK REGIME NAO-DEGENERADO (|Delta_Ef| >= 2.0 meV/at) - 50 FOLDS")
    print("=" * 100)
    for nome, c in [
        ("1. Oficial Completo (treino 2153 -> teste 2153)", "full_all"),
        ("2. Treino 2153 -> teste |dEf|>=2 (1380)", "full_d2"),
        ("3. Treino |dEf|>=2 -> teste |dEf|>=2 (XGB GKA)", "d2_xgb"),
        ("4. Treino |dEf|>=2 -> teste |dEf|>=2 (SuperEns)", "d2_sup"),
        ("5. Treino |dEf|>=2 -> teste |dEf|>=2 (+CGCNN 0.25)", "d2_fus"),
        ("6. Treino OK&|dEf|>=2 -> teste OK&|dEf|>=2 (SuperEns)", "ok2_sup"),
        ("7. Treino OK&|dEf|>=2 -> teste OK&|dEf|>=2 (+CGCNN)", "ok2_fus"),
    ]:
        v, a = res[f"f1_{c}"].values, res[f"auc_{c}"].values
        print(f"{nome:55s} | F1 = {v.mean()*100:.2f}% +/- {v.std(ddof=1)*100:.2f}% | AUC = {a.mean():.4f}")

    t, p = ttest_rel(res.f1_d2_sup, res.f1_full_d2)
    print(f"\nTreino |dEf|>=2 vs Treino Completo (no MESMO teste |dEf|>=2): "
          f"{(res.f1_d2_sup.mean()-res.f1_full_d2.mean())*100:+.2f} pp (t={t:+.3f}, p={p:.5f}, vit={(res.f1_d2_sup>res.f1_full_d2).sum()}/50)")
    res.to_csv(os.path.join(OUT_DIR, "benchmark_regime_nao_degenerado.csv"), sep=";", index=False)
    print(f"\nSalvo em {OUT_DIR}/benchmark_regime_nao_degenerado.csv (tempo {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
