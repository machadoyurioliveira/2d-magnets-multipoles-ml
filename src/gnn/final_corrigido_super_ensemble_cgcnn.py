"""
final_corrigido_super_ensemble_cgcnn.py

1. Salva o dataset oficial corrigido:
   /home/m.yuri/dados/dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv
   (2.153 materiais, Target_GS atualizado com a coluna 'Convergido' de tabela_resumo.txt
   para os 255 casos INVERTEU, preservando Target_GS_Original para rastreabilidade).
2. Executa CV Aninhada 50 folds (cv_folds.csv, r0..r9) nos rotulos corrigidos comparando:
   - Baseline XGBoost Original (Top-50 SHAP)
   - XGBoost GKA1 + 8 Campeas Eletronicas (Top-52 SHAP)
   - Super-Ensemble Multi-Familia (XGB_Orig + XGB_GKA1 + XGB_Camp + HistGBM + ExtraTrees)
   - Fusao com CGCNN Tripla (nota: OOF da CGCNN foi treinado nos rotulos originais;
     reportado apenas para referencia ate eventual retreino da CGCNN em y_corr).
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
from diagnostico_delta_ef_e_colapsos import (
    carregar_relatorios_dft, selecionar_top_k_fast, DATA_GKA_V2, CGCNN_ROOT, OUT_DIR,
)

warnings.filterwarnings("ignore")
OUT_CORR_CSV = "/home/m.yuri/dados/dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv"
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

    # Salva dataset oficial corrigido (preservando Target_GS_Original)
    df_save = df.copy()
    df_save["Target_GS_Original"] = y_orig
    df_save["Target_GS"] = y_corr
    df_save["GS"] = np.where(y_corr == 1, "AFM", "FM")
    df_save.to_csv(OUT_CORR_CSV, sep=";", index=False)
    print(f"Dataset corrigido salvo em: {OUT_CORR_CSV} ({len(df_save)} linhas | alterados={int((y_orig != y_corr).sum())})")

    folds = pd.read_csv(os.path.join(CGCNN_ROOT, "cv_folds.csv"), sep=None, engine="python")
    folds["ID"] = folds["ID"].astype(str)
    fcols = [f"r{r}" for r in range(10)]
    df = df.merge(folds[["ID"] + fcols], on="ID", how="inner")

    X = engenharia_features(df)
    drop = {"ID", "Target_GS", "target", "GS", "Sistema", "Layer_Group", "convertido"} | set(fcols)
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
    P["n_jobs"] = 8
    rows = []
    for r in range(10):
        t_rep = time.time()
        fr = df[f"r{r}"].values
        for f in range(5):
            va = np.where(fr == f)[0]
            tr = np.where(fr != f)[0]
            seed = 42 + r * 10 + f

            top_o = selecionar_top_k_fast(X_o.iloc[tr], y_corr[tr], k=50, seed=seed)
            mo = XGBClassifier(**{**P, "random_state": seed}).fit(X_o.iloc[tr][top_o], y_corr[tr])
            po = mo.predict_proba(X_o.iloc[va][top_o])[:, 1]

            top_g = selecionar_top_k_fast(X_g.iloc[tr], y_corr[tr], k=50, seed=seed)
            mg = XGBClassifier(**{**P, "random_state": seed}).fit(X_g.iloc[tr][top_g], y_corr[tr])
            pg = mg.predict_proba(X_g.iloc[va][top_g])[:, 1]

            top_c = selecionar_top_k_fast(X_c.iloc[tr], y_corr[tr], k=52, seed=seed)
            mc = XGBClassifier(**{**P, "random_state": seed}).fit(X_c.iloc[tr][top_c], y_corr[tr])
            pc = mc.predict_proba(X_c.iloc[va][top_c])[:, 1]

            med = X_c.iloc[tr][top_c].median()
            Xtr_i = X_c.iloc[tr][top_c].fillna(med)
            Xva_i = X_c.iloc[va][top_c].fillna(med)
            p_hgb = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.03, max_leaf_nodes=31,
                min_samples_leaf=15, l2_regularization=1.0, random_state=seed,
            ).fit(Xtr_i, y_corr[tr]).predict_proba(Xva_i)[:, 1]
            p_et = ExtraTreesClassifier(
                n_estimators=400, max_features="sqrt", min_samples_leaf=2,
                n_jobs=8, random_state=seed,
            ).fit(Xtr_i, y_corr[tr]).predict_proba(Xva_i)[:, 1]

            p_sup = 0.25 * po + 0.30 * pg + 0.25 * pc + 0.10 * p_hgb + 0.10 * p_et
            yv = y_corr[va]
            rows.append({
                "rep": r, "fold": f,
                "f1_orig": f1w(yv, po), "auc_orig": roc_auc_score(yv, po), "mcc_orig": matthews_corrcoef(yv, (po >= 0.5).astype(int)),
                "f1_camp": f1w(yv, pc), "auc_camp": roc_auc_score(yv, pc), "mcc_camp": matthews_corrcoef(yv, (pc >= 0.5).astype(int)),
                "f1_sup": f1w(yv, p_sup), "auc_sup": roc_auc_score(yv, p_sup), "mcc_sup": matthews_corrcoef(yv, (p_sup >= 0.5).astype(int)),
            })
        d = pd.DataFrame([x for x in rows if x["rep"] == r])
        print(f"  [r{r} {time.time()-t_rep:.0f}s] orig={d.f1_orig.mean():.4f} | camp={d.f1_camp.mean():.4f} | SuperEns={d.f1_sup.mean():.4f} (AUC={d.auc_sup.mean():.4f})")

    res = pd.DataFrame(rows)
    print("\n" + "=" * 95)
    print("RESULTADO FINAL 50 FOLDS — DATASET CORRIGIDO (2.153 MATERIAIS, INVERTEU -> CONVERGIDO)")
    print("=" * 95)
    b = res.f1_orig.values
    for nome, c in [
        ("1. Baseline XGBoost Original (Top-50 SHAP)", "orig"),
        ("2. XGBoost + GKA1 + 8 Campeas (Top-52 SHAP)", "camp"),
        ("3. Super-Ensemble (XGB + HistGBM + ExtraTrees)", "sup"),
    ]:
        v, a, m = res[f"f1_{c}"].values, res[f"auc_{c}"].values, res[f"mcc_{c}"].values
        if c == "orig":
            print(f"{nome:50s} | F1 = {v.mean()*100:.2f}% +/- {v.std(ddof=1)*100:.2f}% | AUC = {a.mean():.4f} | MCC = {m.mean():.4f}")
        else:
            t, p = ttest_rel(v, b)
            print(f"{nome:50s} | F1 = {v.mean()*100:.2f}% +/- {v.std(ddof=1)*100:.2f}% ({(v.mean()-b.mean())*100:+.2f} pp, t={t:+.3f}, p={p:.5f}, vit={(v>b).sum()}/50) | AUC = {a.mean():.4f} | MCC = {m.mean():.4f}")

    out_csv = os.path.join(OUT_DIR, "resultados_50folds_dataset_corrigido.csv")
    res.to_csv(out_csv, sep=";", index=False)
    print(f"\nSalvo em: {out_csv} (tempo total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
