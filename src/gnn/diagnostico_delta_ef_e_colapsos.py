"""
diagnostico_delta_ef_e_colapsos.py

1. Lê /home/m.yuri/batches_dft/batches_relatorios/tabelas/delta_ef_nao_trocaram.txt
   e trocaram_gs_convergido.txt + tabela_resumo.txt.
2. Audita:
   - Convenção de sinal Delta_Ef = Ef(AFM) - Ef(FM) (meV/átomo).
   - Quantos materiais de 'trocaram_gs_convergido.txt' ou com Alerta != OK estão nos 2.153.
   - Distribuição de |Delta_Ef| nos 2.153 materiais (quantos estão na zona quase-degenerada < 1, < 2, < 5 meV/at).
3. Executa CV Aninhada 5x10 (50 folds) comparando:
   - Baseline XGBoost Original (Top-50 SHAP)
   - XGBoost + GKA v1 (Top-50 SHAP)
   - XGBoost + Campeãs Ortogonais (GKA1 + GKA2 selecionadas em >= 43/50 folds)
   - Super-Ensemble Tabular Multi-Família (XGB_Orig + XGB_GKA + XGB_Campeas + HistGBM + ExtraTrees)
4. Calcula a curva F1-Score, ROC-AUC e Acurácia Out-of-Fold (OOF) em função do limiar
   físico |Delta_Ef| >= {0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0} meV/átomo.
"""

import os
import re
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, matthews_corrcoef
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
import xgboost as xgb
from xgboost import XGBClassifier

from fusao_xgboost_cgcnn import PARAMS_XGB, engenharia_features

warnings.filterwarnings("ignore")

REL_DIR = "/home/m.yuri/batches_dft/batches_relatorios"
DATA_GKA_V2 = "/home/m.yuri/dados/dataset_ml_multipolos_estrut_comp_gka_v2.csv"
CGCNN_ROOT = "/home/m.yuri/cgcnn_root"
OUT_DIR = "/home/m.yuri/cgcnn_results"


def selecionar_top_k_fast(X, y, k=50, seed=42):
    """Top-k por |SHAP| medio (TreeSHAP nativo XGBoost), treinado so no fold de treino."""
    m = XGBClassifier(
        n_estimators=150, max_depth=4, learning_rate=0.1, subsample=0.8,
        colsample_bytree=0.5, tree_method="hist", n_jobs=8, random_state=seed,
        eval_metric="logloss",
    )
    m.fit(X, y)
    contrib = m.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    imp = np.abs(contrib).mean(axis=0)
    idx = np.argsort(-imp)[:k]
    return list(X.columns[idx])


def parse_id_num(token: str) -> str:
    m = re.match(r"ID_(\d+)", token.strip())
    return m.group(1) if m else token.strip()


def carregar_relatorios_dft():
    # 1. delta_ef_nao_trocaram.txt
    path_delta = os.path.join(REL_DIR, "tabelas", "delta_ef_nao_trocaram.txt")
    delta_map = {}
    if os.path.exists(path_delta):
        with open(path_delta, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s.startswith("ID_"):
                    continue
                parts = s.split()
                if len(parts) >= 4:
                    id_num = parse_id_num(parts[0])
                    val_str = parts[2]
                    gs_str = parts[3]
                    try:
                        val = float(val_str)
                    except ValueError:
                        val = np.nan
                    delta_map[id_num] = {"Delta_Ef_meV": val, "GS_nao_trocaram": gs_str}

    # 2. trocaram_gs_convergido.txt
    path_troc = os.path.join(REL_DIR, "tabelas", "trocaram_gs_convergido.txt")
    troc_map = {}
    if os.path.exists(path_troc):
        with open(path_troc, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s.startswith("ID_"):
                    continue
                parts = s.split()
                if len(parts) >= 6:
                    id_num = parse_id_num(parts[0])
                    troc_map[id_num] = {
                        "FM_to": parts[2],
                        "AFM_to": parts[3],
                        "GS_troc": parts[4],
                        "Input_menor_Ef": parts[5],
                    }

    # 3. tabela_resumo.txt
    path_res = os.path.join(REL_DIR, "tabela_resumo.txt")
    res_map = {}
    if os.path.exists(path_res):
        with open(path_res, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s.startswith("ID_"):
                    continue
                parts = s.split()
                if len(parts) >= 6:
                    id_num = parse_id_num(parts[0])
                    try:
                        ef_gs = float(parts[3])
                    except ValueError:
                        ef_gs = np.nan
                    res_map[id_num] = {
                        "Formula_DFT": parts[1],
                        "GS_Resumo": parts[2],
                        "Ef_GS_eV": ef_gs,
                        "Convergido_Resumo": parts[4],
                        "Alerta_Resumo": " ".join(parts[5:]),
                    }

    return delta_map, troc_map, res_map


def main():
    t0 = time.time()
    print("1. Carregando dataset v2 e cruzando com relatórios DFT...")
    df = pd.read_csv(DATA_GKA_V2, sep=";")
    df["ID"] = df["ID"].astype(str)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    for idx, (_, val_idx) in enumerate(rskf.split(df, df["Target_GS"].values)):
        r_, f_ = divmod(idx, 5)
        if f_ == 0:
            df[f"fold_r{r_}"] = -1
        df.loc[df.index[val_idx], f"fold_r{r_}"] = f_

    delta_map, troc_map, res_map = carregar_relatorios_dft()

    df["Delta_Ef_meV"] = df["ID"].map(lambda x: delta_map.get(x, {}).get("Delta_Ef_meV", np.nan))
    df["Abs_Delta_Ef_meV"] = df["Delta_Ef_meV"].abs()
    df["Em_Trocaram"] = df["ID"].map(lambda x: x in troc_map)
    df["FM_to"] = df["ID"].map(lambda x: troc_map.get(x, {}).get("FM_to", ""))
    df["AFM_to"] = df["ID"].map(lambda x: troc_map.get(x, {}).get("AFM_to", ""))
    df["GS_Resumo"] = df["ID"].map(lambda x: res_map.get(x, {}).get("GS_Resumo", ""))
    df["Convergido_Resumo"] = df["ID"].map(lambda x: res_map.get(x, {}).get("Convergido_Resumo", ""))
    df["Alerta_Resumo"] = df["ID"].map(lambda x: res_map.get(x, {}).get("Alerta_Resumo", ""))

    print("\n" + "=" * 95)
    print("AUDITORIA FÍSICA DFT DOS 2.153 MATERIAIS DO DATASET DE ML")
    print("=" * 95)
    n_com_delta = df["Delta_Ef_meV"].notna().sum()
    n_troc = df["Em_Trocaram"].sum()
    print(f"- Materiais com Delta_Ef numérico em delta_ef_nao_trocaram.txt : {n_com_delta} / {len(df)}")
    print(f"- Materiais presentes em trocaram_gs_convergido.txt            : {n_troc} / {len(df)}")
    if n_troc > 0:
        print("  Detalhamento dos materiais de 'trocaram_gs_convergido.txt' no dataset:")
        print(df.loc[df["Em_Trocaram"], ["ID", "Target_GS", "FM_to", "AFM_to", "GS_Resumo", "Convergido_Resumo", "Alerta_Resumo"]].to_string(index=False))

    print("\n- Contagem por status 'Alerta_Resumo' em tabela_resumo.txt:")
    print(df["Alerta_Resumo"].value_counts(dropna=False).to_string())

    # Verificação de sinal Delta_Ef vs Target_GS
    valid_d = df.dropna(subset=["Delta_Ef_meV"])
    fm_pos = (valid_d.loc[valid_d["Target_GS"] == 0, "Delta_Ef_meV"] > 0).mean() * 100
    afm_neg = (valid_d.loc[valid_d["Target_GS"] == 1, "Delta_Ef_meV"] < 0).mean() * 100
    print(f"\n- Verificação da convenção Delta_Ef = Ef(AFM) - Ef(FM):")
    print(f"  * FM  (Target_GS=0) com Delta_Ef > 0: {fm_pos:.2f}% (mediana = +{valid_d.loc[valid_d['Target_GS']==0, 'Delta_Ef_meV'].median():.2f} meV/at)")
    print(f"  * AFM (Target_GS=1) com Delta_Ef < 0: {afm_neg:.2f}% (mediana = {valid_d.loc[valid_d['Target_GS']==1, 'Delta_Ef_meV'].median():.2f} meV/at)")

    # Quantis de |Delta_Ef|
    q_vals = valid_d["Abs_Delta_Ef_meV"].quantile([0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 0.90])
    print("\n- Quantis de |Delta_Ef| (meV/átomo) nos materiais com Delta_Ef medido:")
    for q, v in q_vals.items():
        print(f"  Percentil {int(q*100):2d}%: |Delta_Ef| <= {v:7.2f} meV/átomo")

    # 2. Preparar matrizes de features para o teste nos 50 folds
    y = df["Target_GS"].values.astype(int)
    X_all = engenharia_features(df)
    # Remove rotulos, metadados, colunas DFT dos relatorios e folds (anti-vazamento)
    _drop = {"ID", "Target_GS", "target", "GS", "Sistema", "Layer_Group",
             "Delta_Ef_meV", "Abs_Delta_Ef_meV", "Em_Trocaram", "FM_to", "AFM_to",
             "GS_Resumo", "Convergido_Resumo", "Alerta_Resumo"}
    _drop |= {c for c in X_all.columns if c.startswith("fold_r")}
    X_all = X_all.drop(columns=[c for c in X_all.columns if c in _drop], errors="ignore")
    X_all = X_all.select_dtypes(include=[np.number, bool]).astype(float)
    print(f"   Features numericas limpas: {X_all.shape[1]} (sem GS/Delta_Ef/folds)")
    assert not any("Delta_Ef" in c or c in ("GS", "Target_GS") for c in X_all.columns)

    cols_gka1 = [c for c in X_all.columns if c.startswith("GKA_")]
    cols_v2_only = [c for c in X_all.columns if c.startswith(("ELEC_", "OXI_", "GKA2_"))]
    cols_orig = [c for c in X_all.columns if c not in cols_gka1 and c not in cols_v2_only]

    # Campeãs ortogonais de GKA2 eleitas pelo SHAP (>= 35/50 folds) sem inflar dimensionalidade
    campeas_v2 = [
        "ELEC_Zval_por_atomo",
        "OXI_spin_hund_ion_M",
        "GKA2_ratio_d2_d1_MM",
        "GKA2_desvio_90_mean",
        "GKA2_espessura_z_MX",
        "ELEC_gap_X_weighted",
        "GKA2_frac_ang_90",
        "GKA2_frac_ang_180",
    ]
    campeas_v2 = [c for c in campeas_v2 if c in X_all.columns]

    X_orig_df = X_all[cols_orig].copy()
    X_gka1_df = X_all[cols_orig + cols_gka1].copy()
    X_camp_df = X_all[cols_orig + cols_gka1 + campeas_v2].copy()

    print("\n" + "=" * 95)
    print(f"2. RODANDO CV ANINHADA 50 FOLDS: ORIG ({X_orig_df.shape[1]}) vs GKA1 ({X_gka1_df.shape[1]}) vs CAMPEÃS ({X_camp_df.shape[1]}) + MULTI-FAMILY")
    print("=" * 95)

    params_xgb = dict(PARAMS_XGB)
    params_xgb["n_jobs"] = 8

    # Guardar probabilidades OOF de cada amostra em cada uma das 10 repetições
    oof_orig = np.zeros((len(df), 10))
    oof_gka1 = np.zeros((len(df), 10))
    oof_camp = np.zeros((len(df), 10))
    oof_ens = np.zeros((len(df), 10))

    rows = []
    for r in range(10):
        t_rep = time.time()
        col_fold = f"fold_r{r}"
        for f in range(5):
            val_mask = (df[col_fold].values == f)
            tr_mask = ~val_mask
            y_tr, y_va = y[tr_mask], y[val_mask]
            seed = 42 + r * 10 + f

            # 1) Orig Top-50
            top_o = selecionar_top_k_fast(X_orig_df.iloc[tr_mask], y_tr, k=50, seed=seed)
            m_o = XGBClassifier(**{**params_xgb, "random_state": seed})
            m_o.fit(X_orig_df.iloc[tr_mask][top_o], y_tr)
            p_o = m_o.predict_proba(X_orig_df.iloc[val_mask][top_o])[:, 1]

            # 2) GKA1 Top-50
            top_g1 = selecionar_top_k_fast(X_gka1_df.iloc[tr_mask], y_tr, k=50, seed=seed)
            m_g1 = XGBClassifier(**{**params_xgb, "random_state": seed})
            m_g1.fit(X_gka1_df.iloc[tr_mask][top_g1], y_tr)
            p_g1 = m_g1.predict_proba(X_gka1_df.iloc[val_mask][top_g1])[:, 1]

            # 3) Campeãs (GKA1 + 8 Campeãs Eletrônicas/Geometria) Top-52
            top_c = selecionar_top_k_fast(X_camp_df.iloc[tr_mask], y_tr, k=52, seed=seed)
            m_c = XGBClassifier(**{**params_xgb, "random_state": seed})
            m_c.fit(X_camp_df.iloc[tr_mask][top_c], y_tr)
            p_c = m_c.predict_proba(X_camp_df.iloc[val_mask][top_c])[:, 1]

            # 4) HistGradientBoosting + ExtraTrees nas top_c features (diversidade de família)
            X_tr_c = X_camp_df.iloc[tr_mask][top_c].copy()
            X_va_c = X_camp_df.iloc[val_mask][top_c].copy()
            med = X_tr_c.median()
            X_tr_imp = X_tr_c.fillna(med)
            X_va_imp = X_va_c.fillna(med)

            hgb = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.03, max_leaf_nodes=31,
                min_samples_leaf=15, l2_regularization=1.0, random_state=seed
            )
            hgb.fit(X_tr_imp, y_tr)
            p_hgb = hgb.predict_proba(X_va_imp)[:, 1]

            et = ExtraTreesClassifier(
                n_estimators=400, max_features="sqrt", min_samples_leaf=2,
                n_jobs=8, random_state=seed
            )
            et.fit(X_tr_imp, y_tr)
            p_et = et.predict_proba(X_va_imp)[:, 1]

            # Super-Ensemble Tabular
            p_ens = 0.25 * p_o + 0.30 * p_g1 + 0.25 * p_c + 0.10 * p_hgb + 0.10 * p_et
            p_xgb_ens = 0.30 * p_o + 0.35 * p_g1 + 0.35 * p_c

            oof_orig[val_mask, r] = p_o
            oof_gka1[val_mask, r] = p_g1
            oof_camp[val_mask, r] = p_c
            oof_ens[val_mask, r] = p_ens

            rows.append({
                "rep": r, "fold": f,
                "f1_orig": f1_score(y_va, (p_o >= 0.5).astype(int), average="weighted"),
                "f1_gka1": f1_score(y_va, (p_g1 >= 0.5).astype(int), average="weighted"),
                "f1_camp": f1_score(y_va, (p_c >= 0.5).astype(int), average="weighted"),
                "f1_xgb_ens": f1_score(y_va, (p_xgb_ens >= 0.5).astype(int), average="weighted"),
                "f1_super_ens": f1_score(y_va, (p_ens >= 0.5).astype(int), average="weighted"),
                "auc_orig": roc_auc_score(y_va, p_o),
                "auc_gka1": roc_auc_score(y_va, p_g1),
                "auc_camp": roc_auc_score(y_va, p_c),
                "auc_xgb_ens": roc_auc_score(y_va, p_xgb_ens),
                "auc_super_ens": roc_auc_score(y_va, p_ens),
            })

        df_r = pd.DataFrame([x for x in rows if x["rep"] == r])
        print(
            f"  [Rep r{r} em {time.time()-t_rep:.1f}s] "
            f"Orig={df_r['f1_orig'].mean():.4f} | GKA1={df_r['f1_gka1'].mean():.4f} | "
            f"Camp={df_r['f1_camp'].mean():.4f} | XGB_Ens={df_r['f1_xgb_ens'].mean():.4f} | "
            f"SuperEns={df_r['f1_super_ens'].mean():.4f} (AUC={df_r['auc_super_ens'].mean():.4f})"
        )

    res = pd.DataFrame(rows)
    print("\n" + "=" * 100)
    print("RESULTADO OFICIAL 50 FOLDS (CV ANINHADA 5x10)")
    print("=" * 100)
    b_f1 = res["f1_orig"].values
    b_auc = res["auc_orig"].values
    for nome, cf1, cauc in [
        ("1. Baseline XGBoost Original (Top-50 SHAP)", "f1_orig", "auc_orig"),
        ("2. XGBoost + GKA1 (Top-50 SHAP)", "f1_gka1", "auc_gka1"),
        ("3. XGBoost + GKA1 + 8 Campeãs Eletrônicas (Top-52)", "f1_camp", "auc_camp"),
        ("4. Ensemble Puro XGBoost (Orig + GKA1 + Campeãs)", "f1_xgb_ens", "auc_xgb_ens"),
        ("5. Super-Ensemble Multi-Família (+HistGBM +ExtraTrees)", "f1_super_ens", "auc_super_ens"),
    ]:
        v_f1 = res[cf1].values
        v_auc = res[cauc].values
        if cf1 == "f1_orig":
            print(f"{nome:55s} | F1 = {v_f1.mean()*100:.2f}% +/- {v_f1.std(ddof=1)*100:.2f}% | AUC = {v_auc.mean():.4f}")
        else:
            d = (v_f1.mean() - b_f1.mean()) * 100
            t_s, p_v = ttest_rel(v_f1, b_f1)
            _, p_a = ttest_rel(v_auc, b_auc)
            vit = int((v_f1 > b_f1).sum())
            print(
                f"{nome:55s} | F1 = {v_f1.mean()*100:.2f}% +/- {v_f1.std(ddof=1)*100:.2f}% "
                f"({d:+.2f} pp, t={t_s:+.3f}, p={p_v:.5f}, vit={vit}/50) | "
                f"AUC = {v_auc.mean():.4f} ({v_auc.mean()-b_auc.mean():+.4f}, p={p_a:.5f})"
            )

    # 3. DIAGNÓSTICO DO TETO FÍSICO: F1 e AUC por limiar de |Delta_Ef| (Item #6 do Roadmap)
    print("\n" + "=" * 100)
    print("DIAGNÓSTICO DO TETO FÍSICO DFT (ITEM #6 DO ROADMAP): PERFORMANCE OOF vs |Delta_Ef| (meV/átomo)")
    print("=" * 100)
    print(f"{'Filtro |Delta_Ef|':24s} | {'N Mat.':>7s} | {'% Base':>7s} | {'F1 Orig (50f)':>14s} | {'F1 SuperEns (50f)':>18s} | {'ROC-AUC SuperEns':>16s}")
    print("-" * 100)

    # Probabilidade média OOF por material ao longo das 10 repetições
    p_orig_mean = oof_orig.mean(axis=1)
    p_ens_mean = oof_ens.mean(axis=1)

    for limiar in [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0]:
        if limiar == 0.0:
            mask = np.ones(len(df), dtype=bool)
            label = "Todos (2.153 materiais)"
        else:
            mask = (df["Abs_Delta_Ef_meV"].values >= limiar)
            label = f"|Delta_Ef| >= {limiar:4.1f} meV/at"

        n_m = int(mask.sum())
        if n_m < 50:
            continue
        pct = 100.0 * n_m / len(df)
        f1_o = f1_score(y[mask], (p_orig_mean[mask] >= 0.5).astype(int), average="weighted") * 100
        f1_e = f1_score(y[mask], (p_ens_mean[mask] >= 0.5).astype(int), average="weighted") * 100
        auc_e = roc_auc_score(y[mask], p_ens_mean[mask])
        print(f"{label:24s} | {n_m:7d} | {pct:6.1f}% | {f1_o:13.2f}% | {f1_e:17.2f}% | {auc_e:16.4f}")

    # Também avaliar na faixa de ruído numérico |Delta_Ef| < 2 meV/at vs >= 2 meV/at
    mask_noise = (df["Abs_Delta_Ef_meV"].values < 2.0)
    if mask_noise.sum() > 10:
        f1_noise = f1_score(y[mask_noise], (p_ens_mean[mask_noise] >= 0.5).astype(int), average="weighted") * 100
        auc_noise = roc_auc_score(y[mask_noise], p_ens_mean[mask_noise])
        print("-" * 100)
        print(f"Zona Quase-Degenerada (|Delta_Ef| < 2.0 meV/at, N={int(mask_noise.sum())}): F1 = {f1_noise:.2f}% | ROC-AUC = {auc_noise:.4f}")

    print("-" * 100)
    al = df["Alerta_Resumo"].values
    ad = df["Abs_Delta_Ef_meV"].values
    for lbl, m_st in [
        ("Alerta == OK", al == "OK"),
        ("OK & |dEf| >= 1 meV", (al == "OK") & (ad >= 1.0)),
        ("OK & |dEf| >= 2 meV", (al == "OK") & (ad >= 2.0)),
        ("OK & |dEf| >= 5 meV", (al == "OK") & (ad >= 5.0)),
        ("Alerta != OK", al != "OK"),
    ]:
        n_m = int(m_st.sum())
        if n_m > 10:
            f1_o = f1_score(y[m_st], (p_orig_mean[m_st] >= 0.5).astype(int), average="weighted") * 100
            f1_e = f1_score(y[m_st], (p_ens_mean[m_st] >= 0.5).astype(int), average="weighted") * 100
            auc_e = roc_auc_score(y[m_st], p_ens_mean[m_st])
            print(f"{lbl:24s} | {n_m:7d} | {100.0*n_m/len(df):6.1f}% | {f1_o:13.2f}% | {f1_e:17.2f}% | {auc_e:16.4f}")

    # Salvar CSV de diagnóstico por material
    df_out = df[["ID", "Target_GS", "Delta_Ef_meV", "Abs_Delta_Ef_meV", "Em_Trocaram", "Alerta_Resumo"]].copy()
    df_out["Prob_OOF_Orig"] = p_orig_mean
    df_out["Prob_OOF_SuperEns"] = p_ens_mean
    out_csv = os.path.join(OUT_DIR, "diagnostico_oof_por_delta_ef.csv")
    df_out.to_csv(out_csv, sep=";", index=False)
    print(f"\nDiagnóstico completo salvo em: {out_csv} (Tempo total: {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
