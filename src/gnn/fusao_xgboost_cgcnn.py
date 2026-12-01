"""
fusao_xgboost_cgcnn.py

Avalia de forma estritamente pareada (mesmos folds, mesmas amostras, teste t pareado):
  1. CGCNN Puro (só grafo do POSCAR: standard e mag)
  2. Baseline XGBoost Tabular (CV aninhada honesta: top-50 SHAP selecionadas só no treino de cada fold)
  3. Fusão Semântica no XGBoost (Top-50 tabulares do fold + predição OOF alinhada do CGCNN:
     proba_afm, logit_afm, confiança e interação com ExchPath_Ausente — evita o problema de
     rotação/permutação de base dos 64 neurônios ocultos entre redes treinadas em folds distintos!)
  4. Fusão Late-Ensemble / Blending Otimizado Out-of-Fold (combinação convexa de probabilidades
     P_final = (1 - w) * P_xgb + w * P_cgcnn, onde o peso ótimo w é aprendido APENAS nos folds
     de treino sem tocar no fold de teste)
  5. Fusão Dual (XGBoost Tabular + CGCNN Standard + CGCNN Mag combinados)
"""

import os
import sys
import glob
import argparse

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score
import xgboost as xgb
from xgboost import XGBClassifier

DATA_DIR = os.environ.get("FMAFM_DATA_DIR", os.path.join(os.getcwd(), "data"))

# Hiperparâmetros oficiais do modelo_final.py (ADR-010, trial 41)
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
    eval_metric="logloss",
    random_state=42,
    n_jobs=1,  # ADR-011: n_jobs=1 dentro de CV
)

eps = 1e-6


def engenharia_features(df):
    df = df.copy()
    if "Quadrupolo_YZ" in df.columns:
        df["Razao_Quad_YZ_Mag"] = df["Quadrupolo_YZ"] / (df["MAGMOM_Inicial_Media_Abs"] + eps)
    if "Octopolo_YYY" in df.columns:
        df["Razao_Oct_YYY_Mag"] = df["Octopolo_YYY"] / (df["MAGMOM_Inicial_Media_Abs"] + eps)
    if "Dipolo_Mag" in df.columns:
        df["Densidade_Dip_Mag"] = df["Dipolo_Mag"] * df["MAGMOM_Inicial_Soma_Abs"]
    if "Quadrupolo_Mag" in df.columns:
        df["Densidade_Quad_Mag"] = df["Quadrupolo_Mag"] * df["MAGMOM_Inicial_Soma_Abs"]
    if "Octopolo_Mag" in df.columns:
        df["Densidade_Oct_Mag"] = df["Octopolo_Mag"] * df["MAGMOM_Inicial_Soma_Abs"]
    if "Quadrupolo_Mag" in df.columns:
        df["Anisotropia_Relativa_Quad"] = df["Quadrupolo_Mag"] / (df["MAGMOM_Inicial_Soma_Abs"] + eps)
    return df


def selecionar_top_k_shap(X_tr: pd.DataFrame, y_tr: np.ndarray, k: int) -> list:
    """
    Calcula os valores SHAP exatos usando o motor nativo em C++ do próprio XGBoost
    (`pred_contribs=True`). Evita o bug de base_score do pacote shap com XGBoost >= 2.0.
    """
    if X_tr.shape[1] <= k:
        return list(X_tr.columns)
    modelo_rank = XGBClassifier(**PARAMS_XGB)
    modelo_rank.fit(X_tr, y_tr)
    booster = modelo_rank.get_booster()
    shap_vals = booster.predict(xgb.DMatrix(X_tr), pred_contribs=True)[:, :-1]
    imp = pd.Series(np.abs(shap_vals).mean(axis=0), index=X_tr.columns)
    return imp.sort_values(ascending=False).head(k).index.tolist()


def construir_features_semanticas_gnn(proba_afm: np.ndarray, exch_ausente: np.ndarray, prefixo="cgcnn") -> pd.DataFrame:
    """
    Extrai features invariantes a rotação de camada oculta a partir da predição OOF do CGCNN:
      - proba_afm: probabilidade P(AFM | grafo)
      - logit_afm: log(p / (1 - p)), lineariza a saída da log_softmax da GNN
      - confianca: |2*p - 1|, quão certeza a GNN tem na geometria
      - proba_x_sem_exch: p * (1 se ExchPath_NumPares == 0 senão 0), permitindo ao XGBoost
        apoiar-se mais na GNN quando o CrystalNN não encontrou ponte M-X-M até 4.0 Å (42,2% dos casos).
    """
    p_clip = np.clip(proba_afm, 1e-4, 1.0 - 1e-4)
    logit = np.log(p_clip / (1.0 - p_clip))
    confianca = np.abs(2.0 * p_clip - 1.0)
    return pd.DataFrame({
        f"{prefixo}_proba_afm": p_clip,
        f"{prefixo}_logit_afm": logit,
        f"{prefixo}_confianca": confianca,
        f"{prefixo}_proba_sem_exch": p_clip * exch_ausente,
    })


def encontrar_melhor_peso_ensemble(y_tr, p_xgb_tr, p_gnn_tr):
    """
    Busca em grade no conjunto de treino o peso w in [0.0, 0.50] que maximiza o F1 ponderado
    da combinação convexa (1 - w) * p_xgb + w * p_gnn.
    """
    melhor_w = 0.15
    melhor_f1 = -1.0
    for w in np.linspace(0.0, 0.45, 46):
        p_mix = (1.0 - w) * p_xgb_tr + w * p_gnn_tr
        f1 = f1_score(y_tr, (p_mix >= 0.5).astype(int), average="weighted")
        if f1 > melhor_f1:
            melhor_f1 = f1
            melhor_w = float(w)
    return melhor_w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=os.path.join(DATA_DIR, "dataset_ml_multipolos_com_estrutura_e_composicao.csv"))
    ap.add_argument("--data-root", default=os.path.expanduser("~/cgcnn_root"))
    ap.add_argument("--oof-dir", default=os.path.expanduser("~/cgcnn_results"))
    args = ap.parse_args()

    print("Carregando dataset tabular...")
    df_tab = pd.read_csv(args.dataset, sep=";")
    df_tab["ID"] = df_tab["ID"].astype(str)
    df_tab = engenharia_features(df_tab)

    colunas_ignorar = ["ID", "ID_x", "ID_y", "Sistema", "GS", "Target_GS"]
    colunas_ignorar = [c for c in colunas_ignorar if c in df_tab.columns]
    features_tab = [c for c in df_tab.columns if c not in colunas_ignorar]
    X_tab_full = pd.get_dummies(df_tab[features_tab], drop_first=True)

    # Indicador de ausência de caminho de superexchange M-X-M (42.2% das amostras)
    if "ExchPath_NumPares" in df_tab.columns:
        exch_ausente_full = ((df_tab["ExchPath_NumPares"].fillna(0) == 0)).astype(float).values
    else:
        exch_ausente_full = np.zeros(len(df_tab), dtype=float)

    arqs_std = sorted(glob.glob(os.path.join(args.oof_dir, "standard", "oof_rep_r*.csv")))
    arqs_mag = sorted(glob.glob(os.path.join(args.oof_dir, "mag", "oof_rep_r*.csv")))

    if not arqs_std and not arqs_mag:
        sys.exit(f"[ERRO] Nenhum arquivo oof_rep_r*.csv encontrado em {args.oof_dir}")

    # Mapeia rep -> caminho do arquivo
    map_std = {int(os.path.basename(p).split("_r")[-1].split(".")[0]): p for p in arqs_std}
    map_mag = {int(os.path.basename(p).split("_r")[-1].split(".")[0]): p for p in arqs_mag}
    reps_comuns = sorted(set(map_std.keys()) & set(map_mag.keys()))

    print(f"Repetições encontradas com Standard e Mag completos: {reps_comuns} ({len(reps_comuns)*5} folds)")

    registros = []

    for rep in reps_comuns:
        df_std = pd.read_csv(map_std[rep], sep=";")
        df_mag = pd.read_csv(map_mag[rep], sep=";")
        df_std["ID"] = df_std["ID"].astype(str)
        df_mag["ID"] = df_mag["ID"].astype(str)

        df_m = df_tab[["ID", "Target_GS"]].merge(
            df_std[["ID", "fold", "cgcnn_proba_afm"]].rename(columns={"cgcnn_proba_afm": "p_std"}),
            on="ID", how="inner"
        ).merge(
            df_mag[["ID", "cgcnn_proba_afm"]].rename(columns={"cgcnn_proba_afm": "p_mag"}),
            on="ID", how="inner"
        )

        X_tab = X_tab_full.reset_index(drop=True)
        y = df_m["Target_GS"].values
        folds_arr = df_m["fold"].values
        p_std = df_m["p_std"].values
        p_mag = df_m["p_mag"].values

        feats_std = construir_features_semanticas_gnn(p_std, exch_ausente_full, prefixo="cgcnn_std")
        feats_mag = construir_features_semanticas_gnn(p_mag, exch_ausente_full, prefixo="cgcnn_mag")

        # Calcula pred_proba Out-of-Fold do XGBoost Tabular para toda a repetição r
        p_xgb_oof = np.zeros(len(y), dtype=float)
        top50_por_fold = {}

        for fold in range(5):
            mask_te = (folds_arr == fold)
            mask_tr = ~mask_te
            top50 = selecionar_top_k_shap(X_tab.loc[mask_tr], y[mask_tr], k=50)
            top50_por_fold[fold] = top50

            modelo_xgb = XGBClassifier(**PARAMS_XGB)
            modelo_xgb.fit(X_tab.loc[mask_tr, top50], y[mask_tr])
            p_xgb_oof[mask_te] = modelo_xgb.predict_proba(X_tab.loc[mask_te, top50])[:, 1]

        # Avalia todas as arquiteturas fold a fold
        for fold in range(5):
            mask_te = (folds_arr == fold)
            mask_tr = ~mask_te
            y_tr, y_te = y[mask_tr], y[mask_te]
            top50 = top50_por_fold[fold]

            # 1. Modelos individuais no fold de teste
            f1_xgb = float(f1_score(y_te, (p_xgb_oof[mask_te] >= 0.5).astype(int), average="weighted"))
            f1_std = float(f1_score(y_te, (p_std[mask_te] >= 0.5).astype(int), average="weighted"))
            f1_mag = float(f1_score(y_te, (p_mag[mask_te] >= 0.5).astype(int), average="weighted"))
            p_gnn_dual_te = 0.5 * (p_std[mask_te] + p_mag[mask_te])
            f1_gnn_dual = float(f1_score(y_te, (p_gnn_dual_te >= 0.5).astype(int), average="weighted"))

            # 2. Fusão Feature-Level Semântica (Top-50 + 4 features semânticas do CGCNN)
            X_stack_std = pd.concat([X_tab[top50], feats_std], axis=1)
            m_st_std = XGBClassifier(**PARAMS_XGB)
            m_st_std.fit(X_stack_std.loc[mask_tr], y_tr)
            p_stack_std_te = m_st_std.predict_proba(X_stack_std.loc[mask_te])[:, 1]
            f1_stack_std = float(f1_score(y_te, (p_stack_std_te >= 0.5).astype(int), average="weighted"))

            X_stack_mag = pd.concat([X_tab[top50], feats_mag], axis=1)
            m_st_mag = XGBClassifier(**PARAMS_XGB)
            m_st_mag.fit(X_stack_mag.loc[mask_tr], y_tr)
            p_stack_mag_te = m_st_mag.predict_proba(X_stack_mag.loc[mask_te])[:, 1]
            f1_stack_mag = float(f1_score(y_te, (p_stack_mag_te >= 0.5).astype(int), average="weighted"))

            X_stack_dual = pd.concat([X_tab[top50], feats_std, feats_mag], axis=1)
            m_st_dual = XGBClassifier(**PARAMS_XGB)
            m_st_dual.fit(X_stack_dual.loc[mask_tr], y_tr)
            p_stack_dual_te = m_st_dual.predict_proba(X_stack_dual.loc[mask_te])[:, 1]
            f1_stack_dual = float(f1_score(y_te, (p_stack_dual_te >= 0.5).astype(int), average="weighted"))

            # 3. Fusão Late-Ensemble / Blending Out-of-Fold (peso w otimizado SÓ nos 4 folds de treino!)
            w_std = encontrar_melhor_peso_ensemble(y_tr, p_xgb_oof[mask_tr], p_std[mask_tr])
            p_ens_std = (1.0 - w_std) * p_xgb_oof[mask_te] + w_std * p_std[mask_te]
            f1_ens_std = float(f1_score(y_te, (p_ens_std >= 0.5).astype(int), average="weighted"))

            w_mag = encontrar_melhor_peso_ensemble(y_tr, p_xgb_oof[mask_tr], p_mag[mask_tr])
            p_ens_mag = (1.0 - w_mag) * p_xgb_oof[mask_te] + w_mag * p_mag[mask_te]
            f1_ens_mag = float(f1_score(y_te, (p_ens_mag >= 0.5).astype(int), average="weighted"))

            p_gnn_dual_tr = 0.5 * (p_std[mask_tr] + p_mag[mask_tr])
            w_dual = encontrar_melhor_peso_ensemble(y_tr, p_xgb_oof[mask_tr], p_gnn_dual_tr)
            p_ens_dual = (1.0 - w_dual) * p_xgb_oof[mask_te] + w_dual * p_gnn_dual_te
            f1_ens_dual = float(f1_score(y_te, (p_ens_dual >= 0.5).astype(int), average="weighted"))

            auc_xgb = float(roc_auc_score(y_te, p_xgb_oof[mask_te]))
            auc_ens_dual = float(roc_auc_score(y_te, p_ens_dual))

            print(f"  [r{rep} f{fold}] XGB_Tab={f1_xgb:.4f} | CGCNN(std={f1_std:.4f}, mag={f1_mag:.4f}, dual={f1_gnn_dual:.4f}) | "
                  f"Stack(mag={f1_stack_mag:.4f}) | Ensemble(std={f1_ens_std:.4f}, mag={f1_ens_mag:.4f}, dual={f1_ens_dual:.4f})")

            registros.append({
                "rep": rep,
                "fold": fold,
                "f1_xgb_tabular": f1_xgb,
                "f1_cgcnn_std": f1_std,
                "f1_cgcnn_mag": f1_mag,
                "f1_cgcnn_dual": f1_gnn_dual,
                "f1_stack_std": f1_stack_std,
                "f1_stack_mag": f1_stack_mag,
                "f1_stack_dual": f1_stack_dual,
                "f1_ensemble_std": f1_ens_std,
                "f1_ensemble_mag": f1_ens_mag,
                "f1_ensemble_dual": f1_ens_dual,
                "auc_xgb_tabular": auc_xgb,
                "auc_ensemble_dual": auc_ens_dual,
                "w_dual": w_dual,
            })

    df_res = pd.DataFrame(registros)

    print("\n" + "=" * 80)
    print(f"RELATÓRIO ESTATÍSTICO PAREADO ({len(df_res)} folds avaliados)")
    print("=" * 80)

    base = df_res["f1_xgb_tabular"].values

    modelos = [
        ("1. CGCNN Puro Standard (92 dims)", "f1_cgcnn_std"),
        ("2. CGCNN Puro Mag (96 dims)", "f1_cgcnn_mag"),
        ("3. CGCNN Ensemble Dual (Std + Mag)", "f1_cgcnn_dual"),
        ("4. XGBoost Tabular (CV aninhada top-50)", "f1_xgb_tabular"),
        ("5. Fusão Stacking Semântico (XGB + CGCNN Std)", "f1_stack_std"),
        ("6. Fusão Stacking Semântico (XGB + CGCNN Mag)", "f1_stack_mag"),
        ("7. Fusão Stacking Semântico (XGB + Dual)", "f1_stack_dual"),
        ("8. Fusão Late-Ensemble OOF (XGB + CGCNN Std)", "f1_ensemble_std"),
        ("9. Fusão Late-Ensemble OOF (XGB + CGCNN Mag)", "f1_ensemble_mag"),
        ("10. Fusão Late-Ensemble OOF (XGB + CGCNN Dual)", "f1_ensemble_dual"),
    ]

    for titulo, col in modelos:
        arr = df_res[col].values
        diff = arr.mean() - base.mean()
        if col == "f1_xgb_tabular":
            print(f"{titulo:<48}: {arr.mean():.4f} +/- {arr.std():.4f}  [BASELINE]")
        else:
            t_stat, p_val = stats.ttest_rel(arr, base)
            vitorias = int((arr > base).sum())
            empates = int((arr == base).sum())
            print(f"{titulo:<48}: {arr.mean():.4f} +/- {arr.std():.4f}  "
                  f"(diff={diff:+.4f} | t={t_stat:+.3f}, p={p_val:.4f} | vit={vitorias}/{len(arr)}, emp={empates})")

    print("-" * 80)
    auc_b = df_res["auc_xgb_tabular"].values
    auc_e = df_res["auc_ensemble_dual"].values
    t_auc, p_auc = stats.ttest_rel(auc_e, auc_b)
    print(f"ROC-AUC XGBoost Tabular                         : {auc_b.mean():.4f} +/- {auc_b.std():.4f}")
    print(f"ROC-AUC Fusão Late-Ensemble Dual                : {auc_e.mean():.4f} +/- {auc_e.std():.4f} "
          f"(diff={auc_e.mean()-auc_b.mean():+.4f} | t={t_auc:+.3f}, p={p_auc:.4f})")

    out_csv = os.path.join(args.oof_dir, "comparacao_pareada_fusao_cgcnn_xgboost.csv")
    df_res.to_csv(out_csv, sep=";", index=False)
    print(f"\nTabela completa por fold salva em: {out_csv}")


if __name__ == "__main__":
    main()
