"""
cv50_gka_oficial.py

Executa a Validação Cruzada Aninhada Oficial de 50 Folds (5-fold x 10 repetições, ADR-001 e ADR-009):
  - Em cada um dos 50 folds (r0..r9 de cv_folds.csv), seleciona as Top-50 features via TreeSHAP
    nativo em C++ ESTRITAMENTE no conjunto de treino daquele fold (zero vazamento de seleção!).
  - Compara fold a fold (teste t pareado sobre N = 50 folds):
      1. Baseline Oficial (Multipolos + Estrutura POSCAR + Magpie -> Top-50 SHAP por fold)
      2. Novo Modelo GKA Desacoplado (+32 features físicas Metal Magnético vs Ligante e
         geometria 3D estendida M-M 6.5 Å / ângulo M-X-M direto com 86.3% de cobertura -> Top-50 SHAP por fold)
      3. Ensemble Físico Pareado (0.5 * XGB_Baseline + 0.5 * XGB_GKA)
  - Salva o novo dataset enriquecido em CSV (sep=';', ADR-013) e o relatório completo dos 50 folds.
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score, matthews_corrcoef, balanced_accuracy_score
import xgboost as xgb
from xgboost import XGBClassifier

from fusao_xgboost_cgcnn import PARAMS_XGB, engenharia_features, selecionar_top_k_shap
from test_gka_completo import extrair_gka_avancado, DATA_CSV, CGCNN_ROOT, OOF_DIR

OUT_DATASET_GKA = "/home/m.yuri/dados/dataset_ml_multipolos_estrut_comp_gka.csv"
OUT_CV50_CSV = "/home/m.yuri/cgcnn_results/cv50_nested_baseline_vs_gka.csv"


def main():
    t0 = time.time()
    print("=" * 90)
    print("VALIDAÇÃO CRUZADA ANINHADA OFICIAL (50 FOLDS = 5x10) — BASELINE vs. GKA DESACOPLADO")
    print("=" * 90)

    df_tab = pd.read_csv(DATA_CSV, sep=";")
    df_tab["ID"] = df_tab["ID"].astype(str)

    print("1. Extraindo 32 descritores físicos GKA (Metal Magnético vs. Ligante + Geometria 3D dos CIFs)...")
    X_gka_raw = extrair_gka_avancado(df_tab, CGCNN_ROOT)

    # Salva o novo dataset oficial enriquecido (ADR-013: sep=';')
    df_enriquecido = pd.concat([df_tab.reset_index(drop=True), X_gka_raw.reset_index(drop=True)], axis=1)
    df_enriquecido.to_csv(OUT_DATASET_GKA, sep=";", index=False)
    print(f"   Dataset enriquecido salvo em: {OUT_DATASET_GKA} ({df_enriquecido.shape[0]} x {df_enriquecido.shape[1]})")

    df_work = engenharia_features(df_tab)
    cols_ign = [c for c in ["ID", "ID_x", "ID_y", "Sistema", "GS", "Target_GS"] if c in df_work.columns]
    X_orig = pd.get_dummies(df_work[[c for c in df_work.columns if c not in cols_ign]], drop_first=True).reset_index(drop=True)
    X_plus = pd.concat([X_orig, X_gka_raw.reset_index(drop=True)], axis=1)
    y = df_work["Target_GS"].values

    df_folds = pd.read_csv(os.path.join(CGCNN_ROOT, "cv_folds.csv"))
    df_folds["ID"] = df_folds["ID"].astype(str)
    df_folds = df_tab[["ID"]].merge(df_folds, on="ID", how="inner")

    registros = []
    contagem_gka = pd.Series(0, index=X_gka_raw.columns)

    print("\n2. Rodando CV Aninhada (seleção SHAP Top-50 dentro de cada um dos 50 folds)...")
    for rep in range(10):
        col_rep = f"r{rep}"
        folds_arr = df_folds[col_rep].values
        t_rep = time.time()

        for fold in range(5):
            te = (folds_arr == fold)
            tr = ~te
            y_tr, y_te = y[tr], y[te]

            # Baseline Original (Top-50 SHAP no treino)
            top50_o = selecionar_top_k_shap(X_orig.loc[tr], y_tr, k=50)
            clf_o = XGBClassifier(**PARAMS_XGB)
            clf_o.fit(X_orig.loc[tr, top50_o], y_tr)
            po = clf_o.predict_proba(X_orig.loc[te, top50_o])[:, 1]

            # Novo GKA Desacoplado (Top-50 SHAP no treino)
            top50_g = selecionar_top_k_shap(X_plus.loc[tr], y_tr, k=50)
            for c in top50_g:
                if c in contagem_gka.index:
                    contagem_gka[c] += 1
            clf_g = XGBClassifier(**PARAMS_XGB)
            clf_g.fit(X_plus.loc[tr, top50_g], y_tr)
            pg = clf_g.predict_proba(X_plus.loc[te, top50_g])[:, 1]

            # Ensemble Físico (Baseline + GKA)
            pe = 0.40 * po + 0.60 * pg

            registros.append({
                "rep": rep, "fold": fold,
                "f1_orig": f1_score(y_te, (po >= 0.5).astype(int), average="weighted"),
                "f1_gka": f1_score(y_te, (pg >= 0.5).astype(int), average="weighted"),
                "f1_ens": f1_score(y_te, (pe >= 0.5).astype(int), average="weighted"),
                "auc_orig": roc_auc_score(y_te, po),
                "auc_gka": roc_auc_score(y_te, pg),
                "auc_ens": roc_auc_score(y_te, pe),
                "mcc_orig": matthews_corrcoef(y_te, (po >= 0.5).astype(int)),
                "mcc_gka": matthews_corrcoef(y_te, (pg >= 0.5).astype(int)),
                "mcc_ens": matthews_corrcoef(y_te, (pe >= 0.5).astype(int)),
            })

        df_partial = pd.DataFrame(registros)
        df_rep = df_partial[df_partial["rep"] == rep]
        print(f"  [Rep r{rep} concluída em {time.time()-t_rep:.1f}s] "
              f"F1_Orig={df_rep['f1_orig'].mean():.4f} | F1_GKA={df_rep['f1_gka'].mean():.4f} | "
              f"F1_Ens={df_rep['f1_ens'].mean():.4f} | AUC_GKA={df_rep['auc_gka'].mean():.4f}")

    df_res = pd.DataFrame(registros)
    df_res.to_csv(OUT_CV50_CSV, sep=";", index=False)

    print("\n" + "=" * 95)
    print("RESULTADO OFICIAL — CV ANINHADA 5x10 (50 FOLDS, ZERO VAZAMENTO DE SELEÇÃO)")
    print("=" * 95)
    b_f1 = df_res["f1_orig"].values
    b_auc = df_res["auc_orig"].values
    b_mcc = df_res["mcc_orig"].values

    print(f"{'1. Baseline XGBoost Original (Top-50 SHAP)':<46} | "
          f"F1 = {b_f1.mean()*100:.2f}% +/- {b_f1.std()*100:.2f}% | "
          f"AUC = {b_auc.mean():.4f} | MCC = {b_mcc.mean():.4f}")

    for nome, cf, ca, cm in [
        ("2. XGBoost + Desacoplamento GKA (Top-50 SHAP)", "f1_gka", "auc_gka", "mcc_gka"),
        ("3. Ensemble Físico (0.4*Orig + 0.6*GKA)", "f1_ens", "auc_ens", "mcc_ens"),
    ]:
        f1s = df_res[cf].values
        aucs = df_res[ca].values
        mccs = df_res[cm].values
        df1 = (f1s.mean() - b_f1.mean()) * 100
        dauc = aucs.mean() - b_auc.mean()
        tf, pf = stats.ttest_rel(f1s, b_f1)
        ta, pa = stats.ttest_rel(aucs, b_auc)
        vit = int((f1s > b_f1).sum())
        emp = int((f1s == b_f1).sum())
        print(f"{nome:<46} | "
              f"F1 = {f1s.mean()*100:.2f}% +/- {f1s.std()*100:.2f}% ({df1:+.2f} pp, t={tf:+.3f}, p={pf:.5f}, vit={vit}/50, emp={emp}) | "
              f"AUC = {aucs.mean():.4f} ({dauc:+.4f}, p={pa:.5f}) | MCC = {mccs.mean():.4f}")

    print("\nTop-12 Features GKA mais selecionadas pelo SHAP nos 50 folds:")
    print(contagem_gka[contagem_gka > 0].sort_values(ascending=False).head(12).to_string())
    print(f"\nTempo total: {time.time()-t0:.1f}s | Resultados salvos em: {OUT_CV50_CSV}")


if __name__ == "__main__":
    main()
