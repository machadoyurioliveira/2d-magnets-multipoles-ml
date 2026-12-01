"""
opcao_b_subconjunto_limpo.py  (Opcao B)

Compara, nos MESMOS 50 folds (RepeatedStratifiedKFold 5x10, random_state=42, folds definidos no
dataset COMPLETO), o desempenho no subconjunto "limpo" (sem os 255 INVERTEU) vs. completo:
  FULL_all   : treina no treino completo, avalia em TODA a validacao        (numero oficial)
  FULL_clean : treina no treino completo, avalia so em validacao limpa
  FULL_inv   : treina no treino completo, avalia so nos INVERTEU da validacao
  CLEAN_clean: treina so no treino limpo,  avalia so em validacao limpa      (benchmark limpo)
FULL_clean vs CLEAN_clean usam as mesmas amostras de teste -> t pareado valido.
"""
import os
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score
from xgboost import XGBClassifier

from fusao_xgboost_cgcnn import PARAMS_XGB, engenharia_features
from diagnostico_delta_ef_e_colapsos import (
    carregar_relatorios_dft, selecionar_top_k_fast, DATA_GKA_V2, OUT_DIR,
)

warnings.filterwarnings("ignore")
K = 50


def f1w(y, p):
    return f1_score(y, (p >= 0.5).astype(int), average="weighted")


def main():
    t0 = time.time()
    df = pd.read_csv(DATA_GKA_V2, sep=";")
    df["ID"] = df["ID"].astype(str)
    _, _, res_map = carregar_relatorios_dft()
    alerta = df["ID"].map(lambda x: res_map.get(x, {}).get("Alerta_Resumo", "")).values
    inv = np.array(["INVERTEU" in a for a in alerta])
    clean = ~inv
    y = df["Target_GS"].values.astype(int)
    print(f"Completo: {len(df)} (AFM {y.mean():.3f}) | Limpo: {clean.sum()} (AFM {y[clean].mean():.3f}) | INVERTEU: {inv.sum()}")

    X = engenharia_features(df)
    drop = {"ID", "Target_GS", "target", "GS", "Sistema", "Layer_Group"}
    drop |= {c for c in X.columns if c.startswith("fold_r")}
    X = X.drop(columns=[c for c in X.columns if c in drop], errors="ignore")
    X = X.select_dtypes(include=[np.number, bool]).astype(float)
    assert not any("Delta_Ef" in c for c in X.columns)

    P = dict(PARAMS_XGB)
    P["n_jobs"] = 8
    rows = []
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    for idx, (tr, va) in enumerate(rskf.split(X, y)):
        r, f = divmod(idx, 5)
        if f == 0:
            t_rep = time.time()
        seed = 42 + r * 10 + f

        # Treino completo
        top = selecionar_top_k_fast(X.iloc[tr], y[tr], k=K, seed=seed)
        m = XGBClassifier(**{**P, "random_state": seed})
        m.fit(X.iloc[tr][top], y[tr])
        p_full = m.predict_proba(X.iloc[va][top])[:, 1]

        # Treino limpo
        trc = tr[clean[tr]]
        top_c = selecionar_top_k_fast(X.iloc[trc], y[trc], k=K, seed=seed)
        mc = XGBClassifier(**{**P, "random_state": seed})
        mc.fit(X.iloc[trc][top_c], y[trc])
        vac = va[clean[va]]
        p_cc = mc.predict_proba(X.iloc[vac][top_c])[:, 1]

        mv_clean = clean[va]
        mv_inv = inv[va]
        row = {
            "rep": r, "fold": f,
            "f1_full_all": f1w(y[va], p_full), "auc_full_all": roc_auc_score(y[va], p_full),
            "f1_full_clean": f1w(y[va][mv_clean], p_full[mv_clean]),
            "auc_full_clean": roc_auc_score(y[va][mv_clean], p_full[mv_clean]),
            "f1_clean_clean": f1w(y[vac], p_cc), "auc_clean_clean": roc_auc_score(y[vac], p_cc),
        }
        if mv_inv.sum() > 0:
            row["acc_full_inv"] = ((p_full[mv_inv] >= 0.5).astype(int) == y[va][mv_inv]).mean()
        rows.append(row)
        if f == 4:
            d = pd.DataFrame([x for x in rows if x["rep"] == r])
            print(f"  [r{r} {time.time()-t_rep:.0f}s] full_all={d.f1_full_all.mean():.4f} | "
                  f"full_clean={d.f1_full_clean.mean():.4f} | clean_clean={d.f1_clean_clean.mean():.4f}")

    res = pd.DataFrame(rows)
    print("\n" + "=" * 100)
    print("OPCAO B - COMPLETO vs LIMPO (50 folds)")
    print("=" * 100)
    for nome, c in [("Completo (oficial): treino completo, teste completo", "full_all"),
                    ("Treino completo, teste LIMPO", "full_clean"),
                    ("Treino LIMPO, teste LIMPO (benchmark limpo)", "clean_clean")]:
        v, a = res[f"f1_{c}"].values, res[f"auc_{c}"].values
        print(f"{nome:55s} | F1 = {v.mean()*100:.2f}% +/- {v.std(ddof=1)*100:.2f}% | AUC = {a.mean():.4f}")
    t, p = ttest_rel(res.f1_clean_clean, res.f1_full_clean)
    print(f"\nTreino limpo vs completo no MESMO teste limpo: {(res.f1_clean_clean.mean()-res.f1_full_clean.mean())*100:+.2f} pp "
          f"(t={t:+.3f}, p={p:.5f}, vit={(res.f1_clean_clean>res.f1_full_clean).sum()}/50)")
    print(f"Acuracia nos INVERTEU (treino completo): {res.acc_full_inv.mean()*100:.2f}%")
    res.to_csv(os.path.join(OUT_DIR, "opcao_b_limpo_vs_completo.csv"), sep=";", index=False)
    print(f"\nSalvo em {OUT_DIR}/opcao_b_limpo_vs_completo.csv (tempo {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
