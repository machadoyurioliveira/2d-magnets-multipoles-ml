"""
stage2_colapso_xgb.py  (Opcao A)

Dois estagios, 50 folds (RepeatedStratifiedKFold 5x10, random_state=42; mesmos folds de
diagnostico_delta_ef_e_colapsos.py):
  Estagio 1: classificador do evento "AFM colapsa p/ FM no SCF" (Alerta == INVERTEU (AFM->FM)).
             Treinado so no fold de treino; p_colapso do treino e OOF interno (5-fold).
  Estagio 2: XGBoost do rotulo oficial com a feature P_colapso e/ou pesos por |Delta_Ef|.
Zero vazamento: Delta_Ef/Alerta sao usados apenas como ALVO/PESO nas amostras de TREINO.
Variantes: base | pesos | colapso | colapso+pesos
"""
import os
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score
from xgboost import XGBClassifier

from fusao_xgboost_cgcnn import PARAMS_XGB, engenharia_features
from diagnostico_delta_ef_e_colapsos import (
    carregar_relatorios_dft, selecionar_top_k_fast, DATA_GKA_V2, OUT_DIR,
)

warnings.filterwarnings("ignore")
TAU, W_MIN, K = 2.0, 0.25, 50


def main():
    t0 = time.time()
    df = pd.read_csv(DATA_GKA_V2, sep=";")
    df["ID"] = df["ID"].astype(str)
    delta_map, _, res_map = carregar_relatorios_dft()
    d_ef = df["ID"].map(lambda x: delta_map.get(x, {}).get("Delta_Ef_meV", np.nan)).values
    absd = np.abs(d_ef)
    alerta = df["ID"].map(lambda x: res_map.get(x, {}).get("Alerta_Resumo", "")).values
    y = df["Target_GS"].values.astype(int)
    col = np.array(["INVERTEU (AFM" in a for a in alerta]).astype(int)
    w_all = np.where(np.isnan(absd), 1.0, np.clip(absd / TAU, W_MIN, 1.0))
    print(f"Colapso AFM->FM: {col.sum()} materiais | rotulo AFM entre eles: {y[col == 1].mean():.3f}")

    X = engenharia_features(df)
    drop = {"ID", "Target_GS", "target", "GS", "Sistema", "Layer_Group"}
    drop |= {c for c in X.columns if c.startswith("fold_r")}
    X = X.drop(columns=[c for c in X.columns if c in drop], errors="ignore")
    X = X.select_dtypes(include=[np.number, bool]).astype(float)
    assert not any("Delta_Ef" in c for c in X.columns)
    print(f"Features: {X.shape[1]}")

    P = dict(PARAMS_XGB)
    P["n_jobs"] = 8
    nomes = ["base", "pesos", "colapso", "colapso+pesos"]
    rows = []
    oof = {n: np.zeros((len(df), 10)) for n in nomes}
    oof_col = np.zeros((len(df), 10))

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    for idx, (tr, va) in enumerate(rskf.split(X, y)):
        r, f = divmod(idx, 5)
        if f == 0:
            t_rep = time.time()
        seed = 42 + r * 10 + f
        Xtr, Xva = X.iloc[tr], X.iloc[va]
        ytr, yva, ctr, cva, wtr = y[tr], y[va], col[tr], col[va], w_all[tr]

        # ---- Estagio 1 ----
        top_c = selecionar_top_k_fast(Xtr, ctr, k=40, seed=seed)
        pc_tr = np.zeros(len(tr))
        for itr, iva in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr, ctr):
            m1 = XGBClassifier(**{**P, "random_state": seed})
            m1.fit(Xtr.iloc[itr][top_c], ctr[itr])
            pc_tr[iva] = m1.predict_proba(Xtr.iloc[iva][top_c])[:, 1]
        m1 = XGBClassifier(**{**P, "random_state": seed})
        m1.fit(Xtr[top_c], ctr)
        pc_va = m1.predict_proba(Xva[top_c])[:, 1]
        oof_col[va, r] = pc_va
        auc_col = roc_auc_score(cva, pc_va) if cva.sum() > 0 else np.nan

        # ---- Estagio 2 ----
        Xtr2, Xva2 = Xtr.copy(), Xva.copy()
        Xtr2["P_colapso"], Xva2["P_colapso"] = pc_tr, pc_va
        top_b = selecionar_top_k_fast(Xtr, ytr, k=K, seed=seed)
        top_s = selecionar_top_k_fast(Xtr2, ytr, k=K, seed=seed)
        if "P_colapso" not in top_s:
            top_s = top_s[:-1] + ["P_colapso"]

        cfg = {
            "base": (Xtr, Xva, top_b, None),
            "pesos": (Xtr, Xva, top_b, wtr),
            "colapso": (Xtr2, Xva2, top_s, None),
            "colapso+pesos": (Xtr2, Xva2, top_s, wtr),
        }
        row = {"rep": r, "fold": f, "auc_colapso": auc_col}
        for n, (A, B, top, w) in cfg.items():
            m = XGBClassifier(**{**P, "random_state": seed})
            m.fit(A[top], ytr, sample_weight=w)
            p = m.predict_proba(B[top])[:, 1]
            oof[n][va, r] = p
            row[f"f1_{n}"] = f1_score(yva, (p >= 0.5).astype(int), average="weighted")
            row[f"auc_{n}"] = roc_auc_score(yva, p)
        rows.append(row)
        if f == 4:
            d = pd.DataFrame([x for x in rows if x["rep"] == r])
            print(f"  [r{r} {time.time()-t_rep:.0f}s] " + " | ".join(
                f"{n}={d['f1_'+n].mean():.4f}" for n in nomes) + f" | AUC_colapso={d['auc_colapso'].mean():.3f}")

    res = pd.DataFrame(rows)
    print("\n" + "=" * 100)
    print("RESULTADO 50 FOLDS - ESTAGIO 1 (colapso) + ESTAGIO 2")
    print("=" * 100)
    print(f"AUC do estagio 1 (detectar colapso AFM->FM): {res['auc_colapso'].mean():.4f} +/- {res['auc_colapso'].std():.4f}")
    b = res["f1_base"].values
    ba = res["auc_base"].values
    for n in nomes:
        v, va_ = res[f"f1_{n}"].values, res[f"auc_{n}"].values
        if n == "base":
            print(f"{n:15s} | F1 = {v.mean()*100:.2f}% +/- {v.std(ddof=1)*100:.2f}% | AUC = {va_.mean():.4f}")
        else:
            t, p = ttest_rel(v, b)
            _, pa = ttest_rel(va_, ba)
            print(f"{n:15s} | F1 = {v.mean()*100:.2f}% +/- {v.std(ddof=1)*100:.2f}% ({(v.mean()-b.mean())*100:+.2f} pp, "
                  f"t={t:+.3f}, p={p:.5f}, vit={(v>b).sum()}/50) | AUC = {va_.mean():.4f} ({va_.mean()-ba.mean():+.4f}, p={pa:.5f})")

    print("\nPor coorte (prob. media OOF das 10 reps, so diagnostico):")
    coortes = [("Todos", np.ones(len(df), bool)), ("Colapso AFM->FM", col == 1),
               ("dEf==0", absd == 0), ("dEf>=2", absd >= 2), ("Sem colapso", col == 0)]
    print(f"{'Coorte':18s} | {'N':>5s} | " + " | ".join(f"{n:>14s}" for n in nomes))
    for nome, m in coortes:
        acc = [((oof[n].mean(1)[m] >= 0.5).astype(int) == y[m]).mean() * 100 for n in nomes]
        print(f"{nome:18s} | {int(m.sum()):5d} | " + " | ".join(f"{a:13.2f}%" for a in acc))
    out = pd.DataFrame({"ID": df["ID"], "Target_GS": y, "colapso": col, "p_colapso": oof_col.mean(1)})
    for n in nomes:
        out[f"p_{n}"] = oof[n].mean(1)
    out.to_csv(os.path.join(OUT_DIR, "stage2_colapso_oof.csv"), sep=";", index=False)
    res.to_csv(os.path.join(OUT_DIR, "stage2_colapso_folds.csv"), sep=";", index=False)
    print(f"\nSalvo em {OUT_DIR} (tempo total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
