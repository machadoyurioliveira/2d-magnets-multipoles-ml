"""
gerar_interpretabilidade_shap.py

Gera análise de interpretabilidade física Out-of-Fold (50 folds, 5x10) no dataset
oficial corrigido (2.153 materiais), usando TreeSHAP nativo do XGBoost
(`pred_contribs=True`) para evitar o bug do pacote shap com XGBoost >= 2.0 (ADR).

Saídas:
  - results/shap_interpretabilidade_50folds.csv (ranking completo + frequência em 50 folds + direção)
  - docs/figuras/fig1_shap_beeswarm_top20.png (Importância por família + Beeswarm OOF)
  - docs/figuras/fig2_fisica_gka_dependencia.png (Curvas de dependência SHAP x GKA/Eletrônica/Multipolo)
"""
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import spearmanr
from sklearn.model_selection import RepeatedStratifiedKFold
import xgboost as xgb
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "gnn"))

from fusao_xgboost_cgcnn import PARAMS_XGB, engenharia_features
from diagnostico_delta_ef_e_colapsos import selecionar_top_k_fast

DATA_PATH = os.path.join(ROOT, "data", "dataset_ml_multipolos_estrut_comp_gka_v2_corrigido.csv")
OUT_CSV = os.path.join(ROOT, "results", "shap_interpretabilidade_50folds.csv")
FIG_DIR = os.path.join(ROOT, "docs", "figuras")

CAMPEAS = [
    "ELEC_Zval_por_atomo", "OXI_spin_hund_ion_M", "GKA2_ratio_d2_d1_MM",
    "GKA2_desvio_90_mean", "GKA2_espessura_z_MX", "ELEC_gap_X_weighted",
    "GKA2_frac_ang_90", "GKA2_frac_ang_180",
]


def classificar_familia(col: str) -> str:
    if col.startswith(("GKA_", "GKA2_")):
        return "GKA (Geometria/Supertroca)"
    if col.startswith(("ELEC_", "OXI_")):
        return "Eletrônica / Oxidação"
    if any(k in col for k in ("Dipolo", "Quadrupolo", "Octopolo", "Razao_Quad", "Razao_Oct", "Densidade_Dip", "Densidade_Quad", "Densidade_Oct", "Anisotropia_Relativa")):
        return "Multipolos Elétricos"
    if col.startswith("MagpieData"):
        return "Composição (Magpie)"
    return "Estrutura / Rede / MAGMOM"


FAMILIA_COR = {
    "GKA (Geometria/Supertroca)": "#1b9e77",
    "Eletrônica / Oxidação": "#d95f02",
    "Multipolos Elétricos": "#7570b3",
    "Composição (Magpie)": "#e7298a",
    "Estrutura / Rede / MAGMOM": "#386cb0",
}


def main():
    t0 = time.time()
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

    df = pd.read_csv(DATA_PATH, sep=";")
    df["ID"] = df["ID"].astype(str)
    y = df["Target_GS"].values.astype(int)

    X_full = engenharia_features(df)
    drop_cols = {
        "ID", "Target_GS", "Target_GS_Original", "target", "GS",
        "Sistema", "Layer_Group", "convertido",
    }
    X_full = X_full.drop(columns=[c for c in X_full.columns if c in drop_cols], errors="ignore")
    X_full = X_full.select_dtypes(include=[np.number, bool]).astype(float)

    c_gka1 = [c for c in X_full.columns if c.startswith("GKA_")]
    c_v2 = [c for c in X_full.columns if c.startswith(("ELEC_", "OXI_", "GKA2_"))]
    c_orig = [c for c in X_full.columns if c not in c_gka1 and c not in c_v2]
    camp = [c for c in CAMPEAS if c in X_full.columns]

    feat_cols = c_orig + c_gka1 + camp
    X = X_full[feat_cols].copy()
    n_samples, n_feats = X.shape
    col2idx = {c: i for i, c in enumerate(feat_cols)}

    print(f"Dataset: {n_samples} materiais | Pool de features: {n_feats}")

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    oof_shap_sum = np.zeros((n_samples, n_feats), dtype=np.float64)
    abs_shap_fold_sum = np.zeros(n_feats, dtype=np.float64)
    freq_sel = np.zeros(n_feats, dtype=np.int32)

    P = dict(PARAMS_XGB)
    P["n_jobs"] = 4

    for fold_idx, (tr, va) in enumerate(rskf.split(X, y)):
        r, f = divmod(fold_idx, 5)
        seed = 42 + r * 10 + f
        top_cols = selecionar_top_k_fast(X.iloc[tr], y[tr], k=52, seed=seed)
        modelo = XGBClassifier(**{**P, "random_state": seed})
        modelo.fit(X.iloc[tr][top_cols], y[tr])

        contrib = modelo.get_booster().predict(xgb.DMatrix(X.iloc[va][top_cols]), pred_contribs=True)[:, :-1]
        for j, col in enumerate(top_cols):
            c_idx = col2idx[col]
            oof_shap_sum[va, c_idx] += contrib[:, j]
            abs_shap_fold_sum[c_idx] += np.abs(contrib[:, j]).mean()
            freq_sel[c_idx] += 1

        if (fold_idx + 1) % 10 == 0:
            print(f"  Concluídos {fold_idx + 1}/50 folds ({time.time() - t0:.1f}s)")

    oof_shap = oof_shap_sum / 10.0  # média das 10 repetições Out-of-Fold por amostra

    rows = []
    for j, col in enumerate(feat_cols):
        vals = X[col].values
        shaps = oof_shap[:, j]
        mean_abs = np.abs(shaps).mean()
        mask = ~np.isnan(vals)
        if mask.sum() > 10 and np.std(vals[mask]) > 1e-12 and np.std(shaps[mask]) > 1e-12:
            rho, _ = spearmanr(vals[mask], shaps[mask])
        else:
            rho = 0.0
        rows.append({
            "feature": col,
            "familia": classificar_familia(col),
            "freq_50_folds": int(freq_sel[j]),
            "mean_abs_shap_oof": float(mean_abs),
            "spearman_val_vs_shap": float(rho),
            "direcao_dominante": "Alto valor -> AFM (+)" if rho > 0.05 else ("Alto valor -> FM (-)" if rho < -0.05 else "Não-linear / Mista"),
        })

    res_df = pd.DataFrame(rows).sort_values("mean_abs_shap_oof", ascending=False).reset_index(drop=True)
    res_df["rank"] = np.arange(1, len(res_df) + 1)
    res_df.to_csv(OUT_CSV, sep=";", index=False)
    print(f"\nTabela SHAP salva em: {OUT_CSV}")

    print("\n=== TOP 25 FEATURES (OOF 50 FOLDS) ===")
    print(res_df.head(25)[["rank", "feature", "familia", "freq_50_folds", "mean_abs_shap_oof", "spearman_val_vs_shap", "direcao_dominante"]].to_string(index=False))

    print("\n=== TOP 5 MULTIPOLOS ELÉTRICOS ===")
    mult_df = res_df[res_df["familia"] == "Multipolos Elétricos"].head(5)
    print(mult_df[["rank", "feature", "freq_50_folds", "mean_abs_shap_oof", "spearman_val_vs_shap"]].to_string(index=False))

    # ------------------------------------------------------------------
    # FIGURA 1: Top-20 Importância por Família + Beeswarm OOF
    # ------------------------------------------------------------------
    top20 = res_df.head(20).iloc[::-1].reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 8.8), gridspec_kw={"width_ratios": [1.0, 1.25]}, sharey=True
    )
    fig.patch.set_facecolor("white")

    y_pos = np.arange(len(top20))
    colors_bar = [FAMILIA_COR[fam] for fam in top20["familia"]]
    ax1.barh(y_pos, top20["mean_abs_shap_oof"], color=colors_bar, alpha=0.9, edgecolor="black", linewidth=0.4)
    for i, row in top20.iterrows():
        ax1.text(
            row["mean_abs_shap_oof"] + 0.004, i,
            f"{row['mean_abs_shap_oof']:.3f} ({row['freq_50_folds']}/50)",
            va="center", fontsize=8.2, color="#222222",
        )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top20["feature"], fontsize=9.2, fontweight="medium")
    ax1.set_xlabel("Importância Média |SHAP| (log-odds, OOF 50 folds)", fontsize=10)
    ax1.set_title("(a) Ranking Global & Frequência nos 50 Folds", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlim(0, top20["mean_abs_shap_oof"].max() * 1.32)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    legend_handles = [Patch(facecolor=c, edgecolor="black", linewidth=0.4, label=k) for k, c in FAMILIA_COR.items()]
    ax1.legend(handles=legend_handles, loc="lower right", fontsize=8, frameon=True, framealpha=0.92)

    # Beeswarm manual (ordenado e sem sobreposição excessiva)
    rng = np.random.default_rng(42)
    cmap = plt.get_cmap("coolwarm")
    for i, row in top20.iterrows():
        col = row["feature"]
        j = col2idx[col]
        vals = X[col].values
        shaps = oof_shap[:, j]

        # Normalização robusta por percentis [2, 98] para cor
        v_valid = vals[~np.isnan(vals)]
        vmin, vmax = np.percentile(v_valid, [2, 98])
        if vmax <= vmin:
            v_norm = np.full_like(vals, 0.5)
        else:
            v_norm = np.clip((vals - vmin) / (vmax - vmin), 0.0, 1.0)
        v_norm = np.where(np.isnan(vals), 0.5, v_norm)

        # Subamostra leve se necessário, mas 2153 pontos com s=8 e alpha=0.55 fica ótimo
        jitter = rng.normal(0.0, 0.14, size=len(shaps))
        jitter = np.clip(jitter, -0.34, 0.34)
        ax2.scatter(shaps, i + jitter, c=v_norm, cmap=cmap, s=7, alpha=0.55, edgecolors="none", rasterized=True)

    ax2.axvline(0.0, color="#111111", linestyle="-", linewidth=1.0)
    ax2.set_xlabel("Impacto SHAP na predição  [ ← Favorece FM  |  Favorece AFM → ]", fontsize=10)
    ax2.set_title("(b) Direção Física (SHAP Beeswarm Out-of-Fold, n = 2.153)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax2, fraction=0.03, pad=0.02)
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["Baixo", "Médio", "Alto"])
    cbar.set_label("Valor da Feature", fontsize=9.5)

    fig.suptitle(
        "Interpretabilidade Física (SHAP OOF 50 folds) — Classificação FM vs. AFM em 2.153 Materiais 2D",
        fontsize=13, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig1_path = os.path.join(FIG_DIR, "fig1_shap_beeswarm_top20.png")
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)
    print(f"Figura 1 salva em: {fig1_path}")

    # ------------------------------------------------------------------
    # FIGURA 2: Curvas de Dependência Física (GKA + Eletrônica + Multipolo)
    # ------------------------------------------------------------------
    top_mult_feat = mult_df.iloc[0]["feature"] if len(mult_df) > 0 else "Octopolo_Mag"
    painel_feats = [
        ("GKA_d_MM_2nd_6A", "Distância 2º Vizinho M–M até 6,5 Å (Å)", "Troca Direta vs. Supertroca (2º vizinho)"),
        ("ExchPath_Angulo_Max", "Ângulo Máximo de Ponte M–X–M (°)", "Regra de Goodenough–Kanamori (90° FM vs. ~180° AFM)"),
        ("ELEC_Zval_por_atomo", "Elétrons de Valência por Átomo (Z_val / N)", "Caráter Itinerante/Metálico vs. Localizado"),
        ("OXI_spin_hund_ion_M", "Spin de Hund Estimado do Íon M (S_Hund)", "Magnitude do Momento Local / Estado de Oxidação"),
        ("GKA_delta_chi_MX", "Diferença de Eletronegatividade |χ_M − χ_X|", "Covalência da Ligação M–X (Troca via Ligante)"),
        (top_mult_feat, f"{top_mult_feat}", "Assinatura Multipolar Elétrica Local"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
    fig.patch.set_facecolor("white")

    for ax, (feat, xlabel, subtitle) in zip(axes.flat, painel_feats):
        if feat not in col2idx:
            ax.set_visible(False)
            continue
        j = col2idx[feat]
        x_val = X[feat].values
        s_val = oof_shap[:, j]
        mask = ~np.isnan(x_val)
        xv = x_val[mask]
        sv = s_val[mask]

        # Clip visual extremo para evitar 1 outlier esmagar o eixo X
        lo, hi = np.percentile(xv, [0.5, 99.5])
        in_range = (xv >= lo) & (xv <= hi)
        xv_p = xv[in_range]
        sv_p = sv[in_range]

        # Cor pelos rótulos reais (0=FM azul, 1=AFM vermelho)
        yv_p = y[mask][in_range]
        c_pts = np.where(yv_p == 1, "#d62728", "#1f77b4")
        ax.scatter(xv_p, sv_p, c=c_pts, s=10, alpha=0.38, edgecolors="none", rasterized=True)

        # Média móvel por bins (quantis) para evidenciar tendência física
        try:
            bins = np.unique(np.quantile(xv_p, np.linspace(0, 1, 15)))
            if len(bins) >= 4:
                bx, by = [], []
                for b0, b1 in zip(bins[:-1], bins[1:]):
                    m_b = (xv_p >= b0) & (xv_p <= b1)
                    if m_b.sum() >= 15:
                        bx.append(np.median(xv_p[m_b]))
                        by.append(np.mean(sv_p[m_b]))
                ax.plot(bx, by, color="#111111", linewidth=2.2, marker="o", markersize=4, label="Média SHAP")
        except Exception:
            pass

        if feat == "ExchPath_Angulo_Max":
            ax.axvline(90.0, color="#2ca02c", linestyle="--", linewidth=1.2, alpha=0.8)
            ax.axvline(180.0, color="#9467bd", linestyle="--", linewidth=1.2, alpha=0.8)
            ax.text(91.5, ax.get_ylim()[1] * 0.85 if ax.get_ylim()[1] > 0 else 0.4, "90°", color="#2ca02c", fontsize=8.5, fontweight="bold")
            ax.text(171.0, ax.get_ylim()[1] * 0.85 if ax.get_ylim()[1] > 0 else 0.4, "180°", color="#9467bd", fontsize=8.5, fontweight="bold")

        ax.axhline(0.0, color="#444444", linestyle=":", linewidth=1.0)
        ax.set_xlabel(xlabel, fontsize=9.2)
        ax.set_ylabel("SHAP (→ AFM > 0 | FM < 0)", fontsize=9)
        ax.set_title(subtitle, fontsize=10.2, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    leg_pts = [
        Patch(facecolor="#1f77b4", alpha=0.7, label="FM (DFT = 0)"),
        Patch(facecolor="#d62728", alpha=0.7, label="AFM (DFT = 1)"),
    ]
    fig.legend(handles=leg_pts, loc="upper center", ncol=2, fontsize=9.5, frameon=True, bbox_to_anchor=(0.5, 0.948))
    fig.suptitle(
        "Mecanismos Físicos Aprendidos: Regras de Goodenough–Kanamori–Anderson, Eletrônica e Multipolos",
        fontsize=13, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig2_path = os.path.join(FIG_DIR, "fig2_fisica_gka_dependencia.png")
    fig.savefig(fig2_path, dpi=300)
    plt.close(fig)
    print(f"Figura 2 salva em: {fig2_path}")
    print(f"Tempo total: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
