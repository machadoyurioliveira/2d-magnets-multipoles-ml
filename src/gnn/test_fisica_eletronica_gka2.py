"""
test_fisica_eletronica_gka2.py

Adiciona ao dataset GKA (dataset_ml_multipolos_estrut_comp_gka.csv):
  1. Estimativa de Metalicidade, Paridade de Valência e Estado de Oxidação Efetivo do Íon Magnético (d^n_eff):
     - Transferência formal de carga Metal -> Ligante (calcula quantos elétrons d SOBRAM no íon magnético!)
     - Paridade de elétrons de valência (sum(Z_val) mod 2 -> indicador de banda semi-preenchida / metal)
     - Desbalanço estequiométrico de octeto (distingue isolantes de valência fechada vs. metais de valência mista)
     - Caráter isolante/metálico da sub-rede de ligantes (fração de halogênios/calcogênios isolantes vs. pnictogênios/semimetais)
  2. Decomposição Angular GKA de 3 Corpos (Janelas 90° FM vs. 180° AFM e Geometria Out-of-Plane z):
     - Desvio mínimo para 90° (min |theta - 90°|) e para 180° (min |180° - theta|)
     - Fração de pontes M-X-M na janela FM [80°, 105°] vs. janela AFM [125°, 180°]
     - Poliedro de coordenação efetivo (CN_M médio/min/max até 3.0 Å) e espessura da camada M-X em z.
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score, matthews_corrcoef
from pymatgen.core import Composition, Element, Structure

import xgboost as xgb
from xgboost import XGBClassifier

from fusao_xgboost_cgcnn import PARAMS_XGB, engenharia_features

DATASET_GKA_CSV = "/home/m.yuri/dados/dataset_ml_multipolos_estrut_comp_gka.csv"
DATA_ORIG_CSV = "/home/m.yuri/dados/dataset_ml_multipolos_com_estrutura_e_composicao.csv"
CGCNN_ROOT = "/home/m.yuri/cgcnn_root"

# Usa 8 threads em C++ para rodar 6x mais rápido (resultado matematicamente idêntico!)
PARAMS_FAST = dict(PARAMS_XGB)
PARAMS_FAST["n_jobs"] = 8

ELEMENTOS_MAGNETICOS = {
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd",
}

# Carga formal aniônica padrão dos ligantes mais comuns em materiais 2D (haletos, calcogenetos, nitretos/fosfetos, etc.)
CARGA_ANION_PADRAO = {
    "F": -1.0, "Cl": -1.0, "Br": -1.0, "I": -1.0, "H": -1.0,
    "O": -2.0, "S": -2.0, "Se": -2.0, "Te": -2.0,
    "N": -3.0, "P": -3.0, "As": -3.0, "Sb": -3.0, "Bi": -3.0,
    "C": -4.0, "Si": -4.0, "Ge": -4.0, "Sn": -4.0,
    "B": -3.0,
}

# Gap aproximado (eV) do elemento puro no estado fundamental (tabela Magpie GSbandgap) para separar ligantes isolantes de semimetais
GS_BANDGAP_EL = {
    "F": 4.2, "Cl": 2.5, "Br": 1.3, "I": 1.2,
    "O": 5.5, "S": 2.6, "Se": 1.8, "Te": 0.33,
    "N": 6.8, "P": 1.5, "As": 0.0, "Sb": 0.0, "Bi": 0.0,
    "B": 1.5, "C": 5.4, "Si": 1.1, "Ge": 0.67, "H": 10.0,
}


def total_valencia_atomo(el: Element) -> int:
    ec = el.full_electronic_structure
    max_n = max(n for n, _, _ in ec)
    val = 0
    for n, orb, occ in ec:
        if n == max_n or (orb == "d" and n == max_n - 1 and occ < 10):
            val += occ
    return val


def extrair_fisica_eletronica_e_angulos_gka(df_tab: pd.DataFrame, cgcnn_root: str) -> pd.DataFrame:
    registros = []
    for _, row in df_tab.iterrows():
        _id = str(row["ID"])
        comp = Composition(str(row["Sistema"]))
        el_amt = comp.get_el_amt_dict()
        n_total = sum(el_amt.values())

        mag_els = {Element(s): a for s, a in el_amt.items() if s in ELEMENTOS_MAGNETICOS}
        lig_els = {Element(s): a for s, a in el_amt.items() if s not in ELEMENTOS_MAGNETICOS}

        n_mag = sum(mag_els.values())
        n_lig = sum(lig_els.values())

        # 1. Contagem de Elétrons de Valência e Paridade (Critério de Luttinger/Bloch para Metalicidade)
        z_val_total = 0.0
        z_val_mag_total = 0.0
        for sym, amt in el_amt.items():
            zv = total_valencia_atomo(Element(sym))
            z_val_total += zv * amt
            if sym in ELEMENTOS_MAGNETICOS:
                z_val_mag_total += zv * amt

        z_val_por_atomo = z_val_total / max(n_total, 1.0)
        z_val_mag_medio = z_val_mag_total / max(n_mag, 1.0)
        # Paridade do número de elétrons na fórmula unitária e na fórmula reduzida
        _, fator_red = comp.get_reduced_composition_and_factor()
        z_val_reduzido = z_val_total / max(fator_red, 1.0)
        paridade_impar_cell = float(int(round(z_val_total)) % 2)
        paridade_impar_red = float(int(round(z_val_reduzido)) % 2)

        # 2. Balanço Formal de Carga de Oxidação e Contagem d^n Efetiva do Íon Magnético!
        # Quanto de carga negativa os ânions exigem para fechar o octeto?
        carga_anions = 0.0
        carga_cations_nao_mag = 0.0
        gap_lig_weighted = 0.0
        w_lig_total = 0.0
        frac_halogenio = 0.0
        frac_calcogenio = 0.0

        for el, amt in lig_els.items():
            sym = el.symbol
            if sym in CARGA_ANION_PADRAO and el.X >= 1.9:
                carga_anions += CARGA_ANION_PADRAO[sym] * amt
            else:
                # Cátion espectador não-magnético (ex: Li+, Na+, Mg2+, Al3+, Ga3+, In3+, Ge4+, Sn4+, Bi3+, Zr4+)
                if el.group == 1:
                    carga_cations_nao_mag += 1.0 * amt
                elif el.group == 2:
                    carga_cations_nao_mag += 2.0 * amt
                elif el.group in (3, 13):
                    carga_cations_nao_mag += 3.0 * amt
                elif el.group == 14:
                    carga_cations_nao_mag += 4.0 * amt
                elif el.group == 15:
                    carga_cations_nao_mag += 3.0 * amt
            bg = GS_BANDGAP_EL.get(sym, 0.0)
            gap_lig_weighted += bg * amt
            w_lig_total += amt
            if el.group == 17:
                frac_halogenio += amt / max(n_lig, 1.0)
            elif el.group == 16:
                frac_calcogenio += amt / max(n_lig, 1.0)

        gap_lig_mean = gap_lig_weighted / max(w_lig_total, 1.0)

        # Estado de oxidação formal médio exigido de cada centro magnético M para neutralidade:
        # q_M * n_mag + carga_cations_nao_mag + carga_anions = 0  =>  q_M = -(carga_anions + carga_cations_nao_mag) / n_mag
        oxi_m_formal = -(carga_anions + carga_cations_nao_mag) / max(n_mag, 1.0)
        oxi_m_clamped = float(np.clip(oxi_m_formal, 0.0, 7.0))

        # Se oxi_m_formal é fracionário (ex: +2.5) ou < 1.0 ou > z_val_mag_medio, indica valência mista / caráter metálico!
        desvio_inteiro_oxi = float(np.abs(oxi_m_formal - np.round(oxi_m_formal)))
        excesso_el_metalico = float(max(0.0, z_val_mag_medio - oxi_m_formal))

        # Número EFETIVO de elétrons d que sobram no ÍON magnético (ex: Cr0 tem Z_val=6; em CrI3, oxi=+3 -> d_eff = 6 - 3 = 3 -> d^3!)
        d_eff_ion = float(np.clip(z_val_mag_medio - oxi_m_clamped, 0.0, 10.0))
        # Spin desemparelhado de Hund do ÍON (0..5) vs átomo neutro:
        spin_hund_ion = float(5.0 - np.abs(5.0 - d_eff_ion)) if 0.0 < d_eff_ion < 10.0 else 0.0
        # Preenchimento semi-cheio (d^5 como Mn2+/Fe3+ favorece forte superexchange AFM; d^3 como Cr3+/V2+ ou d^8 favorece FM 90°!)
        dist_meia_camada_d5 = float(np.abs(d_eff_ion - 5.0))
        dist_camada_t2g3 = float(np.abs(d_eff_ion - 3.0))

        # Razão entre o MAGMOM inicial do VASP e o spin iônico estimado (detecta estados low-spin vs high-spin!)
        magmom_ini = float(row.get("MAGMOM_Inicial_Media_Abs", 0.0))
        razao_magmom_hund_ion = magmom_ini / (spin_hund_ion + 0.5)

        # 3. Janelas Angulares de Goodenough-Kanamori-Anderson (90° FM vs 180° AFM) e Geometria 3D nos CIFs
        cif_path = os.path.join(cgcnn_root, f"{_id}.cif")
        desvio_90_min, desvio_90_mean = np.nan, np.nan
        desvio_180_min = np.nan
        frac_fm_80_105, frac_afm_125_180 = np.nan, np.nan
        cn_mag_mean, cn_mag_std = np.nan, np.nan
        espessura_z_mx = np.nan
        d_mm_3rd_6A, ratio_d2_d1_mm = np.nan, np.nan

        if os.path.exists(cif_path):
            try:
                st = Structure.from_file(cif_path)
                idx_m = [i for i, s in enumerate(st) if s.specie.symbol in ELEMENTOS_MAGNETICOS]
                if idx_m:
                    angs_all = []
                    cns_m = []
                    dz_list = []
                    dists_mm = []

                    for i in idx_m:
                        pos_m1 = st[i].coords
                        nbrs = st.get_neighbors(st[i], r=6.5)
                        ligs = [nb for nb in nbrs if nb.specie.symbol not in ELEMENTOS_MAGNETICOS and nb.nn_distance <= 3.1]
                        mets = [nb for nb in nbrs if nb.specie.symbol in ELEMENTOS_MAGNETICOS and 0.5 < nb.nn_distance <= 5.8]

                        cns_m.append(len([nb for nb in ligs if nb.nn_distance <= 2.85]))
                        for nb in ligs:
                            dz_list.append(abs(float(nb.coords[2] - pos_m1[2])))
                        for nb in mets:
                            dists_mm.append(float(nb.nn_distance))

                        for x_nb in ligs:
                            pos_x = x_nb.coords
                            v1 = pos_m1 - pos_x
                            n1 = np.linalg.norm(v1)
                            if n1 < 0.5:
                                continue
                            for m2_nb in mets:
                                pos_m2 = m2_nb.coords
                                v2 = pos_m2 - pos_x
                                n2 = np.linalg.norm(v2)
                                if 0.5 < n2 <= 3.1:
                                    cos_th = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
                                    angs_all.append(float(np.degrees(np.arccos(cos_th))))

                    if cns_m:
                        cn_mag_mean = float(np.mean(cns_m))
                        cn_mag_std = float(np.std(cns_m))
                    if dz_list:
                        espessura_z_mx = float(np.mean(dz_list))
                    if len(dists_mm) >= 2:
                        dists_mm = sorted(dists_mm)
                        d1 = dists_mm[0]
                        d2 = dists_mm[min(2, len(dists_mm) - 1)]
                        d3 = dists_mm[min(5, len(dists_mm) - 1)]
                        d_mm_3rd_6A = float(d3)
                        ratio_d2_d1_mm = float(d2 / (d1 + 1e-6))
                    if angs_all:
                        angs_arr = np.array(angs_all)
                        desv90 = np.abs(angs_arr - 90.0)
                        desv180 = np.abs(180.0 - angs_arr)
                        desvio_90_min = float(np.min(desv90))
                        desvio_90_mean = float(np.mean(desv90))
                        desvio_180_min = float(np.min(desv180))
                        frac_fm_80_105 = float(np.mean((angs_arr >= 80.0) & (angs_arr <= 105.0)))
                        frac_afm_125_180 = float(np.mean(angs_arr >= 125.0))
            except Exception:
                pass

        registros.append({
            "ELEC_Zval_por_atomo": z_val_por_atomo,
            "ELEC_Zval_mag_medio": z_val_mag_medio,
            "ELEC_paridade_impar_cell": paridade_impar_cell,
            "ELEC_paridade_impar_red": paridade_impar_red,
            "ELEC_gap_lig_mean": gap_lig_mean,
            "ELEC_frac_halogenio": frac_halogenio,
            "ELEC_frac_calcogenio": frac_calcogenio,
            "OXI_valencia_formal_M": oxi_m_formal,
            "OXI_desvio_fracionario_metal": desvio_inteiro_oxi,
            "OXI_d_eff_ion_M": d_eff_ion,
            "OXI_spin_hund_ion_M": spin_hund_ion,
            "OXI_dist_d5_meia_camada": dist_meia_camada_d5,
            "OXI_dist_d3_t2g": dist_camada_t2g3,
            "OXI_razao_magmom_hund_ion": razao_magmom_hund_ion,
            "GKA2_desvio_90_min": desvio_90_min,
            "GKA2_desvio_90_mean": desvio_90_mean,
            "GKA2_desvio_180_min": desvio_180_min,
            "GKA2_frac_FM_80_105": frac_fm_80_105,
            "GKA2_frac_AFM_125_180": frac_afm_125_180,
            "GKA2_CN_mag_mean": cn_mag_mean,
            "GKA2_espessura_z_MX": espessura_z_mx,
            "GKA2_d_MM_3rd_6A": d_mm_3rd_6A,
            "GKA2_ratio_d2_d1_MM": ratio_d2_d1_mm,
        })
    return pd.DataFrame(registros)


def selecionar_top_k_fast(X_tr: pd.DataFrame, y_tr: np.ndarray, k: int) -> list:
    if X_tr.shape[1] <= k:
        return list(X_tr.columns)
    m = XGBClassifier(**PARAMS_FAST)
    m.fit(X_tr, y_tr)
    shap_vals = m.get_booster().predict(xgb.DMatrix(X_tr), pred_contribs=True)[:, :-1]
    imp = pd.Series(np.abs(shap_vals).mean(axis=0), index=X_tr.columns)
    return imp.sort_values(ascending=False).head(k).index.tolist()


def main():
    t0 = time.time()
    print("1. Carregando dataset com GKA 1 (/home/m.yuri/dados/dataset_ml_multipolos_estrut_comp_gka.csv)...")
    df_gka1 = pd.read_csv(DATASET_GKA_CSV, sep=";")
    df_gka1["ID"] = df_gka1["ID"].astype(str)

    print("2. Extraindo 23 novos descritores de Física Eletrônica, Oxidação d^n_eff e Janelas Angulares GKA (90° vs 180°)...")
    X_elec_gka2 = extrair_fisica_eletronica_e_angulos_gka(df_gka1, CGCNN_ROOT)
    print(f"   Extração concluída em {time.time()-t0:.1f}s!")

    df_orig = pd.read_csv(DATA_ORIG_CSV, sep=";")
    df_orig["ID"] = df_orig["ID"].astype(str)
    df_orig_w = engenharia_features(df_orig)
    df_gka1_w = engenharia_features(df_gka1)

    cols_ign = [c for c in ["ID", "ID_x", "ID_y", "Sistema", "GS", "Target_GS"] if c in df_orig_w.columns]
    X_orig = pd.get_dummies(df_orig_w[[c for c in df_orig_w.columns if c not in cols_ign]], drop_first=True).reset_index(drop=True)
    X_gka1 = pd.get_dummies(df_gka1_w[[c for c in df_gka1_w.columns if c not in cols_ign]], drop_first=True).reset_index(drop=True)
    X_gka2 = pd.concat([X_gka1, X_elec_gka2.reset_index(drop=True)], axis=1)
    y = df_orig_w["Target_GS"].values

    # Salva o dataset completo v2
    out_v2 = "/home/m.yuri/dados/dataset_ml_multipolos_estrut_comp_gka_v2.csv"
    pd.concat([df_gka1.reset_index(drop=True), X_elec_gka2.reset_index(drop=True)], axis=1).to_csv(out_v2, sep=";", index=False)
    print(f"   Dataset v2 salvo em: {out_v2}")

    df_folds = pd.read_csv(os.path.join(CGCNN_ROOT, "cv_folds.csv"))
    df_folds["ID"] = df_folds["ID"].astype(str)
    df_folds = df_orig[["ID"]].merge(df_folds, on="ID", how="inner")

    contagem_novas = pd.Series(0, index=X_elec_gka2.columns)
    registros = []

    # Roda nos 50 folds completos com n_jobs=8 (~3 minutos para todos os 50 folds!)
    print("\n3. Rodando CV Aninhada Oficial nos 50 folds (5x10) com n_jobs=8...")
    for rep in range(10):
        t_r = time.time()
        folds_arr = df_folds[f"r{rep}"].values
        for fold in range(5):
            te = (folds_arr == fold)
            tr = ~te
            y_tr, y_te = y[tr], y[te]

            # 1. Baseline Original (Top-50)
            t50_o = selecionar_top_k_fast(X_orig.loc[tr], y_tr, k=50)
            po = XGBClassifier(**PARAMS_FAST).fit(X_orig.loc[tr, t50_o], y_tr).predict_proba(X_orig.loc[te, t50_o])[:, 1]

            # 2. GKA v1 (Top-50)
            t50_g1 = selecionar_top_k_fast(X_gka1.loc[tr], y_tr, k=50)
            pg1 = XGBClassifier(**PARAMS_FAST).fit(X_gka1.loc[tr, t50_g1], y_tr).predict_proba(X_gka1.loc[te, t50_g1])[:, 1]

            # 3. GKA v2: +Oxidação d^n_eff + Metalicidade + Janelas Angulares 90/180 (Top-50 e Top-60)
            t60_g2 = selecionar_top_k_fast(X_gka2.loc[tr], y_tr, k=60)
            t50_g2 = t60_g2[:50]
            for c in t50_g2:
                if c in contagem_novas.index:
                    contagem_novas[c] += 1

            pg2_50 = XGBClassifier(**PARAMS_FAST).fit(X_gka2.loc[tr, t50_g2], y_tr).predict_proba(X_gka2.loc[te, t50_g2])[:, 1]
            pg2_60 = XGBClassifier(**PARAMS_FAST).fit(X_gka2.loc[tr, t60_g2], y_tr).predict_proba(X_gka2.loc[te, t60_g2])[:, 1]

            # 4. Ensemble Multi-Escala Física (Orig + GKA_v1 + GKA_v2_50 + GKA_v2_60)
            p_ens = 0.20 * po + 0.30 * pg1 + 0.30 * pg2_50 + 0.20 * pg2_60

            registros.append({
                "rep": rep, "fold": fold,
                "f1_orig": f1_score(y_te, (po >= 0.5).astype(int), average="weighted"),
                "f1_gka1": f1_score(y_te, (pg1 >= 0.5).astype(int), average="weighted"),
                "f1_gka2_50": f1_score(y_te, (pg2_50 >= 0.5).astype(int), average="weighted"),
                "f1_gka2_60": f1_score(y_te, (pg2_60 >= 0.5).astype(int), average="weighted"),
                "f1_ens": f1_score(y_te, (p_ens >= 0.5).astype(int), average="weighted"),
                "auc_orig": roc_auc_score(y_te, po),
                "auc_gka2": roc_auc_score(y_te, pg2_50),
                "auc_ens": roc_auc_score(y_te, p_ens),
                "mcc_orig": matthews_corrcoef(y_te, (po >= 0.5).astype(int)),
                "mcc_ens": matthews_corrcoef(y_te, (p_ens >= 0.5).astype(int)),
            })
        df_p = pd.DataFrame(registros)
        df_pr = df_p[df_p["rep"] == rep]
        print(f"  [Rep r{rep} em {time.time()-t_r:.1f}s] Orig={df_pr['f1_orig'].mean():.4f} | GKA1={df_pr['f1_gka1'].mean():.4f} | "
              f"GKA2(50)={df_pr['f1_gka2_50'].mean():.4f} | Ens={df_pr['f1_ens'].mean():.4f} (AUC={df_pr['auc_ens'].mean():.4f})")

    df_res = pd.DataFrame(registros)
    df_res.to_csv("/home/m.yuri/cgcnn_results/cv50_gka_v2_eletronica.csv", sep=";", index=False)

    print("\n" + "=" * 100)
    print("RESULTADO OFICIAL 50 FOLDS (CV ANINHADA 5x10) — OXIDAÇÃO d^n_eff + METALICIDADE + JANELAS GKA")
    print("=" * 100)
    b_f1, b_auc = df_res["f1_orig"].values, df_res["auc_orig"].values
    print(f"{'1. Baseline XGBoost Original (Top-50 SHAP)':<50} | F1 = {b_f1.mean()*100:.2f}% +/- {b_f1.std()*100:.2f}% | AUC = {b_auc.mean():.4f}")

    for nome, cf, ca in [
        ("2. XGBoost + GKA v1 (Desacoplamento M-X)", "f1_gka1", "auc_gka2"),
        ("3. XGBoost + GKA v2 (+Oxidação d^n + Janelas 90°)", "f1_gka2_50", "auc_gka2"),
        ("4. XGBoost + GKA v2 (Top-60 SHAP)", "f1_gka2_60", "auc_gka2"),
        ("5. Ensemble Físico Multi-Escala (Orig+GKA1+GKA2)", "f1_ens", "auc_ens"),
    ]:
        f1s = df_res[cf].values
        aucs = df_res[ca].values
        df1 = (f1s.mean() - b_f1.mean()) * 100
        dauc = aucs.mean() - b_auc.mean()
        tf, pf = stats.ttest_rel(f1s, b_f1)
        ta, pa = stats.ttest_rel(aucs, b_auc)
        vit = int((f1s > b_f1).sum())
        emp = int((f1s == b_f1).sum())
        print(f"{nome:<50} | F1 = {f1s.mean()*100:.2f}% +/- {f1s.std()*100:.2f}% "
              f"({df1:+.2f} pp, t={tf:+.3f}, p={pf:.5f}, vit={vit}/50, emp={emp}) | AUC = {aucs.mean():.4f} ({dauc:+.4f})")

    print("\nNovas Features (ELEC_*, OXI_*, GKA2_*) mais selecionadas pelo SHAP nos 50 folds:")
    print(contagem_novas[contagem_novas > 0].sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
