#!/usr/bin/env python3
"""
generate_summary_table.py
Rodar de dentro de: /home/<user>/batches_dft

Gera tabelas resumo com:
- ID, Fórmula, GS (menor Ef), Ef_GS, Estado convergido (OUTCAR), Alerta
- Tabela geral
- Tabela separada por GS final (FM, AFM)
- Tabela de problemas (colapso, inverteu, mixed)
- Pasta tabelas/ com 3 tabelas baseadas em convergência:
    nao_trocaram.txt        -> FM->FM e AFM->AFM, com GS + Ef
    trocaram.txt             -> pelo menos um não convergiu como esperado
    delta_ef_nao_trocaram.txt -> só os que não trocaram, com ΔEf + GS
"""

import os
from pathlib import Path

# ================================================================
# CONFIG
# ================================================================
BATCHES_ROOT    = os.environ.get("BATCHES_ROOT", os.getcwd())
RELATORIOS_DIR  = os.path.join(BATCHES_ROOT, "batches_relatorios")
TABELAS_DIR     = os.path.join(RELATORIOS_DIR, "tabelas")
REFERENCES_ROOT = os.path.join(BATCHES_ROOT, "unique_atoms_dft")

MAGNETIC_ELEMENTS = {
    "Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu",
    "Y","Zr","Nb","Mo","Tc","Ru","Rh",
    "Hf","Ta","W","Re","Os","Ir",
    "Ce","Pr","Nd","Sm","Gd"
}

M_THRESHOLD = 0.20  # μB

# ================================================================
# HELPERS
# ================================================================
def get_formula(material_path):
    for gs in ["FM", "AFM"]:
        poscar = os.path.join(material_path, f"SCF_{gs}_v2", "POSCAR")
        if os.path.exists(poscar):
            with open(poscar) as f:
                lines = f.readlines()
            elems  = lines[5].split()
            counts = list(map(int, lines[6].split()))
            return "".join(el if n == 1 else f"{el}{n}" for el, n in zip(elems, counts))
    return "N/A"


def read_toten(outcar_path):
    toten = None
    with open(outcar_path, errors="ignore") as f:
        for line in f:
            if "free  energy   TOTEN" in line:
                try:
                    toten = float(line.split("=")[1].split()[0])
                except:
                    pass
    return toten


def parse_poscar_magnetic_indices(poscar):
    with open(poscar) as f:
        lines = f.readlines()
    elems  = lines[5].split()
    counts = list(map(int, lines[6].split()))
    indices, idx = [], 0
    for el, n in zip(elems, counts):
        for _ in range(n):
            if el in MAGNETIC_ELEMENTS:
                indices.append(idx)
            idx += 1
    return indices


def read_last_magnetization(outcar):
    with open(outcar, errors="ignore") as f:
        lines = f.readlines()
    starts = [i for i, l in enumerate(lines) if "magnetization (x)" in l]
    if not starts:
        return None
    moments = []
    for line in lines[starts[-1]:]:
        parts = line.split()
        if len(parts) >= 5 and parts[0].isdigit():
            try:
                moments.append(float(parts[-1]))
            except:
                pass
        elif line.strip().startswith("tot") and moments:
            break
    return moments


def classify_state(moments):
    mags = [m for m in moments if abs(m) > M_THRESHOLD]
    if not mags:
        return "NM"
    pos = sum(m >  M_THRESHOLD for m in mags)
    neg = sum(m < -M_THRESHOLD for m in mags)
    if pos > 0 and neg == 0:
        return "FM"
    if neg > 0 and pos == 0:
        return "FM"
    if pos > 0 and neg > 0:
        return "AFM" if abs(pos - neg) <= 1 else "MIXED"
    return "NM"


def get_converged_state(scf_dir):
    poscar = os.path.join(scf_dir, "POSCAR")
    outcar = os.path.join(scf_dir, "OUTCAR")
    if not os.path.exists(outcar) or not os.path.exists(poscar):
        return "MISSING"
    mag_idx = parse_poscar_magnetic_indices(poscar)
    moments = read_last_magnetization(outcar)
    if moments is None:
        return "FAILED"
    mag_moments = [moments[i] for i in mag_idx if i < len(moments)]
    return classify_state(mag_moments)


def load_refs():
    refs = {}
    if not os.path.isdir(REFERENCES_ROOT):
        return refs
    for el in os.listdir(REFERENCES_ROOT):
        outcar = os.path.join(REFERENCES_ROOT, el, "OUTCAR")
        if os.path.exists(outcar):
            t = read_toten(outcar)
            if t is not None:
                refs[el] = t
    return refs


def calc_ef(toten, poscar_path, refs):
    with open(poscar_path) as f:
        lines = f.readlines()
    elems  = lines[5].split()
    counts = list(map(int, lines[6].split()))
    natoms = sum(counts)
    soma = 0.0
    for el, n in zip(elems, counts):
        if el not in refs:
            return None
        soma += n * refs[el]
    return (toten - soma) / natoms


# ================================================================
# ESCRITA DE TABELA (formato antigo)
# ================================================================
HEADER = f"{'ID':<35} {'Fórmula':<18} {'GS':<6} {'Ef_GS (eV/at)':<16} {'Convergido':<12} {'Alerta'}\n"
SEP    = "-" * 100 + "\n"


def write_table(f, rows, title):
    f.write("=" * 100 + "\n")
    f.write(f"{title}\n")
    f.write("=" * 100 + "\n\n")
    f.write(HEADER)
    f.write(SEP)
    for r in rows:
        f.write(
            f"{r['id']:<35} {r['formula']:<18} {r['gs']:<6} "
            f"{r['ef_gs']:<16} {r['converged']:<12} {r['alert']}\n"
        )
    n_ok       = sum(1 for r in rows if r["alert"] == "OK")
    n_colapso  = sum(1 for r in rows if "COLAPSO" in r["alert"])
    n_inverteu = sum(1 for r in rows if "INVERTEU" in r["alert"])
    n_mixed    = sum(1 for r in rows if "MIXED" in r["alert"])
    f.write(f"\nTotal: {len(rows)} | OK: {n_ok} | Colapso NM: {n_colapso} | Inverteu: {n_inverteu} | Mixed: {n_mixed}\n\n")


# ================================================================
# MAIN
# ================================================================
def main():
    os.makedirs(RELATORIOS_DIR, exist_ok=True)
    os.makedirs(TABELAS_DIR, exist_ok=True)
    refs = load_refs()
    rows = []

    batch_dirs = sorted([
        d for d in os.listdir(BATCHES_ROOT)
        if d.startswith("batch_") and os.path.isdir(os.path.join(BATCHES_ROOT, d))
    ])

    for batch_name in batch_dirs:
        batch_path = os.path.join(BATCHES_ROOT, batch_name)

        for folder in sorted(os.listdir(batch_path)):
            if not folder.startswith("ID_"):
                continue
            material_path = os.path.join(batch_path, folder)
            if not os.path.isdir(material_path):
                continue

            formula = get_formula(material_path)

            ef_fm = ef_afm = None
            state_fm = state_afm = "MISSING"

            for gs in ["FM", "AFM"]:
                scf_dir = os.path.join(material_path, f"SCF_{gs}_v2")
                outcar  = os.path.join(scf_dir, "OUTCAR")
                poscar  = os.path.join(scf_dir, "POSCAR")
                state   = get_converged_state(scf_dir)
                if gs == "FM":
                    state_fm = state
                else:
                    state_afm = state
                if os.path.exists(outcar) and os.path.exists(poscar):
                    t = read_toten(outcar)
                    if t is not None:
                        ef = calc_ef(t, poscar, refs)
                        if gs == "FM":
                            ef_fm = ef
                        else:
                            ef_afm = ef

            # GS pelo menor Ef (critério antigo, mantido para compatibilidade)
            if ef_fm is not None and ef_afm is not None:
                gs_label = "FM" if ef_fm < ef_afm else "AFM"
            elif ef_fm is not None:
                gs_label = "FM"
            elif ef_afm is not None:
                gs_label = "AFM"
            else:
                gs_label = "N/A"

            if gs_label in ("FM", "AFM"):
                scf_gs    = os.path.join(material_path, f"SCF_{gs_label}_v2")
                converged = get_converged_state(scf_gs)
            else:
                converged = "N/A"

            if gs_label == "N/A" or converged in ("N/A", "MISSING", "FAILED"):
                alert = "SEM_DADOS"
            elif gs_label == converged:
                alert = "OK"
            elif converged == "NM":
                alert = "⚠ COLAPSO_NM"
            elif converged == "MIXED":
                alert = "⚠ MIXED"
            else:
                alert = f"⚠ INVERTEU ({gs_label}->{converged})"

            ef_gs = ef_fm if gs_label == "FM" else ef_afm

            rows.append({
                "batch":     batch_name,
                "id":        folder,
                "formula":   formula,
                "gs":        gs_label,
                "ef_gs":     f"{ef_gs:.4f}" if ef_gs is not None else "N/A",
                "ef_fm":     ef_fm,
                "ef_afm":    ef_afm,
                "converged": converged,
                "alert":     alert,
                "state_fm":  state_fm,
                "state_afm": state_afm,
            })

    # ---- TABELAS FORMATO ANTIGO ----
    rows_fm   = [r for r in rows if r["gs"] == "FM"]
    rows_afm  = [r for r in rows if r["gs"] == "AFM"]
    rows_prob = [r for r in rows if r["alert"] != "OK" and r["alert"] != "SEM_DADOS"]

    with open(os.path.join(RELATORIOS_DIR, "tabela_resumo.txt"), "w") as f:
        write_table(f, rows, "TABELA GERAL — TODOS OS MATERIAIS")
    with open(os.path.join(RELATORIOS_DIR, "tabela_FM.txt"), "w") as f:
        write_table(f, rows_fm, "TABELA — MATERIAIS COM GS = FM")
    with open(os.path.join(RELATORIOS_DIR, "tabela_AFM.txt"), "w") as f:
        write_table(f, rows_afm, "TABELA — MATERIAIS COM GS = AFM")
    with open(os.path.join(RELATORIOS_DIR, "tabela_problemas.txt"), "w") as f:
        write_table(f, rows_prob, "TABELA — MATERIAIS COM ALERTA (COLAPSO / INVERTEU / MIXED)")

    # ================================================================
    # NOVAS 3 TABELAS — baseadas em convergência FM->FM / AFM->AFM
    # ================================================================
    nao_trocaram = []  # FM->FM e AFM->AFM (ambos convergiram corretamente)
    trocaram     = []  # pelo menos um não convergiu como esperado

    for r in rows:
        fm_ok  = (r["state_fm"]  == "FM")
        afm_ok = (r["state_afm"] == "AFM")

        if fm_ok or afm_ok:
            nao_trocaram.append(r)
        else:
            trocaram.append(r)

    # ---- Tabela 1: nao_trocaram.txt (GS + Ef) ----
    with open(os.path.join(TABELAS_DIR, "nao_trocaram.txt"), "w") as f:
        f.write("=" * 100 + "\n")
        f.write("MATERIAIS QUE NÃO TROCARAM (FM->FM e AFM->AFM) — GS + Ef\n")
        f.write("=" * 100 + "\n\n")
        f.write(f"{'ID':<35} {'Fórmula':<18} {'GS':<6} {'Ef_GS (eV/at)'}\n")
        f.write("-" * 90 + "\n")
        for r in nao_trocaram:
            gs_real = "FM" if (r["ef_fm"] is not None and r["ef_afm"] is not None and r["ef_fm"] < r["ef_afm"]) else "AFM"
            ef_real = r["ef_fm"] if gs_real == "FM" else r["ef_afm"]
            ef_str  = f"{ef_real:.4f}" if ef_real is not None else "N/A"
            f.write(f"{r['id']:<35} {r['formula']:<18} {gs_real:<6} {ef_str}\n")
        f.write(f"\nTotal: {len(nao_trocaram)}\n")

    # ---- Tabela 2: trocaram.txt (GS usado + estados convergidos) ----
    with open(os.path.join(TABELAS_DIR, "trocaram.txt"), "w") as f:
        f.write("=" * 100 + "\n")
        f.write("MATERIAIS QUE TROCARAM (pelo menos um não convergiu como esperado)\n")
        f.write("=" * 100 + "\n\n")
        f.write(f"{'ID':<35} {'Fórmula':<18} {'FM->':<8} {'AFM->':<8} {'GS usado'}\n")
        f.write("-" * 90 + "\n")
        for r in trocaram:
            fm_ok  = (r["state_fm"]  == "FM")
            afm_ok = (r["state_afm"] == "AFM")
            if fm_ok and not afm_ok:
                gs_usado = "FM"
            elif afm_ok and not fm_ok:
                gs_usado = "AFM"
            else:
                gs_usado = "INDETERMINADO"
            f.write(f"{r['id']:<35} {r['formula']:<18} {r['state_fm']:<8} {r['state_afm']:<8} {gs_usado}\n")
        f.write(f"\nTotal: {len(trocaram)}\n")

    # ---- Tabela 3: delta_ef_nao_trocaram.txt (ΔEf + GS final) ----
    with open(os.path.join(TABELAS_DIR, "delta_ef_nao_trocaram.txt"), "w") as f:
        f.write("=" * 100 + "\n")
        f.write("MATERIAIS QUE NÃO TROCARAM — ΔEf (AFM - FM) + GS FINAL\n")
        f.write("=" * 100 + "\n\n")
        f.write(f"{'ID':<35} {'Fórmula':<18} {'ΔEf (meV/at)':<14} {'GS final'}\n")
        f.write("-" * 90 + "\n")
        for r in nao_trocaram:
            if r["ef_fm"] is not None and r["ef_afm"] is not None:
                delta_mev = (r["ef_afm"] - r["ef_fm"]) * 1000.0
                gs_real   = "FM" if r["ef_fm"] < r["ef_afm"] else "AFM"
                f.write(f"{r['id']:<35} {r['formula']:<18} {delta_mev:<14.2f} {gs_real}\n")
            else:
                f.write(f"{r['id']:<35} {r['formula']:<18} {'N/A':<14} N/A\n")
        f.write(f"\nTotal: {len(nao_trocaram)}\n")

    print(f"[OK] Tabelas antigas salvas em {RELATORIOS_DIR}")
    print(f"[OK] Novas tabelas salvas em {TABELAS_DIR}")
    print(f"\nTotal: {len(rows)} | FM: {len(rows_fm)} | AFM: {len(rows_afm)} | Problemas: {len(rows_prob)}")
    print(f"Não trocaram: {len(nao_trocaram)} | Trocaram: {len(trocaram)}")


if __name__ == "__main__":
    main()
