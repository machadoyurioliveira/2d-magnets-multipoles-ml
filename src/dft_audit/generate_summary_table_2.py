#!/usr/bin/env python3
"""
generate_summary_table_2.py
Rodar de dentro de: /home/<user>/batches_dft

Gera tabela para materiais que TROCARAM de GS, usando o estado
convergido de menor Ef como GS final.

Para cada material que trocou:
1. Verifica estado convergido de SCF_FM_v2 e SCF_AFM_v2
2. Se ambos convergiram para o mesmo estado → calcula Ef dos dois, usa menor
3. Se só um convergiu → usa esse
4. Se nenhum convergiu → indeterminado
"""

import os
import subprocess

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
M_THRESHOLD = 0.20

# ================================================================
# HELPERS (mesmos do generate_summary_table.py)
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
# ANÁLISE
# ================================================================
def analyze(refs):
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

            state_fm  = get_converged_state(os.path.join(material_path, "SCF_FM_v2"))
            state_afm = get_converged_state(os.path.join(material_path, "SCF_AFM_v2"))

            fm_ok  = (state_fm  == "FM")
            afm_ok = (state_afm == "AFM")

            # Pula os que NÃO trocaram
            if fm_ok or afm_ok:
                continue

            formula = get_formula(material_path)

            # Calcula Ef para FM e AFM
            ef_fm = ef_afm = None
            for gs in ["FM", "AFM"]:
                scf_dir = os.path.join(material_path, f"SCF_{gs}_v2")
                outcar  = os.path.join(scf_dir, "OUTCAR")
                poscar  = os.path.join(scf_dir, "POSCAR")
                if os.path.exists(outcar) and os.path.exists(poscar):
                    t = read_toten(outcar)
                    if t is not None:
                        ef = calc_ef(t, poscar, refs)
                        if gs == "FM":
                            ef_fm = ef
                        else:
                            ef_afm = ef

            # Determina GS e input de menor Ef
            conv_states = set(s for s in [state_fm, state_afm]
                             if s not in ("MISSING", "FAILED", "NM", "MIXED"))

            if len(conv_states) == 0:
                gs_final   = "INDETERMINADO"
                best_input = "N/A"
                ef_best    = None
            elif len(conv_states) == 1:
                gs_final = list(conv_states)[0]
                # Pega o menor Ef entre os dois
                if ef_fm is not None and ef_afm is not None:
                    if ef_fm < ef_afm:
                        best_input = "SCF_FM"
                        ef_best    = ef_fm
                    else:
                        best_input = "SCF_AFM"
                        ef_best    = ef_afm
                elif ef_fm is not None:
                    best_input = "SCF_FM"
                    ef_best    = ef_fm
                elif ef_afm is not None:
                    best_input = "SCF_AFM"
                    ef_best    = ef_afm
                else:
                    best_input = "N/A"
                    ef_best    = None
            else:
                # Convergiram para estados diferentes — usa o de menor Ef
                if ef_fm is not None and ef_afm is not None:
                    if ef_fm < ef_afm:
                        gs_final   = state_fm
                        best_input = "SCF_FM"
                        ef_best    = ef_fm
                    else:
                        gs_final   = state_afm
                        best_input = "SCF_AFM"
                        ef_best    = ef_afm
                else:
                    gs_final   = "INDETERMINADO"
                    best_input = "N/A"
                    ef_best    = None

            rows.append({
                "batch":      batch_name,
                "id":         folder,
                "formula":    formula,
                "state_fm":   state_fm,
                "state_afm":  state_afm,
                "gs_final":   gs_final,
                "best_input": best_input,
                "ef_best":    ef_best,
            })

    return rows


# ================================================================
# TXT
# ================================================================
def write_txt(rows):
    os.makedirs(TABELAS_DIR, exist_ok=True)
    filepath = os.path.join(TABELAS_DIR, "trocaram_gs_convergido.txt")

    fm_rows  = [r for r in rows if r["gs_final"] == "FM"]
    afm_rows = [r for r in rows if r["gs_final"] == "AFM"]
    ind_rows = [r for r in rows if r["gs_final"] == "INDETERMINADO"]
    oth_rows = [r for r in rows if r["gs_final"] not in ("FM","AFM","INDETERMINADO")]

    with open(filepath, "w") as f:
        f.write("=" * 110 + "\n")
        f.write("MATERIAIS QUE TROCARAM — GS PELO ESTADO CONVERGIDO DE MENOR Ef\n")
        f.write("=" * 110 + "\n\n")
        f.write(f"Total: {len(rows)} | FM: {len(fm_rows)} | AFM: {len(afm_rows)} | "
                f"Outros: {len(oth_rows)} | Indeterminado: {len(ind_rows)}\n\n")

        header = f"{'ID':<35} {'Fórmula':<18} {'FM->':<8} {'AFM->':<8} {'GS':<8} {'Input menor Ef':<15} {'Ef (eV/at)'}\n"
        f.write(header)
        f.write("-" * 110 + "\n")

        for r in sorted(rows, key=lambda x: (x["gs_final"], x["id"])):
            ef_str = f"{r['ef_best']:.4f}" if r["ef_best"] is not None else "N/A"
            f.write(
                f"{r['id']:<35} {r['formula']:<18} {r['state_fm']:<8} {r['state_afm']:<8} "
                f"{r['gs_final']:<8} {r['best_input']:<15} {ef_str}\n"
            )

    print(f"[OK] {filepath}")
    return filepath


# ================================================================
# LATEX
# ================================================================
LATEX_HEADER = r"""\documentclass[a4paper,10pt]{article}
\usepackage[utf8]{inputenc}
\usepackage{amsmath, amssymb}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage[margin=2cm]{geometry}
\usepackage{xcolor}
\usepackage{array}

\definecolor{fmcolor}{RGB}{31,119,180}
\definecolor{afmcolor}{RGB}{214,39,40}
\definecolor{indcolor}{RGB}{128,128,128}

\title{Materiais que Trocaram de GS\\
\large GS pelo Estado Convergido de Menor $E_f$}
\date{}

\begin{document}
\maketitle
"""


def write_latex(rows):
    fm_rows  = [r for r in rows if r["gs_final"] == "FM"]
    afm_rows = [r for r in rows if r["gs_final"] == "AFM"]
    ind_rows = [r for r in rows if r["gs_final"] == "INDETERMINADO"]
    oth_rows = [r for r in rows if r["gs_final"] not in ("FM","AFM","INDETERMINADO")]

    tex = LATEX_HEADER
    tex += f"""
\\section*{{Resumo}}
\\begin{{itemize}}
  \\item Total de materiais que trocaram: {len(rows)}
  \\item GS = FM: \\textcolor{{fmcolor}}{{{len(fm_rows)}}}
  \\item GS = AFM: \\textcolor{{afmcolor}}{{{len(afm_rows)}}}
  \\item Outros estados: {len(oth_rows)}
  \\item Indeterminado: \\textcolor{{indcolor}}{{{len(ind_rows)}}}
\\end{{itemize}}

\\section*{{Tabela}}
\\begin{{center}}
\\small
\\begin{{longtable}}{{c l l l c l r}}
\\toprule
\\textbf{{\\#}} & \\textbf{{ID}} & \\textbf{{Fórmula}} & \\textbf{{Convergido}} & \\textbf{{GS}} & \\textbf{{Input}} & \\textbf{{$E_f$ (eV/at)}} \\\\
\\midrule
\\endfirsthead
\\toprule
\\textbf{{\\#}} & \\textbf{{ID}} & \\textbf{{Fórmula}} & \\textbf{{Convergido}} & \\textbf{{GS}} & \\textbf{{Input}} & \\textbf{{$E_f$ (eV/at)}} \\\\
\\midrule
\\endhead
\\bottomrule
\\endfoot
"""
    sorted_rows = sorted(rows, key=lambda x: (x["gs_final"], x["id"]))
    prev_gs = None
    for idx, r in enumerate(sorted_rows, start=1):
        if prev_gs is not None and r["gs_final"] != prev_gs:
            tex += r"\midrule" + "\n"
            label = r["gs_final"] if r["gs_final"] != "INDETERMINADO" else "Indeterminado"
            tex += f"\\multicolumn{{8}}{{c}}{{\\textit{{--- {label} ---}}}} \\\\\n"
            tex += r"\midrule" + "\n"
        elif prev_gs is None:
            label = r["gs_final"] if r["gs_final"] != "INDETERMINADO" else "Indeterminado"
            tex += f"\\multicolumn{{8}}{{c}}{{\\textit{{--- {label} ---}}}} \\\\\n"
            tex += r"\midrule" + "\n"

        formula_esc = r["formula"].replace("_", r"\_")
        id_esc      = r["id"].replace("_", r"\_")
        ef_str      = f"{r['ef_best']:.4f}" if r["ef_best"] is not None else "N/A"

        if r["gs_final"] == "FM":
            color = "fmcolor"
        elif r["gs_final"] == "AFM":
            color = "afmcolor"
        else:
            color = "indcolor"

        convergido = f"FM$\\to${r['state_fm']} / AFM$\\to${r['state_afm']}"
        tex += (
            f"{idx} & {id_esc} & ${formula_esc}$ & {convergido} & "
            f"\\textcolor{{{color}}}{{{r['gs_final']}}} & {r['best_input']} & {ef_str} \\\\\n"
        )
        prev_gs = r["gs_final"]

    tex += r"""
\end{longtable}
\end{center}
\end{document}
"""

    tex_path = os.path.join(RELATORIOS_DIR, "tabela_trocaram.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"[OK] {tex_path}")


# ================================================================
# MAIN
# ================================================================
def main():
    os.makedirs(TABELAS_DIR, exist_ok=True)
    refs = load_refs()
    rows = analyze(refs)
    print(f"[INFO] {len(rows)} materiais que trocaram.")
    write_txt(rows)
    write_latex(rows)
    print("[INFO] Concluído.")


if __name__ == "__main__":
    main()
