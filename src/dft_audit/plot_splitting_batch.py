#!/usr/bin/env python3
"""
plot_splitting_batch.py
Para cada ID_*/BANDS_<MODO>_v2 gera o plot de bandas up/down destacando
automaticamente as bandas com maior spin splitting, e escreve um resumo CSV
ordenado pelo maior splitting.

Uso (a partir de batch_top10):
    python plot_splitting_batch.py .
    python plot_splitting_batch.py . --ids ID_1892_CrCl ID_2393_MnS --modes AFM FM
    python plot_splitting_batch.py . --window -1.0 1.5 --nhl 4 --no-shift
"""
import argparse
import csv
import glob
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")  # sem display no cluster
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator


# ============================================================
# LEITURA
# ============================================================
def read_eigenval(filename):
    """Retorna E_up, E_dn com shape (nk, nb). Exige ISPIN=2."""
    with open(filename) as f:
        lines = f.readlines()
    ne, nk, nb = map(int, lines[5].split()[:3])
    idx = 6
    E_up = np.zeros((nk, nb))
    E_dn = np.zeros((nk, nb))
    for ik in range(nk):
        while idx < len(lines) and lines[idx].strip() == "":
            idx += 1
        idx += 1  # linha do k-point
        for ib in range(nb):
            parts = lines[idx].split()
            if len(parts) < 5:
                raise ValueError("EIGENVAL sem duas componentes de spin (ISPIN=1?)")
            E_up[ik, ib] = float(parts[1])
            E_dn[ik, ib] = float(parts[2])
            idx += 1
    return nk, nb, E_up, E_dn


def read_efermi(*dirs):
    """Pega o último 'E-fermi' do OUTCAR do primeiro diretório que tiver."""
    for d in dirs:
        path = os.path.join(d, "OUTCAR")
        if not os.path.isfile(path):
            continue
        val = None
        with open(path, errors="ignore") as f:
            for line in f:
                m = re.search(r"E-fermi\s*:\s*(-?\d+\.\d+)", line)
                if m:
                    val = float(m.group(1))
        if val is not None:
            return val, os.path.basename(d)
    return 0.0, "nenhum (E_F=0)"


def _fmt_label(lab):
    lab = lab.strip().strip("$")
    if lab.upper() in ("G", "GAMMA", "\\GAMMA"):
        return r"$\Gamma$"
    return lab


def kpath_ticks(kpoints_file, nk):
    """Posições e labels dos pontos de alta simetria a partir do KPOINTS
    (line-mode). Fallback: Γ M K Γ com 3 segmentos iguais."""
    fallback_pos = [0, nk / 3 - 0.5, 2 * nk / 3 - 0.5, nk - 1]
    fallback_lab = [r"$\Gamma$", "M", "K", r"$\Gamma$"]
    try:
        with open(kpoints_file) as f:
            L = [l.rstrip("\n") for l in f]
        npts = int(L[1].split()[0])
        if not L[2].strip().lower().startswith("l"):
            raise ValueError("KPOINTS não está em line-mode")
        pts = []
        for l in L[4:]:
            if not l.strip():
                continue
            m = re.match(r"^\s*(\S+\s+\S+\s+\S+)\s*[!#]?\s*(.*)$", l)
            if m:
                pts.append(m.group(2).strip())
        nseg = len(pts) // 2
        if nseg == 0 or nseg * npts != nk:
            raise ValueError("nk != nseg*npts")
        pos = [0] + [(i + 1) * npts - 0.5 for i in range(nseg - 1)] + [nk - 1]
        labs = [_fmt_label(pts[0])]
        for i in range(nseg):
            end = pts[2 * i + 1]
            nxt = pts[2 * i + 2] if i < nseg - 1 else None
            if nxt is None or nxt == end:
                labs.append(_fmt_label(end))
            else:
                labs.append(_fmt_label(end) + "|" + _fmt_label(nxt))
        return pos, labs, True
    except Exception:
        return fallback_pos, fallback_lab, False


# ============================================================
# ANÁLISE
# ============================================================
def analyse(E_up, E_dn, ymin, ymax, nhl):
    """Splitting só onde a banda está dentro da janela [ymin, ymax]."""
    diff = E_up - E_dn
    in_win = ((E_up >= ymin) & (E_up <= ymax)) | ((E_dn >= ymin) & (E_dn <= ymax))
    d = np.where(in_win, np.abs(diff), 0.0)
    per_band = d.max(axis=0)
    order = [int(b) for b in np.argsort(per_band)[::-1] if per_band[b] > 0][:nhl]
    ik_max, ib_max = np.unravel_index(np.argmax(d), d.shape)
    return diff, per_band, order, int(ik_max), int(ib_max)


# ============================================================
# PLOT
# ============================================================
def make_plot(out, title, E_up, E_dn, diff, order, ik_max, ib_max,
              ticks, ymin, ymax, ef_label):
    nk, nb = E_up.shape
    k = np.arange(nk)
    pos, labs = ticks
    fig, ax = plt.subplots(figsize=(11, 7))

    for ib in range(nb):
        ax.plot(k, E_up[:, ib], color="lightgray", lw=0.6, zorder=1)
        ax.plot(k, E_dn[:, ib], color="lightgray", lw=0.6, ls="--", zorder=1)

    cmap = plt.get_cmap("tab10")
    for i, ib in enumerate(order):
        c = cmap(i % 10)
        ax.plot(k, E_up[:, ib], color=c, lw=2.0, label=f"Band {ib+1} ↑", zorder=3)
        ax.plot(k, E_dn[:, ib], color=c, lw=2.0, ls="--", label=f"Band {ib+1} ↓", zorder=3)

    ax.axhline(0, color="k", lw=0.8, ls=":", zorder=0)
    for x in pos[1:-1]:
        ax.axvline(x, color="gray", lw=0.5, alpha=0.6)

    # anotação do splitting máximo (dentro da janela)
    y0 = E_up[ik_max, ib_max]
    dx = 0.12 * nk if ik_max < 0.6 * nk else -0.25 * nk
    ytxt = min(max(y0 + 0.25, ymin + 0.1), ymax - 0.15)
    ax.annotate(
        f"max splitting = {diff[ik_max, ib_max]*1000:+.1f} meV\n"
        f"(band {ib_max+1}, k={ik_max})",
        xy=(ik_max, y0), xytext=(ik_max + dx, ytxt),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.8),
        zorder=5,
    )

    ax.set_ylim(ymin, ymax)
    ax.set_xlim(0, nk - 1)
    ax.set_xticks(pos)
    ax.set_xticklabels(labs, fontsize=18)
    ax.set_ylabel(r"$E - E_F$ (eV)" if ef_label else "E (eV)", fontsize=16)
    ax.set_xlabel("k-path", fontsize=16)
    ax.set_title(title, fontsize=18)
    ax.tick_params(axis="y", labelsize=14)
    ax.legend(loc="upper right", fontsize=11, ncol=2)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(out, dpi=220)
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================
def process(id_dir, mode, suffix, ymin, ymax, nhl, shift, outdir):
    name = os.path.basename(os.path.normpath(id_dir))
    bdir = os.path.join(id_dir, f"BANDS_{mode}_{suffix}")
    sdir = os.path.join(id_dir, f"SCF_{mode}_{suffix}")
    eig = os.path.join(bdir, "EIGENVAL")
    if not os.path.isfile(eig):
        print(f"[skip] {name} {mode}: sem {eig}")
        return None

    nk, nb, E_up, E_dn = read_eigenval(eig)
    ef, ef_src = read_efermi(sdir, bdir) if shift else (0.0, "sem shift")
    E_up, E_dn = E_up - ef, E_dn - ef

    diff, per_band, order, ik_max, ib_max = analyse(E_up, E_dn, ymin, ymax, nhl)
    pos, labs, from_kpts = kpath_ticks(os.path.join(bdir, "KPOINTS"), nk)
    if not from_kpts:
        print(f"[aviso] {name} {mode}: KPOINTS não parseado, usando Γ-M-K-Γ genérico")

    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"{name}_{mode}_splitting.png")
    make_plot(out, f"{name} ({mode})", E_up, E_dn, diff, order, ik_max, ib_max,
              (pos, labs), ymin, ymax, shift)

    return {
        "id": name,
        "mode": mode,
        "max_split_window_meV": round(abs(diff[ik_max, ib_max]) * 1000, 3),
        "band": ib_max + 1,
        "k_index": ik_max,
        "max_split_allbands_meV": round(np.abs(diff).max() * 1000, 3),
        "E_F_eV": round(ef, 4),
        "E_F_source": ef_src,
        "nk": nk,
        "nb": nb,
        "png": out,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", nargs="?", default=".", help="diretório com as pastas ID_*")
    ap.add_argument("--ids", nargs="*", help="lista de IDs (padrão: todos ID_*)")
    ap.add_argument("--modes", nargs="*", default=["AFM"], help="AFM e/ou FM")
    ap.add_argument("--suffix", default="v2")
    ap.add_argument("--window", nargs=2, type=float, default=[-0.8, 1.2],
                    metavar=("YMIN", "YMAX"))
    ap.add_argument("--nhl", type=int, default=3, help="nº de bandas destacadas")
    ap.add_argument("--no-shift", action="store_true",
                    help="não subtrai E_F (reproduz o script antigo)")
    ap.add_argument("--outdir", default="splitting_plots")
    a = ap.parse_args()

    if a.ids:
        id_dirs = [os.path.join(a.base, i) for i in a.ids]
    else:
        id_dirs = sorted(d for d in glob.glob(os.path.join(a.base, "ID_*")) if os.path.isdir(d))

    rows = []
    for d in id_dirs:
        for mode in a.modes:
            try:
                r = process(d, mode, a.suffix, a.window[0], a.window[1],
                            a.nhl, not a.no_shift, a.outdir)
            except Exception as e:
                print(f"[erro] {d} {mode}: {e}")
                continue
            if r:
                rows.append(r)

    if not rows:
        print("Nada processado.")
        return

    rows.sort(key=lambda r: r["max_split_window_meV"], reverse=True)
    csv_path = os.path.join(a.outdir, "splitting_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'ID':<24}{'modo':<6}{'max (meV)':>10}{'banda':>7}{'k':>6}{'max todas (meV)':>17}{'E_F':>9}")
    for r in rows:
        print(f"{r['id']:<24}{r['mode']:<6}{r['max_split_window_meV']:>10.2f}"
              f"{r['band']:>7}{r['k_index']:>6}{r['max_split_allbands_meV']:>17.2f}{r['E_F_eV']:>9.3f}")
    print(f"\nPlots e CSV em: {a.outdir}/")


if __name__ == "__main__":
    main()
