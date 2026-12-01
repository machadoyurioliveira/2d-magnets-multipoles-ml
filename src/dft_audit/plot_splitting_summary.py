#!/usr/bin/env python3
"""
plot_splitting_summary.py
Gráfico de barras horizontais com o maior spin splitting (meV) por material,
lido de splitting_plots/splitting_summary.csv.

Uso:
    python plot_splitting_summary.py
    python plot_splitting_summary.py --csv splitting_plots/splitting_summary.csv --log
    python plot_splitting_summary.py --col max_split_allbands_meV --out resumo_all.png
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="splitting_plots/splitting_summary.csv")
    ap.add_argument("--col", default="max_split_window_meV",
                    help="coluna a plotar (max_split_window_meV ou max_split_allbands_meV)")
    ap.add_argument("--out", default="splitting_plots/splitting_summary.png")
    ap.add_argument("--log", action="store_true", help="eixo x em escala log")
    a = ap.parse_args()

    with open(a.csv) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("CSV vazio.")

    rows.sort(key=lambda r: float(r[a.col]))  # maior fica no topo
    labels = [f"{r['id']} ({r['mode']})" for r in rows]
    vals = [float(r[a.col]) for r in rows]
    mode_color = {"AFM": "#1f77b4", "FM": "#d62728"}
    colors = [mode_color.get(r["mode"], "gray") for r in rows]

    fig, ax = plt.subplots(figsize=(9, 0.5 * len(rows) + 2))
    bars = ax.barh(labels, vals, color=colors, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.1f}",
                va="center", fontsize=10)

    if a.log:
        ax.set_xscale("log")
    ax.set_xlabel("Máximo |E↑ − E↓| (meV)", fontsize=13)
    ax.set_title("Spin splitting máximo por material", fontsize=15)
    ax.grid(axis="x", alpha=0.3, zorder=0)
    ax.margins(x=0.12)

    modes = sorted({r["mode"] for r in rows})
    if len(modes) > 1:
        handles = [plt.Rectangle((0, 0), 1, 1, color=mode_color.get(m, "gray")) for m in modes]
        ax.legend(handles, modes, loc="lower right")

    plt.tight_layout()
    plt.savefig(a.out, dpi=220)
    print(f"Salvo: {a.out}")


if __name__ == "__main__":
    main()
