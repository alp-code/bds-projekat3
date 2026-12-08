"""
Projekat 3 - Grafici i tabela iz merenja performansi (benchmark_ml.ps1).

Ulaz:
  results/bench/vremena_ml.csv  - vremena koja mere same aplikacije (train.py: samo fit,
                                  predict.py: samo klasifikacija), jedna linija po pokretanju
  results/benchmark_ml.csv      - ukupno vreme celog pokretanja (spark-submit + kontejner),
                                  meri ga PowerShell skripta
Izlaz:
  results/grafici/benchmark_ml_vreme.png, results/grafici/benchmark_ml_ubrzanje.png,
  results/benchmark_ml_sazetak.csv

Pokretanje (iz foldera projekat3):  python src/plot_benchmark_ml.py
"""
import os

import matplotlib
matplotlib.use("Agg")                      # crtanje u fajl, bez prozora
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

IN_APP = "results/bench/vremena_ml.csv"
IN_WALL = "results/benchmark_ml.csv"
IN_2G = "results/proba_2g/vremena_ml.csv"          # kontrolno merenje 
OUT_DIR = "results/grafici"

# iste boje kao u visualize.py: plavo = RF, narandzasto = GBT
COLORS = {"rf": "#2a78d6", "gbt": "#eb6834"}
NAMES = {"rf": "Random Forest (20 stabala, dubina 12)", "gbt": "GBT (50 iteracija, dubina 6)"}
IDEAL = "#8a8a85"
INK, INK2, GRID = "#21211f", "#6b6b66", "#e6e5e0"
TITLES = {"train": "Treniranje (fit, 1,07 mil. redova)",
          "predict": "Klasifikacija holdout skupa (573.392 reda)"}


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_xlabel("broj jezgara (Spark executori)", color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)


def fit_model(p, T):
    """T(p) = a + b/p + c*p  (fiksni trosak + paralelni rad + trosak koordinacije).
    Sva tri clana su troskovi, pa ih ogranicavamo na a, b, c >= 0
    (nenegativna metoda najmanjih kvadrata)."""
    from scipy.optimize import nnls
    A = np.column_stack([np.ones_like(p), 1 / p, p])
    (a, b, c), _ = nnls(A, T)
    return a, b, c


def main():
    app = pd.read_csv(IN_APP)
    app = app[app["jezgra"].astype(str) != "sva"].copy()
    app["jezgra"] = app["jezgra"].astype(int)
    app["model"] = app["model"].str.replace("binary_", "", regex=False)   # binary_rf -> rf
    agg = (app.groupby(["faza", "model", "jezgra"])["sekundi"]
              .agg(["mean", "std", "count"]).reset_index())

    wall = None
    if os.path.exists(IN_WALL):
        w = pd.read_csv(IN_WALL)
        wall = (w.groupby(["aplikacija", "model", "jezgra"])["sekundi"].mean()
                 .rename("ukupno_s").reset_index().rename(columns={"aplikacija": "faza"}))

    faze = [f for f in TITLES if f in set(agg["faza"])]
    modeli = [m for m in COLORS if m in set(agg["model"])]

    # ---------- tabela: vreme, ubrzanje S(p) = T(1)/T(p), efikasnost E(p) = S(p)/p ----------
    rows = []
    for f in faze:
        for m in modeli:
            d = agg[(agg.faza == f) & (agg.model == m)].sort_values("jezgra")
            if d.empty:
                continue
            t1 = d["mean"].iloc[0]
            for _, r in d.iterrows():
                s = t1 / r["mean"]
                rows.append([f, m, r.jezgra, r["mean"], r["std"], int(r["count"]), s, s / r.jezgra])
    tab = pd.DataFrame(rows, columns=["faza", "model", "jezgra", "prosek_s", "std_s",
                                      "ponavljanja", "ubrzanje", "efikasnost"])
    if wall is not None:
        tab = tab.merge(wall, on=["faza", "model", "jezgra"], how="left")
    tab.to_csv("results/benchmark_ml_sazetak.csv", index=False)
    print(tab.round(3).to_string(index=False))

    fits = {}
    print()
    for f in faze:
        for m in modeli:
            d = agg[(agg.faza == f) & (agg.model == m)].sort_values("jezgra")
            if len(d) < 3:
                continue
            a, b, c = fit_model(d.jezgra.to_numpy(float), d["mean"].to_numpy(float))
            fits[(f, m)] = (a, b, c)
            p_opt = np.sqrt(b / c) if b > 0 and c > 0 else float("nan")
            print(f"{f:8s} {m:4s}: T(p) = {a:6.2f} + {b:7.2f}/p + {c:5.2f}*p"
                  f"   ->  p* = sqrt(b/c) = {p_opt:.2f}")

    os.makedirs(OUT_DIR, exist_ok=True)

    # ---------- grafik 1: vreme po broju jezgara ----------
    fig, axes = plt.subplots(1, len(faze), figsize=(6.5 * len(faze), 4.8), squeeze=False)
    for ax, f in zip(axes[0], faze):
        for m in modeli:
            d = agg[(agg.faza == f) & (agg.model == m)].sort_values("jezgra")
            if d.empty:
                continue
            ax.errorbar(d.jezgra, d["mean"], yerr=d["std"].fillna(0), color=COLORS[m],
                        linewidth=2, marker="o", markersize=8, markeredgecolor="white",
                        markeredgewidth=2, capsize=4, label=NAMES[m])
            if (f, m) in fits:
                a, b, c = fits[(f, m)]
                xs = np.linspace(d.jezgra.min(), d.jezgra.max(), 100)
                ax.plot(xs, a + b / xs + c * xs, color=COLORS[m], linewidth=1, linestyle=":")
            for _, r in d.iloc[[0, -1]].iterrows():
                dy = 10 if m == "gbt" else -18          # GBT iznad tacke, RF ispod
                ax.annotate(f"{r['mean']:.1f} s", (r.jezgra, r["mean"]), textcoords="offset points",
                            xytext=(0, dy), ha="center", color=INK, fontsize=9)
        if f == "train" and os.path.exists(IN_2G):       # kontrolno merenje: 1 jezgro, 2 GB
            t2g = pd.read_csv(IN_2G)["sekundi"].mean()
            ax.plot([1], [t2g], linestyle="none", marker="o", markersize=9,
                    markerfacecolor="white", markeredgecolor=COLORS["gbt"], markeredgewidth=2,
                    label="GBT, 1 jezgro sa 2 GB memorije")
            ax.annotate(f"{t2g:.1f} s", (1, t2g), textcoords="offset points", xytext=(10, 0),
                        va="center", color=INK, fontsize=9)
        ax.set_xticks(sorted(agg.jezgra.unique()))
        ax.set_ylim(0, agg.loc[agg.faza == f, "mean"].max() * 1.15)   # mesto za oznake iznad
        style(ax, TITLES[f], "vreme [s]")
        h, l = ax.get_legend_handles_labels()
        order = sorted(range(len(l)), key=lambda i: "2 GB" in l[i])  # kontrolna tacka na kraj
        ax.legend([h[i] for i in order], [l[i] for i in order], frameon=False, fontsize=9,
                  loc="upper right")
    fig.text(0.01, 0.01, "tačkasta linija = model T(p) = a + b/p + c·p;  "
             "greške = standardna devijacija ponavljanja", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f"{OUT_DIR}/benchmark_ml_vreme.png", dpi=150)
    plt.close(fig)

    # ---------- grafik 2: ubrzanje u odnosu na 1 jezgro ----------
    fig, axes = plt.subplots(1, len(faze), figsize=(6.5 * len(faze), 4.8), squeeze=False)
    for ax, f in zip(axes[0], faze):
        t = tab[tab.faza == f]
        ps = np.array(sorted(t.jezgra.unique()))
        ax.plot(ps, ps, color=IDEAL, linewidth=2, linestyle=":", label="idealno S(p) = p")
        for m in modeli:
            d = t[t.model == m].sort_values("jezgra")
            if d.empty:
                continue
            ax.plot(d.jezgra, d.ubrzanje, color=COLORS[m], linewidth=2, marker="o", markersize=8,
                    markeredgecolor="white", markeredgewidth=2, label=NAMES[m])
            last = d.iloc[-1]
            ax.annotate(f"{last.ubrzanje:.2f}×", (last.jezgra, last.ubrzanje),
                        textcoords="offset points", xytext=(12, 7 if m == "gbt" else -7),
                        va="center", color=INK, fontsize=9)
        ax.set_xticks(ps)
        ax.set_ylim(bottom=0)
        ax.set_xlim(ps.min() - 0.3, ps.max() + 0.8)
        style(ax, TITLES[f], "ubrzanje S(p) = T(1) / T(p)")
        ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/benchmark_ml_ubrzanje.png", dpi=150)
    plt.close(fig)

    print(f"\nGrafici: {OUT_DIR}/benchmark_ml_vreme.png, {OUT_DIR}/benchmark_ml_ubrzanje.png")
    print("Tabela:  results/benchmark_ml_sazetak.csv")


if __name__ == "__main__":
    main()