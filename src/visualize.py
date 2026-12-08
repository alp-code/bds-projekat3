"""
Projekat 3 - Vizuelizacija rezultata treniranja i predikcije (Matplotlib + Seaborn).

Cita JSON/CSV fajlove iz results/ (napravljene sa train.py i predict.py) i crta grafike
u results/grafici/. Pokrece se lokalno (Windows), iz foldera projekat3:

    python src/visualize.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")                      # crtanje u fajl, bez prozora
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

RES = "results"
OUT = os.path.join(RES, "grafici")

# Ista boja = isti model na svim graficima
COLORS = {"binary_rf": "#2a78d6", "binary_gbt": "#eb6834", "multiclass_rf": "#1baf7a"}
NAMES = {"binary_rf": "Binarni RF", "binary_gbt": "Binarni GBT", "multiclass_rf": "Viseklasni RF"}
INK, INK2, GRID = "#21211f", "#6b6b66", "#e6e5e0"


def load_json(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        print(f"  (nema {path}, preskacem)")
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def style(ax, title, xlabel=None, ylabel=None, grid_axis="y"):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)
    print(f"  {os.path.join(OUT, name)}")


# ------------------------------------------------------------------ 1) metrike modela
def plot_metrics(train, test):
    """RF naspram GBT na testu + validacija naspram testa (provera preucenja)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # a) binarni RF naspram GBT na testnom skupu
    ax = axes[0]
    metrics = ["accuracy", "f1", "areaUnderROC", "macroF1"]
    labels = ["Accuracy", "F1", "AUC-ROC", "Macro F1"]
    models = [m for m in ("binary_rf", "binary_gbt") if test.get(m)]
    x = np.arange(len(metrics))
    w = 0.38
    for i, m in enumerate(models):
        vals = [test[m]["metrics"].get(k, 0) for k in metrics]
        bars = ax.bar(x + (i - 0.5) * w, vals, w - 0.03, color=COLORS[m], label=NAMES[m])
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylim(0.85, 1.005)
    style(ax, "Binarna klasifikacija na testnom skupu", ylabel="vrednost metrike")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9)

    # b) validacija naspram testa (F1) za sva tri modela
    ax = axes[1]
    models = [m for m in COLORS if train.get(m) and test.get(m)]
    x = np.arange(len(models))
    val = [train[m]["metrics"]["f1"] for m in models]
    tst = [test[m]["metrics"]["f1"] for m in models]
    b1 = ax.bar(x - w / 2, val, w - 0.03, color="#b9b8b2", label="validacija (14 %)")
    b2 = ax.bar(x + w / 2, tst, w - 0.03, color=[COLORS[m] for m in models], label="test (30 %)")
    for bars, vals in ((b1, val), (b2, tst)):
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [NAMES[m] for m in models])
    ax.set_ylim(0.85, 1.0)
    style(ax, "F1: validacija naspram testa (provera preucenja)", ylabel="F1 (weighted)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9)
    save(fig, "1_metrike_modela.png")


# ------------------------------------------------------------------ 2) matrice konfuzije
def plot_confusion(test):
    # binarni modeli: 2x2, normalizovano po redu (= recall)
    models = [m for m in ("binary_rf", "binary_gbt") if test.get(m)]
    if models:
        fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.3), squeeze=False)
        for ax, m in zip(axes[0], models):
            cm = np.array(test[m]["confusion_matrix"], dtype=float)
            pct = cm / cm.sum(axis=1, keepdims=True)
            annot = np.array([[f"{p:.1%}\n({int(c):,})" for p, c in zip(rp, rc)]
                              for rp, rc in zip(pct, cm)])
            sns.heatmap(pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
                        xticklabels=test[m]["labels"], yticklabels=test[m]["labels"],
                        linewidths=2, linecolor="white", ax=ax, annot_kws={"fontsize": 10})
            ax.set_title(NAMES[m], loc="left", fontsize=12, color=INK, pad=10)
            ax.set_xlabel("predvidjeno", color=INK2)
            ax.set_ylabel("stvarno", color=INK2)
        save(fig, "2_matrica_konfuzije_binarna.png")

    # viseklasni model: 15x15, normalizovano po redu
    m = test.get("multiclass_rf")
    if m:
        cm = np.array(m["confusion_matrix"], dtype=float)
        rows = cm.sum(axis=1, keepdims=True)
        pct = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
        annot = np.where(pct >= 0.005, np.vectorize(lambda p: f"{p:.0%}")(pct), "")
        fig, ax = plt.subplots(figsize=(11, 9))
        sns.heatmap(pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1,
                    xticklabels=m["labels"], yticklabels=m["labels"], linewidths=1,
                    linecolor="white", ax=ax, annot_kws={"fontsize": 8},
                    cbar_kws={"label": "udeo stvarne klase (recall po redu)"})
        ax.set_title("Viseklasni RF - matrica konfuzije na testnom skupu (red = stvarna klasa)",
                     loc="left", fontsize=12, color=INK, pad=10)
        ax.set_xlabel("predvidjena klasa", color=INK2)
        ax.set_ylabel("stvarna klasa", color=INK2)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        save(fig, "3_matrica_konfuzije_viseklasna.png")


# ------------------------------------------------------------------ 3) F1 po klasi
def plot_per_class(test):
    m = test.get("multiclass_rf")
    if not m:
        return
    df = (pd.DataFrame(m["per_class"]).T.reset_index().rename(columns={"index": "klasa"}))
    df = df[df["support"] > 0].sort_values("f1")
    fig, ax = plt.subplots(figsize=(10, 6.5))
    y = np.arange(len(df))
    ax.barh(y, df["f1"], height=0.7, color=COLORS["multiclass_rf"])
    for yi, (f1, rec, prec, sup) in enumerate(zip(df["f1"], df["recall"], df["precision"],
                                                  df["support"])):
        ax.annotate(f"F1 {f1:.2f}   (P {prec:.2f}, R {rec:.2f}, n={int(sup):,})", (f1, yi),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8,
                    color=INK)
    ax.set_yticks(y, df["klasa"])
    ax.set_xlim(0, 1.45)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    style(ax, "Viseklasni RF - F1 po klasi na testnom skupu", xlabel="F1", grid_axis="x")
    save(fig, "4_f1_po_klasi.png")


# ------------------------------------------------------------------ 4) vaznost osobina
def plot_importances(train, top=12):
    models = [m for m in COLORS if train.get(m) and train[m].get("feature_importances")]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(5.4 * len(models), 5.2), squeeze=False)
    for ax, m in zip(axes[0], models):
        imp = list(train[m]["feature_importances"].items())[:top][::-1]
        names = [k.replace("_idx", "") for k, _ in imp]
        vals = [v for _, v in imp]
        ax.barh(np.arange(len(vals)), vals, height=0.7, color=COLORS[m])
        for yi, v in enumerate(vals):
            ax.annotate(f"{v:.3f}", (v, yi), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
        ax.set_yticks(np.arange(len(vals)), names)
        ax.set_xlim(0, max(vals) * 1.25)
        style(ax, f"{NAMES[m]} - top {top} osobina", xlabel="vaznost", grid_axis="x")
    save(fig, "5_vaznost_osobina.png")


# ------------------------------------------------------------------ 5) vreme i prostor
def load_agg(model):
    path = os.path.join(RES, f"predict_{model}_sve_agg.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["tacno"] = (df["true_label"] == df["pred_label"]) * df["count"]
    return df


def plot_time(models):
    aggs = {m: load_agg(m) for m in models}
    aggs = {m: a for m, a in aggs.items() if a is not None}
    if not aggs:
        return
    base = next(iter(aggs.values()))
    with_hour = base.dropna(subset=["hour"])
    vol = (with_hour.assign(vrsta=np.where(with_hour["true_label"] == "Normal", "Normal", "Napad"))
                    .groupby(["hour", "vrsta"])["count"].sum().unstack(fill_value=0))
    vol.index = vol.index.astype(int)
    all_hours = np.arange(24)
    vol = vol.reindex(all_hours, fill_value=0)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.2]})
    ax = axes[0]
    hours = vol.index.to_numpy()
    normal = vol.get("Normal", pd.Series(0, index=vol.index)).to_numpy()
    attack = vol.get("Napad", pd.Series(0, index=vol.index)).to_numpy()
    ax.bar(hours, normal, 0.8, color="#b9b8b2", label="Normal")
    ax.bar(hours, attack, 0.8, bottom=normal, color="#e34948", label="Napad")
    style(ax, "Broj paketa u testnom skupu po satu", ylabel="paketa")
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    ax = axes[1]
    for m, a in aggs.items():
        h = a.dropna(subset=["hour"]).groupby("hour")[["tacno", "count"]].sum()
        h.index = h.index.astype(int)
        h = h.reindex(all_hours)                     # sati bez podataka -> NaN -> prekid linije
        acc = h["tacno"] / h["count"]
        ax.plot(all_hours, acc, color=COLORS[m], linewidth=2, marker="o",
                markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=NAMES[m])
    ax.set_xticks(all_hours)
    style(ax, "Tacnost klasifikacije po satu (vremenski parametar; prazno = nema paketa)",
          xlabel="sat u danu", ylabel="accuracy")
    ax.legend(frameon=False, fontsize=9, loc="center", bbox_to_anchor=(0.3, 0.45))
    save(fig, "6_tacnost_po_satu.png")


def plot_zone(models):
    rows = []
    for m in models:
        a = load_agg(m)
        if a is None:
            continue
        for zona, g in a.groupby("net_zone"):
            napad = g[g["true_label"] != "Normal"]
            if m.startswith("binary"):
                detekt = napad.loc[napad["pred_label"] == "Attack", "count"].sum()
            else:
                detekt = napad.loc[napad["pred_label"] != "Normal", "count"].sum()
            rows.append({"model": m, "zona": zona, "paketa": g["count"].sum(),
                         "accuracy": g["tacno"].sum() / g["count"].sum(),
                         "detekcija_napada": detekt / napad["count"].sum()
                         if napad["count"].sum() else np.nan})
    if not rows:
        return
    df = pd.DataFrame(rows)
    zones = [z for z in ("lokalna", "spoljna", "nepoznata") if z in set(df["zona"])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, col, title in ((axes[0], "accuracy", "Tacnost po mreznoj zoni"),
                           (axes[1], "detekcija_napada", "Udeo prepoznatih napada po mreznoj zoni")):
        x = np.arange(len(zones))
        ms = list(dict.fromkeys(df["model"]))
        w = 0.8 / len(ms)
        for i, m in enumerate(ms):
            d = df[df["model"] == m].set_index("zona").reindex(zones)
            bars = ax.bar(x + (i - (len(ms) - 1) / 2) * w, d[col].fillna(0), w - 0.03,
                          color=COLORS[m], label=NAMES[m])
            for b, v in zip(bars, d[col]):
                if pd.notna(v):
                    ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                                textcoords="offset points", ha="center", fontsize=8, color=INK)
        n = df.drop_duplicates("zona").set_index("zona")["paketa"].reindex(zones)
        ax.set_xticks(x, [f"{z}\n({int(c):,} paketa)" for z, c in zip(zones, n)])
        ax.set_ylim(0, 1.1)
        style(ax, title, ylabel="udeo")
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  ncol=len(ms))
    save(fig, "7_po_mreznoj_zoni.png")


# ------------------------------------------------------------------ main
def main():
    os.makedirs(OUT, exist_ok=True)
    models = list(COLORS)
    train = {m: load_json(f"train_{m}.json") for m in models}
    test = {m: load_json(f"predict_{m}_sve.json") for m in models}
    print("Crtam grafike:")
    plot_metrics(train, test)
    plot_confusion(test)
    plot_per_class(test)
    plot_importances(train)
    plot_time(models)
    plot_zone(models)

    # zbirna tabela metrika (CSV) za prezentaciju
    rows = []
    for m in models:
        for faza, d in (("validacija", train.get(m)), ("test", test.get(m))):
            if d:
                rows.append({"model": m, "faza": faza, **d["metrics"]})
    pd.DataFrame(rows).to_csv(os.path.join(RES, "zbirne_metrike.csv"), index=False)
    print(f"  {os.path.join(RES, 'zbirne_metrike.csv')}")


if __name__ == "__main__":
    main()