"""Figures from results/metrics.json and the benchmark summary (no locations). PNG (300 dpi) + PDF.

    python -m ethcrop.figures
"""
import json

import matplotlib
import numpy as np

from ethcrop import ROOT, data_dir, load_config

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # validated categorical order (light surface)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
HEAD = {"logreg": "Logistic regression", "mlp": "MLP"}
SET = {"spatial": "Spatial CV\nall", "spatial_west_gojam": "Spatial CV\nWest Gojam",
       "spatial_west_arsi": "Spatial CV\nWest Arsi", "transfer_west_gojam": "Transfer\nWest Gojam",
       "transfer_west_arsi": "Transfer\nWest Arsi"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, name):
    d = ROOT / "results" / "figures"
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def class_by_year(cfg, M):
    S = json.loads(data_dir(cfg, "summary.json").read_text())["class_by_year"]   # {year: {class: n}}
    years = sorted(int(y) for y in S)
    lo, hi = cfg["features"]["years"]
    years = [y for y in years if lo <= y <= hi]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    bottom = np.zeros(len(years))
    for i, c in enumerate(M["classes"]):
        v = np.array([S[str(y)].get(c, 0) if str(y) in S else S[y].get(c, 0) for y in years], float)
        ax.bar(range(len(years)), v, bottom=bottom, width=0.6, color=SLOTS[i], edgecolor="white", linewidth=1,
               label=c.replace("_", " "))
        bottom += v
    for x, t in enumerate(bottom):
        ax.text(x, t + 40, f"{int(t):,}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(years)), years)
    ax.set_ylabel("Benchmark rows (plots and labels)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0, 1.12), fontsize=8)
    _save(fig, "fig1_plots_by_year_class")


ARM = {"E-AE": "AlphaEarth", "E-2b": "OlmoEarth", "E-both": "OlmoEarth + AlphaEarth"}


def _prim(M, s):
    return M["metrics"][s][M["primary_arm"]][M["primary_head"]]


def confusion(M):
    cm = _prim(M, "spatial")["confusion_matrix"]
    labels = [c.replace("_", " ") for c in cm["labels"]]
    A = np.array(cm["rows_true_cols_pred"], float)
    R = A / A.sum(1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(A)):
        for j in range(len(A)):
            ax.text(j, i, f"{R[i, j]:.2f}\n({int(A[i, j]):,})", ha="center", va="center", fontsize=7,
                    color="white" if R[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Reference (survey or expert)")
    ax.spines[:].set_visible(False)
    _save(fig, "fig2_confusion_spatial_cv")


def _panels(M, groups, ticks, value, ylabel, name, floor=None):
    """One panel per head; in each, one bar per arm for every group. value(arm, head, group) -> (v, ci or None)."""
    heads, arms = M["settings"]["heads"], list(M["arms"])
    fig, axes = plt.subplots(1, len(heads), figsize=(7.2, 3.1), sharey=True)
    w = 0.8 / len(arms)
    for ax, h in zip(np.atleast_1d(axes), heads):
        for k, a in enumerate(arms):
            for i, g in enumerate(groups):
                v, ci = value(a, h, g)
                x = i + (k - (len(arms) - 1) / 2) * w
                ax.bar(x, v, width=w * 0.92, color=SLOTS[k], label=ARM[a] if i == 0 else None)
                if ci:
                    ax.plot([x, x], ci, color=INK, linewidth=0.8)
        if floor:
            for i, g in enumerate(groups):
                f = floor(g)
                ax.plot([i - 0.42, i + 0.42], [f, f], color=INK2, linewidth=1, linestyle=(0, (3, 2)),
                        label="Majority-class floor" if i == 0 else None)
        ax.set_title(HEAD[h], fontsize=9, color=INK)
        ax.set_xticks(range(len(groups)), ticks, fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    np.atleast_1d(axes)[0].set_ylabel(ylabel)
    h_, l_ = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.06), fontsize=8)
    fig.tight_layout()
    _save(fig, name)


def per_class(M):
    cls = M["classes"]
    n = _prim(M, "spatial")["per_class"]
    _panels(M, cls, [f"{c.replace('_', ' ')}\nn={n[c]['support']:,}" for c in cls],
            lambda a, h, c: (M["metrics"]["spatial"][a][h]["per_class"][c]["f1"], None),
            "F1 (spatial CV, seed 0)", "fig3_per_class_f1")


def by_set(M):
    sets = [s for s in SET if s in M["metrics"]]
    _panels(M, sets, [f"{SET[s]}\nn={_prim(M, s)['n']:,}" for s in sets],
            lambda a, h, s: (M["metrics"][s][a][h]["macro_f1"], M["metrics"][s][a][h]["ci95"]),
            "Macro F1 (95% block-bootstrap CI)", "fig4_macro_f1_by_evaluation_set",
            floor=lambda s: M["floors"][s]["majority_macro_f1"])


def main():
    cfg = load_config()
    M = json.loads((ROOT / "results" / "metrics.json").read_text())
    class_by_year(cfg, M)
    confusion(M)
    per_class(M)
    by_set(M)


if __name__ == "__main__":
    main()
