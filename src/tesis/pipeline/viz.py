"""Figuras para los notebooks del pipeline (cohortes, cortes preprocesados, resultados).

Convención de color fija en todas las figuras: IDH-mutante = azul, IDH-wildtype = naranja.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

CLASS_NAMES = {1: "IDH-mutante", 0: "IDH-wildtype"}
CLASS_COLORS = {1: "#2a78d6", 0: "#eb6834"}
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax, grid_axis: str | None = "y") -> None:
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(INK)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)


def _class_legend(fig) -> None:
    handles = [plt.Line2D([], [], marker="s", ls="", ms=9, color=CLASS_COLORS[k], label=CLASS_NAMES[k]) for k in (1, 0)]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=9,
               labelcolor=MUTED, bbox_to_anchor=(0.5, 1.0))


def plot_class_counts(manifests: dict[str, pd.DataFrame]):
    """Barras agrupadas: nº de pacientes por clase IDH en cada cohorte."""
    fig, ax = plt.subplots(figsize=(1.2 + 2.2 * len(manifests), 3.8))
    w = 0.38
    for i, (name, man) in enumerate(manifests.items()):
        for j, k in enumerate((1, 0)):
            n = int((man["label"] == k).sum())
            x = i + (j - 0.5) * (w + 0.03)
            ax.bar(x, n, width=w, color=CLASS_COLORS[k])
            ax.text(x, n, f" {n} ", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(len(manifests)), [f"{n}\n(n = {len(m)})" for n, m in manifests.items()])
    ax.set_ylabel("Pacientes")
    _style(ax)
    _class_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def plot_by_class(tables: dict[str, pd.DataFrame], column: str, ylabel: str, label_col: str = "label"):
    """Un panel por cohorte: cada punto es un paciente, separado por clase IDH; la raya es la mediana."""
    fig, axes = plt.subplots(1, len(tables), figsize=(3.4 * len(tables), 3.8), sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (name, df) in zip(axes[0], tables.items()):
        for x, k in enumerate((1, 0)):
            v = df.loc[df[label_col] == k, column].dropna().to_numpy()
            ax.scatter(x + rng.uniform(-0.16, 0.16, len(v)), v, s=22, color=CLASS_COLORS[k],
                       edgecolor=SURFACE, linewidth=0.8, alpha=0.9)
            if len(v):
                ax.hlines(np.median(v), x - 0.28, x + 0.28, color=INK, lw=1.5)
        ax.set_xticks([0, 1], [f"{CLASS_NAMES[k]}\n(n = {int((df[label_col] == k).sum())})" for k in (1, 0)])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(name, fontsize=10, loc="left")
        _style(ax)
    axes[0][0].set_ylabel(ylabel)
    fig.tight_layout()
    return fig


def plot_patient_slices(slices: np.ndarray, slice_index, channels: list[str], title: str, max_rows: int = 5):
    """Filas = cortes del paciente; columnas = cada canal en gris + la imagen de 3 canales que ve el backbone."""
    pick = np.linspace(0, len(slices) - 1, min(max_rows, len(slices))).round().astype(int)
    ncol = len(channels) + 1
    fig, axes = plt.subplots(len(pick), ncol, figsize=(2.1 * ncol, 2.1 * len(pick)), squeeze=False)
    for r, i in enumerate(pick):
        x = slices[i].astype(np.float32)
        for c, ch in enumerate(channels):
            axes[r][c].imshow(x[c], cmap="gray", vmin=0, vmax=1)
            if r == 0:
                axes[r][c].set_title(ch.upper(), fontsize=9, color=MUTED)
        axes[r][-1].imshow(np.moveaxis(x, 0, -1))
        if r == 0:
            axes[r][-1].set_title("entrada al backbone", fontsize=9, color=MUTED)
        axes[r][0].set_ylabel(f"corte {int(slice_index[i])}", fontsize=8, color=MUTED)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
    fig.suptitle(title, fontsize=10, color=INK)
    fig.set_facecolor(SURFACE)
    fig.tight_layout()
    return fig


def plot_roc_grid(preds: dict[str, dict[str, pd.DataFrame]], aucs: dict[str, dict[str, float]]):
    """Una curva ROC por panel: filas = backbone, columnas = evaluación (LOO, externa)."""
    evals = list(next(iter(preds.values())))
    fig, axes = plt.subplots(len(preds), len(evals), figsize=(3.3 * len(evals), 3.3 * len(preds)),
                             sharex=True, sharey=True, squeeze=False)
    for r, (bb, by_eval) in enumerate(preds.items()):
        for c, ev in enumerate(evals):
            ax, d = axes[r][c], by_eval[ev]
            fpr, tpr, _ = roc_curve(d["y"], d["prob_mutant"])
            ax.plot([0, 1], [0, 1], ls="--", color=GRID, lw=1)
            ax.plot(fpr, tpr, color=INK, lw=2)
            ax.text(0.97, 0.05, f"AUC = {aucs[bb][ev]:.3f}", ha="right", fontsize=9, color=INK, transform=ax.transAxes)
            ax.set_title(f"{bb} · {ev} (n = {len(d)})", fontsize=9, loc="left")
            ax.set_aspect("equal")
            _style(ax, grid_axis="both")
            if r == len(preds) - 1:
                ax.set_xlabel("1 − especificidad")
            if c == 0:
                ax.set_ylabel("Sensibilidad")
    fig.tight_layout()
    return fig


def plot_patient_probabilities(preds: dict[str, dict[str, pd.DataFrame]], threshold: float = 0.5):
    """Probabilidad predicha por paciente según su clase real; la línea es el umbral de decisión."""
    evals = list(next(iter(preds.values())))
    fig, axes = plt.subplots(len(preds), len(evals), figsize=(3.3 * len(evals), 3.0 * len(preds)),
                             sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    for r, (bb, by_eval) in enumerate(preds.items()):
        for c, ev in enumerate(evals):
            ax, d = axes[r][c], by_eval[ev]
            for x, k in enumerate((1, 0)):
                v = d.loc[d["y"] == k, "prob_mutant"].to_numpy()
                ax.scatter(x + rng.uniform(-0.2, 0.2, len(v)), v, s=22, color=CLASS_COLORS[k],
                           edgecolor=SURFACE, linewidth=0.8, alpha=0.9)
            ax.axhline(threshold, color=MUTED, lw=1, ls="--")
            ax.set_xticks([0, 1], [CLASS_NAMES[1], CLASS_NAMES[0]])
            ax.set_xlim(-0.6, 1.6)
            ax.set_ylim(-0.03, 1.03)
            ax.set_title(f"{bb} · {ev}", fontsize=9, loc="left")
            _style(ax)
            if c == 0:
                ax.set_ylabel("P(IDH-mutante)")
    fig.tight_layout()
    return fig


def plot_confusion_grid(results: dict[str, dict[str, dict]]):
    """Matrices de confusión a nivel de paciente: filas = backbone, columnas = evaluación."""
    evals = list(next(iter(results.values())))
    fig, axes = plt.subplots(len(results), len(evals), figsize=(3.0 * len(evals), 2.8 * len(results)), squeeze=False)
    for r, (bb, by_eval) in enumerate(results.items()):
        for c, ev in enumerate(evals):
            ax, cm = axes[r][c], by_eval[ev]["confusion_matrix"]
            m = np.array([[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]])       # filas: real mutante, real wildtype
            ax.imshow(m, cmap="Blues", vmin=0, vmax=max(m.sum(axis=1).max(), 1))
            for (i, j), n in np.ndenumerate(m):
                ax.text(j, i, str(n), ha="center", va="center", fontsize=12,
                        color="white" if n > 0.6 * m.sum(axis=1).max() else INK)
            ax.set_xticks([0, 1], ["mutante", "wildtype"])
            ax.set_yticks([0, 1], ["mutante", "wildtype"])
            ax.set_xlabel("Predicho")
            ax.set_ylabel("Real")
            ax.set_title(f"{bb} · {ev}", fontsize=9, loc="left")
            _style(ax, grid_axis=None)
    fig.tight_layout()
    return fig
