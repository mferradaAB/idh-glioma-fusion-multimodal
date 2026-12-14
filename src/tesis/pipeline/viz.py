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


# ------------------------------------------------------------------ OE4: comparaciones
EVAL_COLORS = {"LOO": "#3b3b3b", "externa": "#a3a29d"}
COND_LABELS = {"sin_imagen": "sin imagen", "sin_tabular": "sin tabular", "sin_t1c": "sin T1c",
               "sin_t2": "sin T2", "sin_flair": "sin FLAIR"}


def _eval_legend(fig) -> None:
    handles = [plt.Line2D([], [], marker="s", ls="", ms=9, color=c, label=ev) for ev, c in EVAL_COLORS.items()]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=9, labelcolor=MUTED,
               bbox_to_anchor=(0.5, 1.0))


def _short(name: str) -> str:
    return name.replace("fusion_single_level", "single-level").replace("fusion_attention", "attention") \
               .replace("clinical", "clínico").replace("/", " · ")


def plot_comparisons(comp: pd.DataFrame, alpha: float = 0.05):
    """Diferencia de AUC (modelo 1 − modelo 2) con IC 95 % de DeLong; relleno = significativa tras Holm."""
    evals = list(dict.fromkeys(comp["evaluación"]))
    labels = [f"{_short(a)}  −  {_short(b)}" for a, b in
              comp.loc[comp["evaluación"] == evals[0], ["modelo_1", "modelo_2"]].to_numpy()]
    fig, axes = plt.subplots(1, len(evals), figsize=(4.2 * len(evals) + 3.2, 0.36 * len(labels) + 1.2),
                             sharey=True, squeeze=False)
    for ax, ev in zip(axes[0], evals):
        g = comp[comp["evaluación"] == ev].reset_index(drop=True)
        y = np.arange(len(g))[::-1]
        ax.axvline(0, color=GRID, lw=1.2)
        ax.hlines(y, g["dif_ic95_inf"], g["dif_ic95_sup"], color=MUTED, lw=1.4)
        sig = g["p_delong_holm"] < alpha
        ax.scatter(g["dif_auc"][sig], y[sig], s=34, color=INK, zorder=3, label=f"p Holm < {alpha}")
        ax.scatter(g["dif_auc"][~sig], y[~sig], s=34, facecolor=SURFACE, edgecolor=INK, zorder=3, label="no significativa")
        if ax is axes[0][0]:
            ax.set_yticks(y, labels, fontsize=8)
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("Diferencia de AUC (IC 95 %)")
        ax.set_title(ev, fontsize=10, loc="left")
        _style(ax, grid_axis="x")
    axes[0][-1].legend(frameon=False, fontsize=8, loc="lower right", labelcolor=MUTED)
    fig.tight_layout()
    return fig


def plot_generalization_gap(gap: pd.DataFrame):
    """AUC LOO y AUC externa de cada modelo, unidos por una línea (la brecha de generalización)."""
    g = gap.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(g) + 1.2))
    y = np.arange(len(g))
    ax.hlines(y, g[["auc_loo", "auc_externa"]].min(1), g[["auc_loo", "auc_externa"]].max(1), color=GRID, lw=3)
    for ev, col in (("LOO", "auc_loo"), ("externa", "auc_externa")):
        ax.scatter(g[col], y, s=42, color=EVAL_COLORS[ev], zorder=3, label=ev)
    ax.axvline(0.5, color=GRID, lw=1, ls="--")
    ax.set_yticks(y, [_short(m) for m in g["modelo"]], fontsize=9)
    ax.set_xlabel("AUC")
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=MUTED)
    _style(ax, grid_axis="x")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ OE5: interpretabilidad
def plot_auc_drops(abl: pd.DataFrame):
    """Caída del AUC al quitar cada modalidad o secuencia (IC 95 % por bootstrap pareado), por modelo."""
    models = list(dict.fromkeys(abl["modelo"]))
    ncol = 3
    nrow = int(np.ceil(len(models) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 2.6 * nrow), sharex=True, squeeze=False)
    for ax, m in zip(axes.flat, models):
        g = abl[abl["modelo"] == m]
        conds = list(dict.fromkeys(g["condición"]))
        y = np.arange(len(conds))[::-1]
        for j, (ev, col) in enumerate(EVAL_COLORS.items()):
            h = g[g["evaluación"] == ev].set_index("condición").loc[conds]
            yy = y + (0.18 if j == 0 else -0.18)
            ax.barh(yy, h["caída_auc"], height=0.34, color=col, label=ev)
            ax.hlines(yy, h["ic95_inf"], h["ic95_sup"], color=INK, lw=1)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(y, [COND_LABELS.get(c, c) for c in conds], fontsize=8)
        ax.set_title(_short(m), fontsize=9, loc="left")
        _style(ax, grid_axis="x")
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Caída del AUC")
    _eval_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_permutation(perm: pd.DataFrame):
    """Importancia por permutación: caída media del AUC (± DE entre permutaciones) por variable y modelo."""
    models = list(dict.fromkeys(perm["modelo"]))
    fig, axes = plt.subplots(1, len(models), figsize=(2.9 * len(models) + 1.2, 3.2), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        g = perm[perm["modelo"] == m]
        vars_ = list(dict.fromkeys(g["variable"]))
        y = np.arange(len(vars_))[::-1]
        for j, (ev, col) in enumerate(EVAL_COLORS.items()):
            h = g[g["evaluación"] == ev].set_index("variable").loc[vars_]
            yy = y + (0.18 if j == 0 else -0.18)
            ax.barh(yy, h["caída_auc_media"], xerr=h["caída_auc_de"], height=0.34, color=col, label=ev,
                    error_kw={"ecolor": INK, "lw": 1})
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(y, vars_, fontsize=8)
        ax.set_title(_short(m), fontsize=9, loc="left")
        ax.set_xlabel("Caída del AUC")
        _style(ax, grid_axis="x")
    _eval_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def plot_cam_energy(patients: dict[str, pd.DataFrame], threshold: float = 0.5):
    """Por paciente: área del tumor vs. fracción de la energía de Grad-CAM dentro del tumor.
    Sobre la diagonal, el mapa se concentra en el tumor más de lo que se esperaría por su tamaño."""
    fig, axes = plt.subplots(1, len(patients), figsize=(3.1 * len(patients), 3.4), sharex=True, sharey=True,
                             squeeze=False)
    for ax, (name, df) in zip(axes[0], patients.items()):
        ok = (df["p_orig"] >= threshold).astype(int) == df["y"]
        lim = max(df["cam_area_tumor"].max(), df["cam_energia_tumor"].max()) * 1.05
        ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
        for k in (1, 0):
            for good, mk in ((True, "o"), (False, "x")):
                s = df[(df["y"] == k) & (ok == good)]
                ax.scatter(s["cam_area_tumor"], s["cam_energia_tumor"], s=20, marker=mk, color=CLASS_COLORS[k],
                           linewidth=1.2 if mk == "x" else 0.6, edgecolor=SURFACE if mk == "o" else None, alpha=0.9)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_title(_short(name), fontsize=9, loc="left")
        ax.set_xlabel("Área del tumor (fracción del corte)")
        _style(ax, grid_axis="both")
    axes[0][0].set_ylabel("Energía de Grad-CAM en el tumor")
    handles = [plt.Line2D([], [], marker="s", ls="", ms=8, color=CLASS_COLORS[k], label=CLASS_NAMES[k]) for k in (1, 0)]
    handles += [plt.Line2D([], [], marker="o", ls="", ms=6, color=MUTED, label="acierto"),
                plt.Line2D([], [], marker="x", ls="", ms=6, color=MUTED, label="error")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=8, labelcolor=MUTED,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def plot_gradcam_examples(examples: list[dict], channel: int = 2, channel_name: str = "FLAIR"):
    """Filas = pacientes (el corte con más tumor). Columnas: secuencia con el contorno del tumor y Grad-CAM."""
    fig, axes = plt.subplots(len(examples), 2, figsize=(4.6, 2.3 * len(examples)), squeeze=False)
    for r, ex in enumerate(examples):
        i = int(ex["mask"].reshape(len(ex["mask"]), -1).sum(1).argmax())
        img = ex["slices"][i, channel].astype(np.float32)
        H, W = img.shape
        cam = np.asarray(ex["cam"][i], dtype=np.float32)
        for c, ax in enumerate(axes[r]):
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            if c == 1:
                ax.imshow(cam, cmap="magma", alpha=0.5, vmin=0, vmax=1, interpolation="bilinear",
                          extent=(-0.5, W - 0.5, H - 0.5, -0.5))
            ax.contour(ex["mask"][i], levels=[0.5], colors=["#38c9a5"], linewidths=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[r][0].set_ylabel(ex["title"], fontsize=8, color=INK)
    axes[0][0].set_title(f"{channel_name} + tumor", fontsize=9, color=MUTED)
    axes[0][1].set_title("Grad-CAM", fontsize=9, color=MUTED)
    fig.set_facecolor(SURFACE)
    fig.tight_layout()
    return fig


def plot_gate_pc1(pc: pd.DataFrame, variable: str = "age", label: str = "Edad (años)"):
    """Primera componente de la compuerta del modelo attention vs. una variable clínica, por cohorte."""
    cohorts = list(dict.fromkeys(pc["cohorte"]))
    fig, axes = plt.subplots(1, len(cohorts), figsize=(3.4 * len(cohorts), 3.3), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], cohorts):
        g = pc[pc["cohorte"] == c]
        for k in (1, 0):
            s = g[g["y"] == k]
            ax.scatter(s[variable], s["pc1"], s=22, color=CLASS_COLORS[k], edgecolor=SURFACE, linewidth=0.6, alpha=0.9)
        ax.set_xlabel(label)
        ax.set_title(c, fontsize=10, loc="left")
        _style(ax, grid_axis="both")
    axes[0][0].set_ylabel("PC1 de la compuerta")
    _class_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


# ------------------------------------------------------------------ análisis exploratorios post hoc (notebook 09)
def plot_auc_diffs(df: pd.DataFrame, labels: list[str]):
    """Diferencia de AUC (modelo 1 − modelo 2) con IC 95 % de DeLong, un panel por evaluación.
    Relleno = el IC excluye 0 (sin corrección por multiplicidad: análisis exploratorio).
    `labels`: una etiqueta por fila de cada evaluación, en el mismo orden que el DataFrame."""
    evals = list(dict.fromkeys(df["evaluación"]))
    fig, axes = plt.subplots(1, len(evals), figsize=(4.2 * len(evals) + 3.4, 0.36 * len(labels) + 1.2),
                             sharey=True, squeeze=False)
    for ax, ev in zip(axes[0], evals):
        g = df[df["evaluación"] == ev].reset_index(drop=True)
        y = np.arange(len(g))[::-1]
        ax.axvline(0, color=GRID, lw=1.2)
        ax.hlines(y, g["dif_ic95_inf"], g["dif_ic95_sup"], color=MUTED, lw=1.4)
        clear = ((g["dif_ic95_inf"] > 0) | (g["dif_ic95_sup"] < 0)).to_numpy()
        ax.scatter(g["dif_auc"][clear], y[clear], s=34, color=INK, zorder=3, label="IC excluye 0")
        ax.scatter(g["dif_auc"][~clear], y[~clear], s=34, facecolor=SURFACE, edgecolor=INK, zorder=3, label="IC cruza 0")
        if ax is axes[0][0]:
            ax.set_yticks(y, labels, fontsize=8)
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("Diferencia de AUC (IC 95 %)")
        ax.set_title(ev, fontsize=10, loc="left")
        _style(ax, grid_axis="x")
    axes[0][-1].legend(frameon=False, fontsize=8, loc="lower right", labelcolor=MUTED)
    fig.tight_layout()
    return fig


def plot_prob_vs_age(preds: dict[str, dict[str, pd.DataFrame]], threshold: float = 0.5):
    """P(IDH-mutante) de cada paciente según su edad, coloreado por clase real (filas = modelo,
    columnas = evaluación). Cada df necesita las columnas y, prob_mutant y edad. Si dentro de un
    mismo color los puntos bajan con la edad, el modelo usa información asociada a la edad."""
    evals = list(next(iter(preds.values())))
    fig, axes = plt.subplots(len(preds), len(evals), figsize=(3.6 * len(evals), 2.9 * len(preds)),
                             sharex=True, sharey=True, squeeze=False)
    for r, (name, by_eval) in enumerate(preds.items()):
        for c, ev in enumerate(evals):
            ax, d = axes[r][c], by_eval[ev]
            for k in (1, 0):
                s = d[d["y"] == k]
                ax.scatter(s["edad"], s["prob_mutant"], s=20, color=CLASS_COLORS[k], edgecolor=SURFACE,
                           linewidth=0.7, alpha=0.9)
            ax.axhline(threshold, color=MUTED, lw=1, ls="--")
            ax.set_ylim(-0.03, 1.03)
            ax.set_title(f"{name} · {ev}", fontsize=9, loc="left")
            _style(ax, grid_axis="both")
            if r == len(preds) - 1:
                ax.set_xlabel("Edad (años)")
            if c == 0:
                ax.set_ylabel("P(IDH-mutante)")
    _class_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig
