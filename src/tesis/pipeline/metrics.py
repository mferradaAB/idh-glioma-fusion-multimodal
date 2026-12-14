"""Métricas de evaluación y pruebas estadísticas a nivel de paciente (OE4).

- classification_metrics: accuracy, accuracy balanceada, F1 macro y por clase,
  AUC, sensibilidad, especificidad y matriz de confusión.
- bootstrap_ci: intervalos de confianza al 95 % por bootstrap estratificado.
- delong_test: comparación pareada de dos AUC sobre los mismos pacientes
  (DeLong et al., 1988; implementación rápida de Sun y Xu, 2014).
- mcnemar_test: comparación pareada de aciertos/errores a un umbral fijo.
- holm: corrección de Holm para comparaciones múltiples.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)


def classification_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    f1_each = f1_score(y, yhat, labels=[0, 1], average=None, zero_division=0)
    return {
        "n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()), "threshold": float(thr),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "accuracy": float(accuracy_score(y, yhat)),
        "balanced_accuracy": float(balanced_accuracy_score(y, yhat)),
        "f1_macro": float(f1_score(y, yhat, average="macro", zero_division=0)),
        "f1_class0": float(f1_each[0]), "f1_class1": float(f1_each[1]),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),   # recall de la clase 1
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),   # recall de la clase 0
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def bootstrap_ci(y, p, thr: float = 0.5, n_boot: int = 2000, seed: int = 0,
                 keys=("auc", "accuracy", "balanced_accuracy", "f1_macro")) -> dict:
    """IC 95 % percentil, remuestreando pacientes dentro de cada clase."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        m = classification_metrics(y[idx], p[idx], thr)
        for k in keys:
            vals[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in vals.items()}


def youden_threshold(y, p) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    j = np.argmax(tpr - fpr)
    return float(min(thr[j], 1.0))


# ---------------------------------------------------------------- DeLong
def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def _delong_cov(y: np.ndarray, preds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """preds: (n_modelos, n_pacientes). Devuelve AUCs y su matriz de covarianza."""
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    k = preds.shape[0]
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.concatenate([pos, neg], axis=1)])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01).reshape(k, k) / m + np.cov(v10).reshape(k, k) / n
    return aucs, cov


def delong_test(y, p1, p2) -> dict:
    """H0: AUC(p1) = AUC(p2). Ambos modelos evaluados sobre los mismos pacientes."""
    y = np.asarray(y).astype(int)
    aucs, cov = _delong_cov(y, np.vstack([p1, p2]).astype(float))
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = aucs[0] - aucs[1]
    se = float(np.sqrt(var)) if var > 0 else 0.0
    z = diff / se if se > 0 else 0.0
    return {"auc_1": float(aucs[0]), "auc_2": float(aucs[1]), "diff": float(diff), "se": se,
            "z": float(z), "p_value": float(2 * stats.norm.sf(abs(z)))}


def delong_ci(y, p, alpha: float = 0.05) -> list[float]:
    aucs, cov = _delong_cov(np.asarray(y).astype(int), np.asarray(p, float)[None, :])
    se = np.sqrt(cov[0, 0])
    z = stats.norm.ppf(1 - alpha / 2)
    return [float(max(aucs[0] - z * se, 0)), float(min(aucs[0] + z * se, 1))]


# ---------------------------------------------------------------- McNemar / Holm
def mcnemar_test(y, p1, p2, thr: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    c1 = (np.asarray(p1) >= thr).astype(int) == y
    c2 = (np.asarray(p2) >= thr).astype(int) == y
    b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
    p = float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0   # versión exacta (pocos discordantes)
    return {"only_1_correct": b, "only_2_correct": c, "p_value": p}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for i, (k, pv) in enumerate(items):
        running = max(running, min(1.0, (m - i) * pv))
        out[k] = running
    return out
