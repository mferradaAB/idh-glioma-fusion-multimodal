"""Paso 4 – Modelo baseline unimodal (solo imagen) para el estado IDH (OE2).

Esquema de evaluación (a nivel de PACIENTE, nunca de corte):
  - Validación cruzada leave-one-out sobre la cohorte de entrenamiento: en cada
    fold se deja fuera un paciente completo (todos sus cortes), se entrena la
    cabeza con el resto y se predice el paciente excluido.
  - Validación externa: se entrena con TODA la cohorte de entrenamiento y se
    predice la cohorte externa, que no participa en ninguna decisión.

Todo lo que se "aprende" de los datos (estandarización de características,
pesos de clase) se calcula dentro de cada fold, solo con los pacientes de
entrenamiento, para evitar fuga de información.

Probabilidad del paciente = promedio de las probabilidades de sus cortes
(y de los n_seeds modelos entrenados con distinta semilla).

Salidas en results/metrics/<backbone>/baseline/.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .common import LOG, base_parser, get_device, load_config, out_dir, set_seed, setup_logging
from .metrics import bootstrap_ci, classification_metrics, delong_ci, youden_threshold


# ------------------------------------------------------------------ datos
def load_cohort(cfg: dict, backbone: str, cohort: str) -> dict:
    f = np.load(out_dir(cfg, "features", backbone) / f"{cohort}.npz")
    man = pd.read_csv(out_dir(cfg, "manifest") / f"manifest_{cohort}.csv").set_index("patient_id")
    patient = f["patient"].astype(str)
    unknown = set(patient) - set(man.index)
    if unknown:
        raise ValueError(f"[{cohort}] pacientes en features que no están en el manifiesto: {sorted(unknown)[:5]}")
    pids = list(dict.fromkeys(patient))                      # orden de aparición
    return {"clean": f["clean"], "aug": f["aug"], "patient": patient, "pids": pids,
            "y_patient": man.loc[pids, "label"].to_numpy().astype(int),
            "y_slice": man.loc[patient, "label"].to_numpy().astype(int)}


# ------------------------------------------------------------------ modelo
def make_head(dim: int, t: dict) -> nn.Module:
    if t["head"] == "linear":
        return nn.Sequential(nn.Dropout(t["dropout"]), nn.Linear(dim, 1))
    return nn.Sequential(nn.Linear(dim, t["hidden_dim"]), nn.ReLU(), nn.Dropout(t["dropout"]),
                         nn.Linear(t["hidden_dim"], 1))


def sample_weights(patient: np.ndarray, y: np.ndarray, t: dict) -> np.ndarray:
    w = np.ones(len(y), dtype=np.float32)
    if t["patient_balanced"]:
        _, inv, counts = np.unique(patient, return_inverse=True, return_counts=True)
        w /= counts[inv]
    if t["class_weighting"]:
        # pesos de clase calculados por PACIENTE (no por corte)
        pts = pd.Series(y, index=patient).groupby(level=0).first()
        n, n1 = len(pts), int(pts.sum())
        cw = {0: n / (2 * (n - n1)), 1: n / (2 * n1)}
        w *= np.where(y == 1, cw[1], cw[0])
    return w / w.mean()


def train_head(clean, aug, y, w, t: dict, seed: int, device):
    """Entrena una cabeza. Cada época toma, por corte, una vista al azar (limpia o aumentada)."""
    set_seed(seed)
    mu, sd = clean.mean(0), clean.std(0) + 1e-6             # estandarización ajustada SOLO en entrenamiento
    views = np.concatenate([clean[:, None], aug.astype(np.float32)], axis=1)   # (N, 1+A, D)
    V = torch.from_numpy((views - mu) / sd).float().to(device)
    Y = torch.from_numpy(y).float().to(device)
    W = torch.from_numpy(w).float().to(device)
    model = make_head(V.shape[-1], t).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    g = torch.Generator(device="cpu").manual_seed(seed)
    N = len(Y)
    for _ in range(t["epochs"]):
        model.train()
        pick = torch.randint(0, V.shape[1], (N,), generator=g).to(device)
        X = V[torch.arange(N, device=device), pick]
        for b in torch.randperm(N, generator=g).to(device).split(t["batch_size"]):
            opt.zero_grad()
            loss = (loss_fn(model(X[b]).squeeze(1), Y[b]) * W[b]).mean()
            loss.backward()
            opt.step()
    model.eval()
    return model, mu, sd


@torch.no_grad()
def predict_patients(models, clean, patient, pids, device) -> np.ndarray:
    probs = []
    for model, mu, sd in models:
        x = torch.from_numpy((clean - mu) / sd).float().to(device)
        probs.append(torch.sigmoid(model(x).squeeze(1)).cpu().numpy())
    p_slice = np.mean(probs, axis=0)
    s = pd.Series(p_slice, index=patient).groupby(level=0).mean()
    return s.loc[pids].to_numpy()


def fit_ensemble(d: dict, mask: np.ndarray, t: dict, base_seed: int, device):
    y, pat = d["y_slice"][mask], d["patient"][mask]
    w = sample_weights(pat, y, t)
    return [train_head(d["clean"][mask], d["aug"][mask], y, w, t, base_seed + s, device)
            for s in range(t["n_seeds"])]


# ------------------------------------------------------------------ evaluación
def report(y, p, thr, n_boot, seed) -> dict:
    m = classification_metrics(y, p, thr)
    m["ci95_bootstrap"] = bootstrap_ci(y, p, thr, n_boot, seed)
    m["ci95_auc_delong"] = delong_ci(y, p)
    return m


def plot_roc(curves: dict, path) -> None:
    # Figure directo, sin pyplot: no cambia el backend global (en un notebook, cambiarlo a Agg oculta las figuras)
    from matplotlib.figure import Figure
    from sklearn.metrics import roc_curve
    fig = Figure(figsize=(4.5, 4.5))
    ax = fig.subplots()
    for label, (y, p, auc) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, lw=2, label=f"{label} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    ax.set_xlabel("1 − especificidad")
    ax.set_ylabel("Sensibilidad")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def run(cfg: dict, backbone: str) -> dict:
    t, ev = cfg["train"], cfg["evaluation"]
    device = get_device(cfg)
    roles = {c["role"]: name for name, c in cfg["cohorts"].items()}
    tr_name, ex_name = roles["train"], roles.get("external")
    tr = load_cohort(cfg, backbone, tr_name)
    rdir = out_dir(cfg, "results", backbone, "baseline")
    LOG.info("[%s] %s: %d pacientes (%d IDH-mut / %d IDH-wt), %d cortes",
             backbone, tr_name, len(tr["pids"]), tr["y_patient"].sum(),
             (1 - tr["y_patient"]).sum(), len(tr["patient"]))

    # --- leave-one-out a nivel de paciente
    t0 = time.time()
    oof = np.zeros(len(tr["pids"]))
    for i, pid in enumerate(tr["pids"]):
        test = tr["patient"] == pid
        models = fit_ensemble(tr, ~test, t, cfg["seed"] + 1000 * i, device)
        oof[i] = predict_patients(models, tr["clean"][test], tr["patient"][test], [pid], device)[0]
        if (i + 1) % 10 == 0 or i + 1 == len(tr["pids"]):
            LOG.info("[%s] LOO %d/%d (%.0f s)", backbone, i + 1, len(tr["pids"]), time.time() - t0)
    pd.DataFrame({"patient_id": tr["pids"], "y": tr["y_patient"], "prob_mutant": oof}) \
        .to_csv(rdir / f"oof_{tr_name}.csv", index=False)

    results = {"backbone": backbone, "model": "baseline_unimodal", "train_cohort": tr_name,
               "loo": report(tr["y_patient"], oof, t["threshold"], ev["bootstrap"], cfg["seed"])}
    curves = {f"LOO {tr_name}": (tr["y_patient"], oof, results["loo"]["auc"])}

    # --- validación externa
    if ex_name:
        ex = load_cohort(cfg, backbone, ex_name)
        final = fit_ensemble(tr, np.ones(len(tr["patient"]), bool), t, cfg["seed"], device)
        p_ex = predict_patients(final, ex["clean"], ex["patient"], ex["pids"], device)
        pd.DataFrame({"patient_id": ex["pids"], "y": ex["y_patient"], "prob_mutant": p_ex}) \
            .to_csv(rdir / f"external_{ex_name}.csv", index=False)
        thr_loo = youden_threshold(tr["y_patient"], oof)   # umbral elegido SOLO con datos de entrenamiento
        results["external"] = report(ex["y_patient"], p_ex, t["threshold"], ev["bootstrap"], cfg["seed"])
        results["external_at_loo_youden_threshold"] = classification_metrics(ex["y_patient"], p_ex, thr_loo)
        curves[f"Externa {ex_name}"] = (ex["y_patient"], p_ex, results["external"]["auc"])

    results["train_config"] = t
    results["pretrained"] = cfg["features"]["pretrained"]
    with open(rdir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    plot_roc(curves, rdir / "roc.png")
    return results


def fmt(m: dict) -> str:
    ci = m["ci95_bootstrap"]
    return (f"AUC {m['auc']:.3f} [{ci['auc'][0]:.3f}–{ci['auc'][1]:.3f}] | "
            f"F1-macro {m['f1_macro']:.3f} [{ci['f1_macro'][0]:.3f}–{ci['f1_macro'][1]:.3f}] | "
            f"Acc {m['accuracy']:.3f} | Acc bal. {m['balanced_accuracy']:.3f}")


def run_all(cfg: dict, backbones: list[str] | None = None) -> dict[str, dict]:
    """Corre el baseline para cada backbone y guarda el resumen. Devuelve {backbone: resultados}."""
    rows, out = [], {}
    for bb in (backbones or cfg["features"]["backbones"]):
        r = out[bb] = run(cfg, bb)
        LOG.info("[%s] LOO      → %s", bb, fmt(r["loo"]))
        rows.append({"backbone": bb, "eval": "LOO", **{k: r["loo"][k] for k in ("auc", "f1_macro", "accuracy", "balanced_accuracy")}})
        if "external" in r:
            LOG.info("[%s] Externa  → %s", bb, fmt(r["external"]))
            rows.append({"backbone": bb, "eval": "externa", **{k: r["external"][k] for k in ("auc", "f1_macro", "accuracy", "balanced_accuracy")}})
    pd.DataFrame(rows).to_csv(out_dir(cfg, "results") / "summary_baseline.csv", index=False)
    return out


def main() -> None:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--backbone", default=None)
    args = p.parse_args()
    setup_logging()
    run_all(load_config(args.config), [args.backbone] if args.backbone else None)


if __name__ == "__main__":
    main()
