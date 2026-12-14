"""Paso 4b – Modelos multimodales: imagen + variables clínicas y descriptores (OE3).

Tres modelos, evaluados con el MISMO protocolo que el baseline (LOO a nivel de
paciente sobre la cohorte de entrenamiento + validación externa):

  clinical      regresión logística solo con las variables tabulares. Es la
                referencia para saber si la imagen aporta algo más allá de lo clínico.
  single_level  fusión intermedia de un nivel: la imagen (features del backbone
                congelado) y las variables tabulares pasan por ramas separadas;
                sus representaciones se concatenan una vez y una capa lineal decide.
  attention     fusión intermedia basada en atención: la rama clínica genera un peso
                en (0, 1) para cada componente de la representación de imagen
                (atención por canal guiada por lo clínico) antes de concatenar.

La rama de imagen es idéntica a la capa oculta del baseline y el entrenamiento usa
los mismos hiperparámetros (`train` en el config), así que la única diferencia con
el baseline es la información tabular. Las variables tabulares son por paciente y
se repiten en cada uno de sus cortes; se estandarizan dentro de cada fold con los
pacientes de entrenamiento. Probabilidad del paciente = promedio de sus cortes.

Salidas en results/metrics/<backbone>/fusion_<método>/ y results/metrics/clinical/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

from .common import LOG, base_parser, get_device, load_config, out_dir, set_seed, setup_logging
from .metrics import classification_metrics, youden_threshold
from .train_baseline import fmt, load_cohort, plot_roc, report, sample_weights

# Variables tabulares disponibles: nombre → función sobre la tabla manifiesto + descriptores.
# Los volúmenes van en log(1 + cm³) porque son muy asimétricos.
TABULAR = {
    "age": lambda d: d["age"].astype(float),
    "sex_male": lambda d: (d["sex"] == "M").astype(float),
    "wt_volume_log": lambda d: np.log1p(d["wt_volume_cm3"]),
    "et_volume_log": lambda d: np.log1p(d["et_volume_cm3"]),
    "et_fraction_wt": lambda d: d["et_fraction_wt"].astype(float),
    "et_fraction_tc": lambda d: d["et_fraction_tc"].astype(float),
    "et_present": lambda d: d["et_present"].astype(float),
}


# ------------------------------------------------------------------ datos
def load_tabular(cfg: dict, cohort: str, pids: list[str]) -> np.ndarray:
    """Matriz (n_pacientes, n_variables) en el orden de `pids`."""
    man = pd.read_csv(out_dir(cfg, "manifest") / f"manifest_{cohort}.csv").set_index("patient_id")
    desc = pd.read_csv(out_dir(cfg, "descriptors") / f"descriptors_{cohort}.csv").set_index("patient_id")
    missing = set(pids) - set(desc.index)
    if missing:
        raise ValueError(f"[{cohort}] pacientes sin descriptores: {sorted(missing)[:5]}")
    d = man.loc[pids, ["age", "sex"]].join(desc.loc[pids])
    X = np.column_stack([TABULAR[v](d).to_numpy() for v in cfg["fusion"]["tabular"]]).astype(np.float32)
    if np.isnan(X).any():
        raise ValueError(f"[{cohort}] hay valores faltantes en las variables tabulares")
    return X


def load_multimodal(cfg: dict, backbone: str, cohort: str) -> dict:
    d = load_cohort(cfg, backbone, cohort)
    d["tab_patient"] = load_tabular(cfg, cohort, d["pids"])
    pos = {pid: i for i, pid in enumerate(d["pids"])}
    d["tab"] = d["tab_patient"][[pos[p] for p in d["patient"]]]          # (N_cortes, T): repetida por corte
    return d


# ------------------------------------------------------------------ modelo
class FusionNet(nn.Module):
    """Fusión intermedia de imagen (por corte) y variables tabulares (por paciente)."""

    def __init__(self, d_img: int, d_tab: int, t: dict, f: dict, method: str):
        super().__init__()
        h, k = t["hidden_dim"], f["tab_hidden"]
        self.img = nn.Sequential(nn.Linear(d_img, h), nn.ReLU(), nn.Dropout(t["dropout"]))   # = capa oculta del baseline
        self.tab = nn.Sequential(nn.Linear(d_tab, k), nn.ReLU())
        self.gate = nn.Linear(k, h) if method == "attention" else None
        self.out = nn.Linear(h + k, 1)

    def forward(self, x_img: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        h_img, h_tab = self.img(x_img), self.tab(x_tab)
        if self.gate is not None:
            h_img = h_img * torch.sigmoid(self.gate(h_tab))      # pesos por canal guiados por lo clínico
        return self.out(torch.cat([h_img, h_tab], dim=1)).squeeze(1)


def _standardizer(x: np.ndarray):
    return x.mean(0), x.std(0) + 1e-6


def train_fusion(clean, aug, tab, tab_patient, y, w, t: dict, f: dict, method: str, seed: int, device):
    """Igual que train_baseline.train_head, con la rama tabular. La estandarización tabular se
    ajusta por PACIENTE (no por corte) para que todos pesen lo mismo."""
    set_seed(seed)
    mu, sd = _standardizer(clean)
    tmu, tsd = _standardizer(tab_patient)
    views = np.concatenate([clean[:, None], aug.astype(np.float32)], axis=1)   # (N, 1+A, D)
    V = torch.from_numpy((views - mu) / sd).float().to(device)
    T = torch.from_numpy((tab - tmu) / tsd).float().to(device)
    Y = torch.from_numpy(y).float().to(device)
    W = torch.from_numpy(w).float().to(device)
    model = FusionNet(V.shape[-1], T.shape[-1], t, f, method).to(device)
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
            loss = (loss_fn(model(X[b], T[b]), Y[b]) * W[b]).mean()
            loss.backward()
            opt.step()
    model.eval()
    return model, (mu, sd, tmu, tsd)


@torch.no_grad()
def predict_fusion(models, clean, tab, patient, pids, device) -> np.ndarray:
    probs = []
    for model, (mu, sd, tmu, tsd) in models:
        x = torch.from_numpy((clean - mu) / sd).float().to(device)
        z = torch.from_numpy((tab - tmu) / tsd).float().to(device)
        probs.append(torch.sigmoid(model(x, z)).cpu().numpy())
    s = pd.Series(np.mean(probs, axis=0), index=patient).groupby(level=0).mean()
    return s.loc[pids].to_numpy()


def fit_fusion(d: dict, train_pids: list[str], cfg: dict, method: str, base_seed: int, device):
    t, f = cfg["train"], cfg["fusion"]
    mask = np.isin(d["patient"], train_pids)
    y, pat = d["y_slice"][mask], d["patient"][mask]
    tab_p = d["tab_patient"][np.isin(d["pids"], train_pids)]
    w = sample_weights(pat, y, t)
    return [train_fusion(d["clean"][mask], d["aug"][mask], d["tab"][mask], tab_p, y, w, t, f, method,
                         base_seed + s, device) for s in range(t["n_seeds"])]


# ------------------------------------------------------------------ modelo solo clínico
def fit_clinical(X: np.ndarray, y: np.ndarray, cfg: dict):
    mu, sd = _standardizer(X)
    lr = LogisticRegression(C=cfg["fusion"]["clinical_C"], class_weight="balanced", max_iter=1000)
    lr.fit((X - mu) / sd, y)
    return lr, mu, sd


def predict_clinical(m, X: np.ndarray) -> np.ndarray:
    lr, mu, sd = m
    return lr.predict_proba((X - mu) / sd)[:, 1]


# ------------------------------------------------------------------ evaluación común
def _evaluate(cfg: dict, name: str, rdir, tr_name: str, tr: dict, oof: np.ndarray,
              ex_name: str | None, ex: dict | None, p_ex: np.ndarray | None, extra: dict) -> dict:
    """Guarda predicciones, métricas con IC y curva ROC con el mismo formato que el baseline."""
    t, ev = cfg["train"], cfg["evaluation"]
    pd.DataFrame({"patient_id": tr["pids"], "y": tr["y_patient"], "prob_mutant": oof}) \
        .to_csv(rdir / f"oof_{tr_name}.csv", index=False)
    results = {"model": name, "train_cohort": tr_name, "tabular": cfg["fusion"]["tabular"], **extra,
               "loo": report(tr["y_patient"], oof, t["threshold"], ev["bootstrap"], cfg["seed"])}
    curves = {f"LOO {tr_name}": (tr["y_patient"], oof, results["loo"]["auc"])}
    if ex_name:
        pd.DataFrame({"patient_id": ex["pids"], "y": ex["y_patient"], "prob_mutant": p_ex}) \
            .to_csv(rdir / f"external_{ex_name}.csv", index=False)
        thr_loo = youden_threshold(tr["y_patient"], oof)   # umbral elegido SOLO con datos de entrenamiento
        results["external"] = report(ex["y_patient"], p_ex, t["threshold"], ev["bootstrap"], cfg["seed"])
        results["external_at_loo_youden_threshold"] = classification_metrics(ex["y_patient"], p_ex, thr_loo)
        curves[f"Externa {ex_name}"] = (ex["y_patient"], p_ex, results["external"]["auc"])
    with open(rdir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    plot_roc(curves, rdir / "roc.png")
    return results


def _cohort_names(cfg: dict) -> tuple[str, str | None]:
    roles = {c["role"]: name for name, c in cfg["cohorts"].items()}
    return roles["train"], roles.get("external")


def run_clinical(cfg: dict) -> dict:
    """Modelo solo clínico. No depende del backbone: usa los pacientes del manifiesto."""
    tr_name, ex_name = _cohort_names(cfg)

    def cohort(name):
        man = pd.read_csv(out_dir(cfg, "manifest") / f"manifest_{name}.csv")
        pids = man["patient_id"].tolist()
        return {"pids": pids, "y_patient": man["label"].to_numpy().astype(int), "X": load_tabular(cfg, name, pids)}

    tr = cohort(tr_name)
    oof = np.zeros(len(tr["pids"]))
    for i in range(len(tr["pids"])):
        keep = np.arange(len(tr["pids"])) != i
        oof[i] = predict_clinical(fit_clinical(tr["X"][keep], tr["y_patient"][keep], cfg), tr["X"][[i]])[0]
    ex, p_ex, extra = None, None, {}
    final = fit_clinical(tr["X"], tr["y_patient"], cfg)
    # coeficientes del modelo final (variables estandarizadas): interpretables como importancia relativa
    extra["coef_standardized"] = dict(zip(cfg["fusion"]["tabular"], final[0].coef_[0].round(4).tolist()))
    if ex_name:
        ex = cohort(ex_name)
        p_ex = predict_clinical(final, ex["X"])
    return _evaluate(cfg, "clinical", out_dir(cfg, "results", "clinical"), tr_name, tr, oof, ex_name, ex, p_ex, extra)


def run(cfg: dict, backbone: str, method: str) -> dict:
    """Fusión `method` para un backbone: LOO + validación externa."""
    device = get_device(cfg)
    tr_name, ex_name = _cohort_names(cfg)
    tr = load_multimodal(cfg, backbone, tr_name)
    LOG.info("[%s/%s] %s: %d pacientes, %d cortes, %d variables tabulares",
             backbone, method, tr_name, len(tr["pids"]), len(tr["patient"]), tr["tab"].shape[1])
    t0 = time.time()
    oof = np.zeros(len(tr["pids"]))
    for i, pid in enumerate(tr["pids"]):
        train_pids = tr["pids"][:i] + tr["pids"][i + 1:]
        models = fit_fusion(tr, train_pids, cfg, method, cfg["seed"] + 1000 * i, device)
        test = tr["patient"] == pid
        oof[i] = predict_fusion(models, tr["clean"][test], tr["tab"][test], tr["patient"][test], [pid], device)[0]
        if (i + 1) % 10 == 0 or i + 1 == len(tr["pids"]):
            LOG.info("[%s/%s] LOO %d/%d (%.0f s)", backbone, method, i + 1, len(tr["pids"]), time.time() - t0)
    ex, p_ex = None, None
    if ex_name:
        ex = load_multimodal(cfg, backbone, ex_name)
        final = fit_fusion(tr, tr["pids"], cfg, method, cfg["seed"], device)
        p_ex = predict_fusion(final, ex["clean"], ex["tab"], ex["patient"], ex["pids"], device)
    extra = {"backbone": backbone, "fusion": method, "train_config": cfg["train"],
             "tab_hidden": cfg["fusion"]["tab_hidden"], "pretrained": cfg["features"]["pretrained"]}
    rdir = out_dir(cfg, "results", backbone, f"fusion_{method}")
    return _evaluate(cfg, f"fusion_{method}", rdir, tr_name, tr, oof, ex_name, ex, p_ex, extra)


def run_all(cfg: dict, backbones: list[str] | None = None, methods: list[str] | None = None) -> dict:
    """Modelo clínico + cada fusión para cada backbone. Guarda summary_fusion.csv, que incluye
    también el baseline ya calculado para tener todo en una tabla. Devuelve {modelo: resultados}."""
    out = {"clinical": run_clinical(cfg)}
    LOG.info("[clínico] LOO     → %s", fmt(out["clinical"]["loo"]))
    for bb in (backbones or cfg["features"]["backbones"]):
        for m in (methods or cfg["fusion"]["methods"]):
            r = out[f"{bb}/fusion_{m}"] = run(cfg, bb, m)
            LOG.info("[%s/%s] LOO     → %s", bb, m, fmt(r["loo"]))
            if "external" in r:
                LOG.info("[%s/%s] Externa → %s", bb, m, fmt(r["external"]))
        base = Path(cfg["results_dir"]) / bb / "baseline" / "metrics.json"   # sin out_dir: no crear carpetas vacías
        if base.exists():
            out[f"{bb}/baseline"] = json.load(open(base, encoding="utf-8"))
    keys = ("auc", "f1_macro", "accuracy", "balanced_accuracy", "sensitivity", "specificity")
    rows = [{"modelo": name, "eval": ev, **{k: r[key][k] for k in keys}}
            for name, r in out.items() for ev, key in (("LOO", "loo"), ("externa", "external")) if key in r]
    pd.DataFrame(rows).to_csv(out_dir(cfg, "results") / "summary_fusion.csv", index=False)
    return out


def main() -> None:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--backbone", default=None)
    p.add_argument("--method", default=None, choices=["single_level", "attention"])
    args = p.parse_args()
    setup_logging()
    run_all(load_config(args.config), [args.backbone] if args.backbone else None,
            [args.method] if args.method else None)


if __name__ == "__main__":
    main()
