"""Paso 5 – Comparación estadística pareada entre modelos (OE4).

Dos usos:

1. Familia pre-especificada de OE4 (`run(cfg)` o sin argumentos en la línea de comandos):
   lee las predicciones de todos los modelos y compara, por pregunta de investigación,
   con DeLong (AUC) y McNemar (aciertos al umbral), corrigiendo con Holm dentro de cada
   evaluación (LOO y externa). Agrega la brecha de generalización (AUC LOO − AUC externa)
   y el Brier score como medida descriptiva de calibración. La familia está registrada
   en docs/decisiones.md.

2. Ad hoc: dos o más CSV de predicciones (patient_id, y, prob_mutant) sobre los MISMOS
   pacientes; compara cada par con corrección de Holm.

Ejemplos:
  python -m tesis.pipeline.compare
  python -m tesis.pipeline.compare \
      results/metrics/resnet50/baseline/oof_ucsf.csv \
      results/metrics/vgg16/baseline/oof_ucsf.csv

Salidas de la familia en results/metrics/comparisons/.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .common import LOG, load_config, out_dir, setup_logging
from .metrics import delong_test, holm, mcnemar_test

EVALS = ("LOO", "externa")


# ------------------------------------------------------------------ predicciones
def _cohort_names(cfg: dict) -> tuple[str, str]:
    roles = {c["role"]: name for name, c in cfg["cohorts"].items()}
    return roles["train"], roles["external"]


def model_names(cfg: dict) -> list[str]:
    names = ["clinical"]
    for bb in cfg["features"]["backbones"]:
        names += [f"{bb}/baseline"] + [f"{bb}/fusion_{m}" for m in cfg["fusion"]["methods"]]
    return names


def load_predictions(cfg: dict) -> dict[str, dict[str, pd.DataFrame]]:
    """{modelo: {"LOO": df, "externa": df}}, cada df indexado por patient_id y ordenado."""
    tr, ex = _cohort_names(cfg)
    root = Path(cfg["results_dir"])
    out = {}
    for name in model_names(cfg):
        files = {"LOO": root / name / f"oof_{tr}.csv", "externa": root / name / f"external_{ex}.csv"}
        missing = [str(f) for f in files.values() if not f.exists()]
        if missing:
            raise FileNotFoundError(f"faltan predicciones de {name}: {missing} (correr train_baseline / train_fusion)")
        out[name] = {ev: pd.read_csv(f).set_index("patient_id").sort_index() for ev, f in files.items()}
    return out


# ------------------------------------------------------------------ familia de OE4
def family(cfg: dict) -> list[tuple[str, str, str]]:
    """(pregunta, modelo 1, modelo 2). Ver docs/decisiones.md, sección OE4."""
    bbs, methods = cfg["features"]["backbones"], cfg["fusion"]["methods"]
    fam = [("P1 backbone", f"{a}/baseline", f"{b}/baseline") for a, b in itertools.combinations(bbs, 2)]
    fam += [("P2 imagen vs. clínico", f"{bb}/baseline", "clinical") for bb in bbs]
    fam += [("P3 fusión vs. clínico", f"{bb}/fusion_{m}", "clinical") for bb in bbs for m in methods]
    fam += [("P4 fusión vs. imagen", f"{bb}/fusion_{m}", f"{bb}/baseline") for bb in bbs for m in methods]
    fam += [("P5 entre fusiones", f"{bb}/fusion_{a}", f"{bb}/fusion_{b}")
            for bb in bbs for a, b in itertools.combinations(methods, 2)]
    return fam


def compare_pair(da: pd.DataFrame, db: pd.DataFrame, thr: float) -> dict:
    if not da.index.equals(db.index) or not (da["y"] == db["y"]).all():
        raise ValueError("los modelos no contienen exactamente los mismos pacientes/etiquetas")
    y = da["y"].to_numpy()
    dl = delong_test(y, da["prob_mutant"].to_numpy(), db["prob_mutant"].to_numpy())
    mc = mcnemar_test(y, da["prob_mutant"].to_numpy(), db["prob_mutant"].to_numpy(), thr)
    return {"auc_1": dl["auc_1"], "auc_2": dl["auc_2"], "dif_auc": dl["diff"],
            "dif_ic95_inf": dl["diff"] - 1.96 * dl["se"], "dif_ic95_sup": dl["diff"] + 1.96 * dl["se"], "z": dl["z"],
            "p_delong": dl["p_value"], "solo_1_acierta": mc["only_1_correct"],
            "solo_2_acierta": mc["only_2_correct"], "p_mcnemar": mc["p_value"]}


def _holm_column(df: pd.DataFrame, col: str) -> pd.Series:
    adj = holm(dict(zip(df.index.astype(str), df[col])))
    return pd.Series([adj[str(i)] for i in df.index], index=df.index)


def _auc_boot(y: np.ndarray, p: np.ndarray, n_boot: int, rng) -> np.ndarray:
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return np.array([roc_auc_score(y[i], p[i]) for i in
                     (np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot))])


def generalization_gap(preds: dict, n_boot: int, seed: int) -> pd.DataFrame:
    """AUC LOO − AUC externa con IC 95 % por bootstrap estratificado independiente en cada cohorte."""
    rows = []
    for name, by_ev in preds.items():
        rng = np.random.default_rng(seed)
        a = {ev: roc_auc_score(d["y"], d["prob_mutant"]) for ev, d in by_ev.items()}
        boots = {ev: _auc_boot(d["y"].to_numpy(), d["prob_mutant"].to_numpy(), n_boot, rng) for ev, d in by_ev.items()}
        gap = boots["LOO"] - boots["externa"]
        rows.append({"modelo": name, "auc_loo": a["LOO"], "auc_externa": a["externa"],
                     "brecha": a["LOO"] - a["externa"],
                     "brecha_ic95_inf": np.percentile(gap, 2.5), "brecha_ic95_sup": np.percentile(gap, 97.5)})
    return pd.DataFrame(rows)


def calibration(preds: dict) -> pd.DataFrame:
    """Brier score (menor es mejor) y probabilidad media por clase; solo descriptivo."""
    rows = []
    for name, by_ev in preds.items():
        for ev, d in by_ev.items():
            y, p = d["y"].to_numpy(), d["prob_mutant"].to_numpy()
            rows.append({"modelo": name, "evaluación": ev, "brier": float(np.mean((p - y) ** 2)),
                         "brier_referencia": float(np.mean((y.mean() - y) ** 2)),   # predecir siempre la prevalencia
                         "p_media_mutante": float(p[y == 1].mean()), "p_media_wildtype": float(p[y == 0].mean()),
                         "frac_extremas": float(np.mean((p < 0.01) | (p > 0.99)))})
    return pd.DataFrame(rows)


def run(cfg: dict) -> dict[str, pd.DataFrame]:
    """Familia pre-especificada de OE4 + brecha de generalización + calibración."""
    preds = load_predictions(cfg)
    thr = cfg["train"]["threshold"]
    rows = []
    for ev in EVALS:
        for q, a, b in family(cfg):
            rows.append({"evaluación": ev, "pregunta": q, "modelo_1": a, "modelo_2": b,
                         **compare_pair(preds[a][ev], preds[b][ev], thr)})
    comp = pd.DataFrame(rows)
    for ev, g in comp.groupby("evaluación"):
        comp.loc[g.index, "p_delong_holm"] = _holm_column(g, "p_delong")
        comp.loc[g.index, "p_mcnemar_holm"] = _holm_column(g, "p_mcnemar")
    out = {"comparaciones": comp,
           "brecha": generalization_gap(preds, cfg["evaluation"]["bootstrap"], cfg["seed"]),
           "calibracion": calibration(preds)}
    d = out_dir(cfg, "results", "comparisons")
    for k, df in out.items():
        df.to_csv(d / f"{k}.csv", index=False)
    LOG.info("OE4: %d comparaciones por evaluación; resultados en %s", len(family(cfg)), d)
    return out


# ------------------------------------------------------------------ uso ad hoc
def compare_files(csvs: list[str], thr: float) -> pd.DataFrame:
    preds = {}
    for f in csvs:
        name = "/".join(Path(f).parts[-3:-1]) + "/" + Path(f).stem
        preds[name] = pd.read_csv(f).set_index("patient_id").sort_index()
    rows = [{"modelo_1": a, "modelo_2": b, **compare_pair(preds[a], preds[b], thr)}
            for a, b in itertools.combinations(preds, 2)]
    df = pd.DataFrame(rows)
    if len(df) > 1:
        df["p_delong_holm"] = _holm_column(df, "p_delong")
    return df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csvs", nargs="*", help="sin argumentos: corre la familia pre-especificada de OE4")
    p.add_argument("--config", default="configs/pipeline.yaml")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--out", default=None, help="CSV de salida (opcional, solo uso ad hoc)")
    args = p.parse_args()
    setup_logging()
    pd.set_option("display.width", 200)
    if not args.csvs:
        out = run(load_config(args.config))
        print(out["comparaciones"].round(4).to_string(index=False))
        return
    if len(args.csvs) < 2:
        p.error("se necesitan al menos dos CSV")
    df = compare_files(args.csvs, args.threshold)
    print(df.round(4).to_string(index=False))
    if args.out:
        df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
