"""Comparación estadística pareada entre modelos (preparado para OE4).

Recibe dos o más CSV de predicciones (patient_id, y, prob_mutant) sobre los
MISMOS pacientes y aplica DeLong (AUC) y McNemar (aciertos a umbral fijo) a
cada par, con corrección de Holm.

Ejemplo:
  python -m tesis.pipeline.compare \
      results/metrics/resnet50/baseline/oof_ucsf.csv \
      results/metrics/vgg16/baseline/oof_ucsf.csv
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import pandas as pd

from .metrics import delong_test, holm, mcnemar_test


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csvs", nargs="+")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--out", default=None, help="CSV de salida (opcional)")
    args = p.parse_args()

    preds = {}
    for f in args.csvs:
        name = "/".join(Path(f).parts[-3:-1]) + "/" + Path(f).stem
        preds[name] = pd.read_csv(f).set_index("patient_id").sort_index()
    ref = next(iter(preds.values()))
    for n, d in preds.items():
        if not d.index.equals(ref.index) or not (d["y"] == ref["y"]).all():
            raise ValueError(f"{n} no contiene exactamente los mismos pacientes/etiquetas que el primero")

    rows = []
    for a, b in itertools.combinations(preds, 2):
        y = ref["y"].to_numpy()
        dl = delong_test(y, preds[a]["prob_mutant"].to_numpy(), preds[b]["prob_mutant"].to_numpy())
        mc = mcnemar_test(y, preds[a]["prob_mutant"].to_numpy(), preds[b]["prob_mutant"].to_numpy(), args.threshold)
        rows.append({"modelo_1": a, "modelo_2": b, "auc_1": dl["auc_1"], "auc_2": dl["auc_2"],
                     "dif_auc": dl["diff"], "p_delong": dl["p_value"], "p_mcnemar": mc["p_value"]})
    df = pd.DataFrame(rows)
    if len(df) > 1:
        adj = holm(dict(zip(df.index.astype(str), df["p_delong"])))
        df["p_delong_holm"] = [adj[str(i)] for i in df.index]
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    if args.out:
        df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
