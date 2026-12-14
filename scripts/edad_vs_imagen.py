"""¿La imagen aporta algo más allá de la edad? (análisis EXPLORATORIO, post hoc, 10/11/2026)

Usa solo lo que ya está guardado (predicciones fuera de muestra del LOO y de la validación externa,
la descomposición del logit de OE5 y la edad del manifiesto). No entrena redes ni modifica nada.

Tres preguntas, para cada cohorte (LOO UCSF-PDGM y externa BraTS-TCGA-LGG):

  A. ¿Cuánto sigue cada modelo a la edad?
     Spearman entre la probabilidad del modelo y la edad (negativa = más joven, más "mutante").

  B. ¿El modelo de imagen solo "ve" la edad?
     Spearman entre la probabilidad del baseline de imagen y la edad DENTRO de cada clase
     (solo mutantes y solo wildtype). Si sigue habiendo correlación con la clase fija, la imagen
     capta algo asociado a la edad que no es el estado IDH (p. ej., envejecimiento cerebral).

  C. ¿La imagen agrega información una vez conocida la edad?
     Regresión logística IDH ~ edad  vs.  IDH ~ edad + puntaje de imagen, comparadas con la prueba de
     razón de verosimilitud (1 grado de libertad). Puntaje de imagen:
       - baseline:  logit de su probabilidad fuera de muestra;
       - fusiones:  el término de imagen del logit (descomposición de OE5, `logit_imagen`).
     Ojo: en *attention* el término de imagen ya está multiplicado por la compuerta, que depende
     de la edad, así que su correlación con la edad es en parte por construcción.
     Además se informa el AUC del puntaje de imagen dentro de cada mitad de edad (bajo / sobre la
     mediana de la cohorte), con IC 95 % por bootstrap estratificado.

Es una prueba de asociación sobre puntajes ya calculados fuera de muestra, no una nueva
estimación del rendimiento. Si se usa en la tesis, registrarlo en docs/decisiones.md como exploratorio.

Uso (desde la raíz del proyecto):
    uv run python scripts/edad_vs_imagen.py
Salida: results/tables/edad_vs_imagen_{A,B,C}.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr

from tesis.pipeline.common import load_config, out_dir
from tesis.pipeline.interpret import fast_auc
from tesis.pipeline.train_fusion import _cohort_names

EVALS = {"LOO": "oof_{tr}.csv", "externa": "external_{ex}.csv"}
SUFFIX = {"LOO": "loo", "externa": "externa"}


def logistic_loglik(X: np.ndarray, y: np.ndarray, iters: int = 100) -> tuple[float, np.ndarray]:
    """Regresión logística sin penalización por Newton-Raphson. Devuelve (log-verosimilitud, coeficientes)."""
    X = np.column_stack([np.ones(len(y)), X])
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        step = np.linalg.solve(X.T @ (X * W[:, None]) + 1e-9 * np.eye(X.shape[1]), X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    p = np.clip(1 / (1 + np.exp(-X @ b)), 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))), b


def boot_auc(y: np.ndarray, s: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    """AUC y su IC 95 % por bootstrap estratificado por clase."""
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(pos) < 3 or len(neg) < 3:
        return fast_auc(y, s) if len(pos) and len(neg) else float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    b = [fast_auc(y[i], s[i]) for i in
         (np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot))]
    return fast_auc(y, s), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/pipeline.yaml")
    cfg = load_config(ap.parse_args().config)
    tr, ex = _cohort_names(cfg)
    names = {"LOO": tr, "externa": ex}
    n_boot, seed = cfg["evaluation"]["bootstrap"], cfg["seed"]
    backbones = cfg["features"]["backbones"]
    models = ["clinical"] + [f"{bb}/{m}" for bb in backbones
                             for m in ["baseline"] + [f"fusion_{f}" for f in cfg["fusion"]["methods"]]]
    A, B, C = [], [], []
    for ev, pattern in EVALS.items():
        man = pd.read_csv(out_dir(cfg, "manifest") / f"manifest_{names[ev]}.csv").set_index("patient_id")
        fname = pattern.format(tr=tr, ex=ex)
        for model in models:
            d = pd.read_csv(out_dir(cfg, "results", *model.split("/")) / fname)
            d["age"] = man.loc[d["patient_id"], "age"].to_numpy(dtype=float)
            y = d["y"].to_numpy()
            rho = spearmanr(d["prob_mutant"], d["age"])[0]
            A.append({"evaluación": ev, "modelo": model, "n": len(d), "spearman_prob_edad": rho})
            if model.endswith("baseline"):
                for k, nombre in ((1, "mutantes"), (0, "wildtype")):
                    g = d[d["y"] == k]
                    r = spearmanr(g["prob_mutant"], g["age"])
                    B.append({"evaluación": ev, "modelo": model, "clase": nombre, "n": len(g),
                              "spearman_prob_edad": r[0], "p": r[1]})
            if model == "clinical":
                continue
            # puntaje de imagen: logit del baseline, o término de imagen de la fusión (OE5)
            if model.endswith("baseline"):
                p = d["prob_mutant"].clip(1e-4, 1 - 1e-4)
                score = np.log(p / (1 - p)).to_numpy()
                fuente = "logit de la probabilidad"
            else:
                pts = pd.read_csv(out_dir(cfg, "results", *model.split("/"), "interpret") / f"pacientes_{SUFFIX[ev]}.csv")
                score = pts.set_index("patient_id").loc[d["patient_id"], "logit_imagen"].to_numpy()
                fuente = "término de imagen (OE5)"
            z = lambda v: (v - v.mean()) / v.std()
            age_z, score_z = z(d["age"].to_numpy()), z(score)
            ll0, _ = logistic_loglik(age_z[:, None], y)
            ll1, b1 = logistic_loglik(np.column_stack([age_z, score_z]), y)
            lr = 2 * (ll1 - ll0)
            row = {"evaluación": ev, "modelo": model, "puntaje_imagen": fuente, "n": len(d),
                   "spearman_puntaje_edad": spearmanr(score, d["age"])[0],
                   "coef_edad_z": b1[1], "coef_imagen_z": b1[2],
                   "razón_verosimilitud": lr, "p_rv": float(chi2.sf(lr, 1)),
                   # con separación (casi) perfecta la logística no converge: coeficientes y p no sirven
                   "aviso": "separación perfecta: no interpretar C" if np.abs(b1[1:]).max() > 10 else ""}
            med = np.median(d["age"])
            for mitad, m in (("menor_mediana", d["age"].to_numpy() < med), ("mayor_igual_mediana", d["age"].to_numpy() >= med)):
                auc, lo, hi = boot_auc(y[m], score[m], n_boot, seed)
                row |= {f"auc_imagen_{mitad}": auc, f"ic95_inf_{mitad}": lo, f"ic95_sup_{mitad}": hi,
                        f"n_mut_{mitad}": int(y[m].sum()), f"n_wt_{mitad}": int((1 - y[m]).sum())}
            row["mediana_edad"] = med
            C.append(row)
    dest = out_dir(cfg, "results").parent / "tables"
    dest.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    for key, rows in (("A", A), ("B", B), ("C", C)):
        df = pd.DataFrame(rows)
        df.to_csv(dest / f"edad_vs_imagen_{key}.csv", index=False)
        print(f"\n=== {key} ===")
        print(df.round(3).to_string(index=False))
    print(f"\nTablas guardadas en {dest}")


if __name__ == "__main__":
    main()
