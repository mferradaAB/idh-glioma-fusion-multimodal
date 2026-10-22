"""Genera cohortes SINTÉTICAS con la misma estructura de archivos que UCSF-PDGM y
BraTS-TCGA-LGG, para probar el pipeline de punta a punta sin datos reales.

NO son datos médicos: el "tumor" IDH-wildtype se simula con realce en anillo en
T1c y el IDH-mutante sin realce, solo para que exista una señal aprendible.

Uso:  python tests/make_synthetic.py --out synthetic_data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

SHAPE = (80, 80, 48)


def volumes(rng, wildtype: bool):
    X, Y, Z = np.meshgrid(*[np.arange(s) for s in SHAPE], indexing="ij")
    brain = ((X - 40) / 34) ** 2 + ((Y - 40) / 30) ** 2 + ((Z - 24) / 22) ** 2 < 1
    c = rng.integers([28, 28, 18], [52, 52, 30])
    r = rng.uniform(5, 9)
    d = np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 + ((Z - c[2]) * 1.3) ** 2)
    seg = np.zeros(SHAPE, np.int16)
    seg[(d < r * 1.8) & brain] = 2                     # edema
    if wildtype:
        seg[d < r] = 4                                 # realce
        seg[d < r * 0.55] = 1                          # necrosis
    else:
        seg[d < r] = 1                                 # tumor no realzante
    base = rng.normal(100, 8, SHAPE) * brain
    t1c, t2, flair = base.copy(), base * 0.9, base * 0.8
    flair[seg > 0] += 60
    t2[seg > 0] += 50
    t1c[seg == 4] += rng.uniform(40, 90)               # intensidad de realce variable
    t1c[seg == 1] -= 20
    for v in (t1c, t2, flair):
        v[~brain] = 0
    return np.clip(t1c, 0, None), np.clip(t2, 0, None), np.clip(flair, 0, None), seg


def save(arr, path, affine):
    nib.save(nib.Nifti1Image(arr.astype(np.float32 if arr.dtype != np.int16 else np.int16), affine), path)


def make_ucsf(root: Path, rng, n: int):
    rows = []
    for i in range(1, n + 1):
        grade = rng.choice([2, 3, 4], p=[0.4, 0.35, 0.25])
        wt = rng.random() < (0.3 if grade < 4 else 0.9)
        flip = rng.random() < 0.12                     # ruido de etiqueta: la señal no es perfecta
        t1c, t2, flair, seg = volumes(rng, wt ^ flip)
        pid = f"UCSF-PDGM-{i:04d}"
        d = root / "UCSF-PDGM" / f"{pid}_nifti"
        d.mkdir(parents=True, exist_ok=True)
        aff = np.eye(4)
        for arr, suf in [(t1c, "T1c"), (t1c * 1.01, "T1c_bias"), (t2, "T2"), (flair, "FLAIR"),
                         (seg, "tumor_segmentation")]:
            save(arr, d / f"{pid}_{suf}.nii.gz", aff)
        idh = "wildtype" if wt else rng.choice(["mutated (NOS)", "IDH1 p.R132H"])
        rows.append({"ID": f"UCSF-PDGM-{i:03d}", "Sex": rng.choice(["M", "F"]),
                     "Age at MRI": int(rng.integers(20, 80)), "WHO CNS Grade": grade,
                     "IDH": idh, "Biopsy prior to imaging": rng.choice(["No", "Yes"], p=[0.9, 0.1])})
    rows[2]["IDH"] = "unknown"                         # prueba: IDH no interpretable → excluido
    rows[3]["Age at MRI"] = np.nan                     # prueba: edad faltante → excluido
    rows.append({"ID": "UCSF-PDGM-999", "Sex": "F", "Age at MRI": 50, "WHO CNS Grade": 2,
                 "IDH": "wildtype", "Biopsy prior to imaging": "No"})   # prueba: sin imágenes
    pd.DataFrame(rows).to_csv(root / "UCSF-PDGM-metadata_v2.csv", index=False)


def make_tcga(root: Path, rng, n: int):
    rows = []
    for i in range(n):
        wt = rng.random() < 0.3
        t1c, t2, flair, seg = volumes(rng, wt)
        pid = f"TCGA-{rng.choice(['CS', 'DU', 'HT'])}-{1000 + i:04d}"
        d = root / "BraTS-TCGA-LGG" / pid
        d.mkdir(parents=True, exist_ok=True)
        aff = np.diag([-1.0, -1.0, 1.0, 1.0])          # orientación LPS: prueba la reorientación a RAS
        # en LPS los ejes x, y quedan invertidos respecto de RAS; se invierten los datos para que sea la misma anatomía
        inv = lambda a: a[::-1, ::-1, :].copy()
        for arr, suf in [(t1c, "t1Gd"), (t2, "t2"), (flair, "flair")]:
            save(inv(arr), d / f"{pid}_1997.01.01_{suf}.nii.gz", aff)
        save(inv(seg), d / f"{pid}_1997.01.01_GlistrBoost.nii.gz", aff)
        if i % 2 == 0:
            save(inv(seg), d / f"{pid}_1997.01.01_GlistrBoost_ManuallyCorrected.nii.gz", aff)
        rows.append({"patient_id": pid, "age": int(rng.integers(20, 75)),
                     "sex": rng.choice(["male", "female"]), "idh_status": "WT" if wt else "Mutant"})
    pd.DataFrame(rows).to_csv(root / "tcga_lgg_clinical.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic_data")
    ap.add_argument("--n_ucsf", type=int, default=60)
    ap.add_argument("--n_tcga", type=int, default=24)
    a = ap.parse_args()
    root = Path(a.out)
    rng = np.random.default_rng(0)
    make_ucsf(root, rng, a.n_ucsf)
    make_tcga(root, rng, a.n_tcga)
    print(f"datos sintéticos en {root.resolve()}")
