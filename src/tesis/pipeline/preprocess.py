"""Paso 2 – Preprocesamiento de imágenes y descriptores de realce (OE1).

Por paciente:
  1. Lee T1c, T2, FLAIR y la segmentación; reorienta todo a RAS canónico.
  2. Normaliza cada secuencia dentro del cerebro: recorta a los percentiles
     configurados y escala a [0, 1] (fuera del cerebro = 0).
  3. Elige los n cortes axiales con mayor área tumoral.
  4. Recorta un cuadrado alrededor del cerebro y redimensiona a 224 × 224.
  5. Calcula descriptores de realce a partir de la segmentación (para OE3).

Salidas (en data/processed/slices/<cohorte>/ y data/processed/descriptors/):
  <paciente>.npz              cortes (k, 3, 224, 224) float16 + índices de corte
  descriptors_<cohorte>.csv   volúmenes y fracciones de realce por paciente
`tumor_masks` (para OE5) agrega data/processed/masks/<cohorte>/<paciente>.npz.
"""
from __future__ import annotations

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .common import LOG, base_parser, load_config, out_dir, setup_logging


def load_canonical(path: str) -> tuple[np.ndarray, tuple[float, float, float]]:
    img = nib.as_closest_canonical(nib.load(path))
    return np.asarray(img.dataobj, dtype=np.float32), tuple(float(z) for z in img.header.get_zooms()[:3])


def normalize(vol: np.ndarray, brain: np.ndarray, pct: tuple[float, float]) -> np.ndarray:
    vals = vol[brain]
    if vals.size == 0:
        raise ValueError("máscara de cerebro vacía")
    lo, hi = np.percentile(vals, pct)
    out = np.clip((vol - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    out[~brain] = 0.0
    return out


def select_slices(seg: np.ndarray, k: int, min_vox: int) -> np.ndarray:
    area = (seg > 0).sum(axis=(0, 1))                 # eje 2 = axial en RAS
    valid = np.where(area >= min_vox)[0]
    if valid.size == 0:
        valid = np.where(area > 0)[0]
    if valid.size == 0:
        raise ValueError("la segmentación no contiene tumor")
    order = valid[np.argsort(-area[valid], kind="stable")][:k]
    return np.sort(order)


def brain_square_box(brain: np.ndarray) -> tuple[slice, slice]:
    """Caja cuadrada (en el plano axial) que contiene el cerebro completo."""
    proj = brain.any(axis=2)
    xs, ys = np.where(proj)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    half = side // 2 + 1
    return slice(cx - half, cx + half), slice(cy - half, cy + half)


def crop_pad(arr: np.ndarray, sx: slice, sy: slice) -> np.ndarray:
    """Recorta arr[..., x, y, z]-like (C, X, Y, Z) con relleno de ceros si la caja sale del volumen."""
    C, X, Y, Z = arr.shape
    out = np.zeros((C, sx.stop - sx.start, sy.stop - sy.start, Z), dtype=arr.dtype)
    ax0, ax1 = max(sx.start, 0), min(sx.stop, X)
    ay0, ay1 = max(sy.start, 0), min(sy.stop, Y)
    out[:, ax0 - sx.start:ax1 - sx.start, ay0 - sy.start:ay1 - sy.start] = arr[:, ax0:ax1, ay0:ay1]
    return out


def enhancement_descriptors(seg: np.ndarray, zooms, et_label: int, ncr_label: int) -> dict:
    vox_cm3 = float(np.prod(zooms)) / 1000.0
    wt = int((seg > 0).sum())
    et = int((seg == et_label).sum())
    ncr = int((seg == ncr_label).sum())
    tc = et + ncr
    return {
        "wt_volume_cm3": wt * vox_cm3,
        "et_volume_cm3": et * vox_cm3,
        "et_fraction_wt": et / wt if wt else 0.0,   # proporción del tumor completo que realza
        "et_fraction_tc": et / tc if tc else 0.0,   # proporción del núcleo tumoral que realza
        "et_present": int(et > 0),
    }


def _load_patient(row: pd.Series, p: dict):
    """Volúmenes normalizados (C, X, Y, Z), segmentación, máscara de cerebro y tamaño de vóxel."""
    vols, zooms_ref, shape_ref = [], None, None
    for ch in p["channels"]:
        v, z = load_canonical(row[ch])
        if shape_ref is None:
            shape_ref, zooms_ref = v.shape, z
        elif v.shape != shape_ref:
            raise ValueError(f"{row.patient_id}: {ch} tiene forma {v.shape} ≠ {shape_ref} (¿no corregistrado?)")
        vols.append(v)
    seg, _ = load_canonical(row["seg"])
    seg = np.rint(seg).astype(np.int16)
    if seg.shape != shape_ref:
        raise ValueError(f"{row.patient_id}: segmentación {seg.shape} ≠ imágenes {shape_ref}")

    brain = np.any(np.stack(vols) > 0, axis=0)
    norm = np.stack([normalize(v, brain, tuple(p["clip_percentiles"])) for v in vols])   # (C, X, Y, Z)
    return norm, seg, brain, zooms_ref


def _to_slices(arr: np.ndarray, idx: np.ndarray, brain: np.ndarray, p: dict) -> torch.Tensor:
    """(C, X, Y, Z) → cortes (k, C, size, size) con el mismo recorte, rotación y redimensionado."""
    if p.get("crop_to_brain", True):
        sx, sy = brain_square_box(brain)
        arr = crop_pad(arr, sx, sy)
    sl = torch.from_numpy(arr[..., idx]).permute(3, 0, 1, 2)             # (k, C, X, Y)
    sl = torch.rot90(sl, k=1, dims=(2, 3))                                 # orientación radiológica habitual
    return F.interpolate(sl, size=(p["image_size"],) * 2, mode="bilinear", align_corners=False)


def process_patient(row: pd.Series, p: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    norm, seg, brain, zooms = _load_patient(row, p)
    idx = select_slices(seg, p["n_slices"], p["min_tumor_voxels"])
    sl = _to_slices(norm, idx, brain, p)
    desc = enhancement_descriptors(seg, zooms, p["enhancing_label"], p["necrosis_label"])
    return sl.clamp(0, 1).numpy().astype(np.float16), idx, desc


def tumor_masks(cfg: dict) -> None:
    """Máscara del tumor completo (segmentación > 0) alineada con los cortes ya guardados (para Grad-CAM, OE5).

    Repite la geometría del preprocesamiento con los mismos índices de corte y comprueba que las
    imágenes reconstruidas coinciden con las guardadas, así la máscara corresponde píxel a píxel.
    Salida: data/processed/masks/<cohorte>/<paciente>.npz con `mask` (k, size, size) booleana.
    """
    p = cfg["preprocess"]
    for name in cfg["cohorts"]:
        man = pd.read_csv(out_dir(cfg, "manifest") / f"manifest_{name}.csv")
        sdir, mdir = out_dir(cfg, "slices", name), out_dir(cfg, "masks", name)
        for _, row in man.iterrows():
            saved = np.load(sdir / f"{row.patient_id}.npz")
            norm, seg, brain, _ = _load_patient(row, p)
            idx = saved["slice_index"]
            sl = _to_slices(norm, idx, brain, p).clamp(0, 1).numpy().astype(np.float16)
            if not np.array_equal(sl, saved["slices"]):
                raise ValueError(f"[{name}] {row.patient_id}: los cortes reconstruidos no coinciden con los guardados")
            m = _to_slices((seg > 0).astype(np.float32)[None], idx, brain, p)[:, 0] >= 0.5
            np.savez_compressed(mdir / f"{row.patient_id}.npz", mask=m.numpy())
        LOG.info("[%s] máscaras de tumor de %d pacientes", name, len(man))


def run(cfg: dict) -> dict[str, pd.DataFrame]:
    """Preprocesa todas las cohortes. Devuelve {cohorte: descriptores de realce por paciente}."""
    p = cfg["preprocess"]
    out = {}
    for name in cfg["cohorts"]:
        man = pd.read_csv(out_dir(cfg, "manifest") / f"manifest_{name}.csv")
        sdir = out_dir(cfg, "slices", name)
        descs, failed = [], []
        for _, row in man.iterrows():
            try:
                sl, idx, desc = process_patient(row, p)
            except Exception as exc:                                       # se registra y se sigue
                LOG.error("[%s] %s falló: %s", name, row.patient_id, exc)
                failed.append({"patient_id": row.patient_id, "error": str(exc)})
                continue
            np.savez_compressed(sdir / f"{row.patient_id}.npz", slices=sl, slice_index=idx)
            descs.append({"patient_id": row.patient_id, "n_slices": len(idx), **desc})
        ddir = out_dir(cfg, "descriptors")
        out[name] = pd.DataFrame(descs)
        out[name].to_csv(ddir / f"descriptors_{name}.csv", index=False)
        if failed:
            pd.DataFrame(failed).to_csv(ddir / f"failed_{name}.csv", index=False)
            LOG.warning("[%s] %d pacientes fallaron; revisar failed_%s.csv. "
                        "Deben excluirse del manifiesto y documentarse.", name, len(failed), name)
        LOG.info("[%s] preprocesados %d pacientes", name, len(descs))
    return out


def main() -> None:
    args = base_parser(__doc__.splitlines()[0]).parse_args()
    setup_logging()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
