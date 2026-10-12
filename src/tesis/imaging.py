"""Descubrimiento y carga de los volúmenes NIfTI de BraTS-TCGA-LGG.

La estructura de carpetas/nombres de archivo del zip de BraTS no está verificada
contra datos reales (no hay acceso al dataset desde este entorno de desarrollo),
así que la clasificación es HEURÍSTICA por nombre de archivo, con múltiples
patrones de respaldo. El notebook 02 imprime explícitamente qué se encontró y
qué quedó sin clasificar, para poder ajustar los patrones aquí si no calzan.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .cohort import extract_tcga_ids

MODALITIES = ["t1", "t1c", "t2", "flair"]

# Orden de evaluación importa: t1c antes que t1 (t1 es substring de patrones de t1c).
_SEG_RE = re.compile(r"seg|glistr|label|truth|mask", re.I)
_SEG_MANUAL_RE = re.compile(r"manual|correct", re.I)
_FLAIR_RE = re.compile(r"flair", re.I)
_T1C_RE = re.compile(r"t1[\s_\-]?(c|ce|gd|post|\+c)\b|t1gd|t1ce", re.I)
_T2_RE = re.compile(r"(?<![a-z])t2(?!\*|star)", re.I)  # evita T2* / T2star (susceptibilidad, no estructural)
_T1_RE = re.compile(r"(?<![a-z])t1(?!c|ce|gd)", re.I)
# El ID del paciente y la fecha del estudio no aportan a la clasificación y podrían dar falsos positivos.
_ID_DATE_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}|\d{4}\.\d{2}\.\d{2}", re.I)

SEG_PRIORITY = ("seg_manual", "seg_auto", "seg")  # de más a menos confiable


def classify_file(filename: str) -> str | None:
    """Devuelve 't1','t1c','t2','flair','seg_manual','seg_auto','seg' o None según el nombre.

    'seg_manual' = segmentación revisada/corregida por expertos; 'seg_auto' = salida
    automática (GLISTRboost) sin corrección; 'seg' = cualquier otra máscara genérica.
    """
    stem = _ID_DATE_RE.sub("", filename.lower())
    if _SEG_RE.search(stem):
        if _SEG_MANUAL_RE.search(stem):
            return "seg_manual"
        if "glistr" in stem:
            return "seg_auto"
        return "seg"
    if _FLAIR_RE.search(stem):
        return "flair"
    if _T1C_RE.search(stem):
        return "t1c"
    if _T2_RE.search(stem):
        return "t2"
    if _T1_RE.search(stem):
        return "t1"
    return None


@dataclass
class PatientFiles:
    patient_id: str
    directory: Path
    files: dict[str, Path] = field(default_factory=dict)  # categoría -> path ('seg' = la elegida)
    seg_source: str | None = None                          # 'manual' | 'auto' | 'generic'
    seg_alternatives: dict[str, Path] = field(default_factory=dict)  # otras segmentaciones disponibles
    unclassified: list[Path] = field(default_factory=list)

    @property
    def missing(self) -> list[str]:
        return [m for m in (*MODALITIES, "seg") if m not in self.files]

    @property
    def complete(self) -> bool:
        return not self.missing


def discover_patients(root) -> dict[str, PatientFiles]:
    """Busca, en cualquier nivel bajo `root`, una carpeta por paciente (nombre con un único
    ID TCGA) y clasifica sus .nii/.nii.gz. Tolera carpetas contenedoras intermedias
    (p. ej. 'Pre-operative_TCGA_LGG_NIfTI_and_Segmentations/').

    Segmentación: si hay varias, se elige la de mayor prioridad (manual > auto > genérica)
    y las demás quedan en `seg_alternatives`. Modalidades duplicadas: gana la primera en
    orden alfabético y el resto va a `unclassified` (para no descartar en silencio).
    """
    root = Path(root)
    out: dict[str, PatientFiles] = {}
    patient_dirs = [root] if len(extract_tcga_ids([root.name])) == 1 else []
    patient_dirs += [d for d in sorted(root.rglob("*")) if d.is_dir() and len(extract_tcga_ids([d.name])) == 1]

    registered: set[Path] = set()
    for entry in patient_dirs:
        if any(parent in registered for parent in entry.parents):
            continue  # subcarpeta de un paciente ya registrado
        registered.add(entry)
        pid = extract_tcga_ids([entry.name])[0]
        pf = PatientFiles(patient_id=pid, directory=entry)
        by_kind: dict[str, list[Path]] = {}
        for f in sorted(entry.rglob("*")):
            if not f.is_file() or not (f.name.endswith(".nii") or f.name.endswith(".nii.gz")):
                continue
            kind = classify_file(f.name)
            if kind is None:
                pf.unclassified.append(f)
            else:
                by_kind.setdefault(kind, []).append(f)

        for m in MODALITIES:
            if m in by_kind:
                pf.files[m] = by_kind[m][0]
                pf.unclassified += by_kind[m][1:]
        for src in SEG_PRIORITY:
            if src not in by_kind:
                continue
            chosen, extras = by_kind[src][0], by_kind[src][1:]
            pf.unclassified += extras
            if "seg" not in pf.files:
                pf.files["seg"] = chosen
                pf.seg_source = "generic" if src == "seg" else src.replace("seg_", "")
            else:
                pf.seg_alternatives[src.replace("seg_", "")] = chosen
        out[pid] = pf
    return out


def summarize_discovery(patients: dict[str, PatientFiles]) -> tuple[int, int, list[str]]:
    """Devuelve (n_completos, n_total, ids_incompletos)."""
    incomplete = [p.patient_id for p in patients.values() if not p.complete]
    return len(patients) - len(incomplete), len(patients), incomplete


# ---------------------------------------------------------------- carga y métricas de volúmenes
def load_nifti(path):
    """Devuelve (array float32, spacing_mm (x,y,z), affine)."""
    import nibabel as nib

    img = nib.load(str(path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    zooms = img.header.get_zooms()[:3]
    return data, tuple(float(z) for z in zooms), img.affine


def tumor_voxel_count(seg: np.ndarray) -> int:
    """Cuenta vóxeles de tumor (cualquier etiqueta > 0 = 'whole tumor')."""
    return int(np.count_nonzero(seg > 0))


def slice_tumor_areas(seg: np.ndarray, axis: int) -> np.ndarray:
    """Nº de vóxeles de tumor por corte a lo largo de `axis` (0=sagital,1=coronal,2=axial)."""
    other_axes = tuple(a for a in range(seg.ndim) if a != axis)
    return np.count_nonzero(seg > 0, axis=other_axes)


def best_slice(seg: np.ndarray, axis: int = 2) -> tuple[int, int]:
    """Índice del corte con más vóxeles de tumor a lo largo de `axis`, y esa área.
    Lanza ValueError si el volumen no tiene tumor (no debería ocurrir en esta cohorte).
    """
    areas = slice_tumor_areas(seg, axis)
    idx = int(np.argmax(areas))
    if areas[idx] == 0:
        raise ValueError("El volumen de segmentación no tiene vóxeles de tumor (todo cero).")
    return idx, int(areas[idx])


def normalize_for_display(slice_2d: np.ndarray, p_low: float = 1, p_high: float = 99) -> np.ndarray:
    """Recorta por percentiles y escala a [0,1] para imshow (robusto a outliers de intensidad)."""
    lo, hi = np.percentile(slice_2d, [p_low, p_high])
    if hi <= lo:
        return np.zeros_like(slice_2d, dtype=np.float32)
    clipped = np.clip(slice_2d, lo, hi)
    return ((clipped - lo) / (hi - lo)).astype(np.float32)


def dice_whole_tumor(a: np.ndarray, b: np.ndarray) -> float:
    """Coeficiente de Dice entre dos segmentaciones tratando cualquier etiqueta > 0 como tumor.
    Devuelve 1.0 si ambas están vacías (concordancia trivial)."""
    a_bin, b_bin = a > 0, b > 0
    denom = a_bin.sum() + b_bin.sum()
    if denom == 0:
        return 1.0
    return float(2 * np.logical_and(a_bin, b_bin).sum() / denom)
