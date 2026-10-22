"""Paso 1 – Construcción del manifiesto de cada cohorte (OE1).

Cruza las imágenes NIfTI con el CSV clínico, aplica los criterios de inclusión
y deja registrado POR QUÉ se excluye cada paciente.

Salidas (en data/processed/manifest/):
  manifest_<cohorte>.csv   pacientes incluidos, con rutas, etiqueta IDH, edad y sexo
  inclusion_<cohorte>.csv  todos los pacientes vistos, con incluido/no y motivo
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .common import LOG, base_parser, load_config, out_dir, setup_logging

SEQ_KEYS = ("t1c", "t2", "flair", "seg")
ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4}


def canonical_id(raw: str, id_regex: str, prefix: str) -> str | None:
    m = re.search(id_regex, str(raw), flags=re.IGNORECASE)
    if not m:
        return None
    g = m.group(1)
    return f"{prefix}{int(g):04d}" if g.isdigit() else g.upper()


def index_images(root: Path, id_regex: str, prefix: str, patterns: dict) -> dict[str, dict[str, str]]:
    """Devuelve {paciente: {t1c: ruta, t2: ruta, flair: ruta, seg: ruta}}."""
    if not root.exists():
        raise FileNotFoundError(f"No existe la carpeta de imágenes: {root}")
    candidates: dict[str, dict[str, list[tuple[int, Path]]]] = defaultdict(lambda: defaultdict(list))
    for f in root.rglob("*.nii*"):
        pid = canonical_id(f.name, id_regex, prefix) or canonical_id(f.parent.name, id_regex, prefix)
        if pid is None:
            continue
        for key in SEQ_KEYS:
            for prio, pat in enumerate(patterns[key]):
                if re.search(pat, f.name):
                    candidates[pid][key].append((prio, f))
                    break
    out: dict[str, dict[str, str]] = {}
    for pid, by_key in candidates.items():
        out[pid] = {}
        for key, lst in by_key.items():
            best = min(p for p, _ in lst)
            chosen = [f for p, f in lst if p == best]
            if len(chosen) > 1:
                raise ValueError(f"{pid}: más de un archivo calza con '{key}': {chosen}. Ajusta el regex en configs/pipeline.yaml")
            out[pid][key] = str(chosen[0])
    return out


def parse_grade(v) -> int | None:
    if pd.isna(v):
        return None
    s = str(v).strip().upper()
    m = re.search(r"\b(IV|III|II|I)\b", s)
    if m:
        return ROMAN[m.group(1)]
    m = re.search(r"\d", s)
    return int(m.group(0)) if m else None


def parse_idh(v, mapping: dict) -> int | None:
    """1 = IDH-mutante, 0 = IDH-wildtype, None = no interpretable."""
    if pd.isna(v):
        return None
    s = str(v).strip().lower()
    if re.search(mapping["wildtype_regex"], s):
        return 0
    if re.search(mapping["mutant_regex"], s):
        return 1
    return None


def parse_sex(v, mapping: dict) -> str | None:
    if pd.isna(v):
        return None
    s = str(v).strip().lower()
    if re.search(mapping["male_regex"], s):
        return "M"
    if re.search(mapping["female_regex"], s):
        return "F"
    return None


def parse_bool(v) -> bool:
    if pd.isna(v):
        return False
    return str(v).strip().lower() in {"1", "yes", "y", "true", "si", "sí", "x"}


def build_cohort(cfg: dict, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    c = cfg["cohorts"][name]
    cols = c["columns"]
    images = index_images(Path(c["images_root"]), c["id_regex"], c["id_prefix"], c["files"])
    clin = pd.read_csv(c["clinical_csv"])
    missing_cols = [v for v in cols.values() if v and v not in clin.columns]
    if missing_cols:
        raise KeyError(f"[{name}] columnas no encontradas en {c['clinical_csv']}: {missing_cols}. "
                       f"Columnas disponibles: {list(clin.columns)}")

    clin = clin.copy()
    if c.get("exclude_id_regex"):
        drop = clin[cols["id"]].astype(str).str.contains(c["exclude_id_regex"], regex=True)
        LOG.info("[%s] %d filas clínicas descartadas por exclude_id_regex", name, int(drop.sum()))
        clin = clin[~drop].copy()
    clin["patient_id"] = [canonical_id(x, c["id_regex"], c["id_prefix"]) for x in clin[cols["id"]]]
    dup = clin["patient_id"][clin["patient_id"].duplicated() & clin["patient_id"].notna()]
    if len(dup):
        raise ValueError(f"[{name}] IDs duplicados en el CSV clínico: {sorted(set(dup))}")

    rows = []
    clinical_ids = set()
    for _, r in clin.iterrows():
        pid = r["patient_id"]
        if pid is None:
            continue
        clinical_ids.add(pid)
        rec = {"patient_id": pid, "cohort": name, "included": False, "reason": ""}
        grade = parse_grade(r[cols["grade"]]) if cols.get("grade") else None
        idh = parse_idh(r[cols["idh"]], cfg["idh_mapping"])
        sex = parse_sex(r[cols["sex"]], cfg["sex_mapping"])
        age = pd.to_numeric(r[cols["age"]], errors="coerce")
        rec.update(grade=grade, idh_raw=r[cols["idh"]], label=idh, age=age, sex=sex)
        img = images.get(pid, {})
        rec.update({k: img.get(k, "") for k in SEQ_KEYS})

        if c.get("include_grades") and grade not in c["include_grades"]:
            rec["reason"] = f"grado {grade} fuera de {c['include_grades']}"
        elif c.get("exclude_prior_biopsy") and cols.get("prior_biopsy") and parse_bool(r[cols["prior_biopsy"]]):
            rec["reason"] = "biopsia previa a la imagen"
        elif idh is None:
            rec["reason"] = f"IDH no interpretable: {r[cols['idh']]!r}"
        elif not img:
            rec["reason"] = "sin imágenes"
        elif missing := [k for k in SEQ_KEYS if k not in img]:
            rec["reason"] = f"faltan archivos: {missing}"
        elif pd.isna(age) or sex is None:
            # se excluye también del baseline para que TODOS los modelos se evalúen sobre los mismos pacientes
            rec["reason"] = "edad o sexo faltante"
        else:
            rec["included"] = True
        rows.append(rec)

    for pid in sorted(set(images) - clinical_ids):
        rows.append({"patient_id": pid, "cohort": name, "included": False, "reason": "sin fila clínica"})

    inclusion = pd.DataFrame(rows).sort_values("patient_id").reset_index(drop=True)
    manifest = inclusion[inclusion["included"]].drop(columns=["included", "reason"]).reset_index(drop=True)
    manifest["label"] = manifest["label"].astype(int)
    return manifest, inclusion


def summarize(name: str, manifest: pd.DataFrame, inclusion: pd.DataFrame) -> None:
    n_mut = int((manifest["label"] == 1).sum())
    n_wt = int((manifest["label"] == 0).sum())
    LOG.info("[%s] incluidos: %d de %d (IDH-mutante %d, IDH-wildtype %d)",
             name, len(manifest), len(inclusion), n_mut, n_wt)
    for reason, n in inclusion.loc[~inclusion["included"], "reason"].value_counts().items():
        LOG.info("[%s]   excluidos por '%s': %d", name, reason, n)
    if min(n_mut, n_wt) < 10:
        LOG.warning("[%s] la clase minoritaria tiene menos de 10 pacientes: las métricas serán muy inestables", name)


def run(cfg: dict) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Construye y guarda el manifiesto de cada cohorte. Devuelve {cohorte: (manifiesto, inclusión)}."""
    d = out_dir(cfg, "manifest")
    out = {}
    for name in cfg["cohorts"]:
        manifest, inclusion = build_cohort(cfg, name)
        manifest.to_csv(d / f"manifest_{name}.csv", index=False)
        inclusion.to_csv(d / f"inclusion_{name}.csv", index=False)
        summarize(name, manifest, inclusion)
        out[name] = (manifest, inclusion)
    return out


def main() -> None:
    args = base_parser(__doc__.splitlines()[0]).parse_args()
    setup_logging()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
