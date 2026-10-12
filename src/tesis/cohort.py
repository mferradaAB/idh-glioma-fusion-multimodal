"""Lógica de conteo de cohorte: secuencias MRI por paciente y etiquetas IDH.

Todo aquí es puro pandas (sin red), para poder probarlo con datos sintéticos.
La clasificación de secuencias por SeriesDescription es HEURÍSTICA: sirve para estimar,
no para decidir por sí sola. La verdad de referencia es la lista de BraTS-TCGA-LGG.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd

SEQUENCES = ["T1", "T1c", "T2", "FLAIR"]

_EXCLUDE = re.compile(
    r"LOCALIZER|SCOUT|SURVEY|\bADC\b|DWI|DIFFUSION|PERF|DSC|DCE|SWI|MRA|TOF|SPECTRO|\bMRS\b|TRACE|CALIBRATION",
    re.I,
)
_POST = re.compile(r"POST|GD|GAD|CONTRAST|\+\s*C\b|\bC\s*\+|\bCE\b|\+C\b", re.I)
_PRE = re.compile(r"\bPRE\b|PRE[\s\-_]?(GD|CONTRAST|GAD)", re.I)


def classify_sequence(desc) -> str | None:
    """Devuelve 'T1', 'T1c', 'T2', 'FLAIR' o None según la descripción de la serie."""
    if not isinstance(desc, str):
        return None
    d = desc.upper()
    if _EXCLUDE.search(d):
        return None
    if "FLAIR" in d:
        return "FLAIR"
    if "T1" in d:
        if _PRE.search(d) and not re.search(r"POST", d):
            return "T1"
        return "T1c" if _POST.search(d) else "T1"
    if "T2" in d:
        return "T2"
    return None


def study_sequence_table(series: pd.DataFrame) -> pd.DataFrame:
    """Una fila por (paciente, estudio MR) con flags booleanos por secuencia y 'complete'."""
    df = series[series["Modality"] == "MR"].copy()
    df["sequence"] = df["SeriesDescription"].map(classify_sequence)
    keys = ["PatientID", "StudyInstanceUID"]
    if "StudyDate" in df.columns:
        keys.append("StudyDate")
    flags = (
        df.dropna(subset=["sequence"])
        .groupby(keys + ["sequence"], dropna=False)
        .size()
        .unstack("sequence", fill_value=0)
        .gt(0)
    )
    flags = flags.reindex(columns=SEQUENCES, fill_value=False).reset_index()
    flags["complete"] = flags[SEQUENCES].all(axis=1)
    return flags


def patient_summary(series: pd.DataFrame, study_table: pd.DataFrame) -> pd.DataFrame:
    """Una fila por paciente de la colección (incluye a los sin MR)."""
    idx = pd.Index(sorted(series["PatientID"].unique()), name="PatientID")
    out = pd.DataFrame(index=idx)
    mr = series[series["Modality"] == "MR"]
    out["n_mr_studies"] = mr.groupby("PatientID")["StudyInstanceUID"].nunique().reindex(idx).fillna(0).astype(int)
    g = study_table.groupby("PatientID")
    out["n_complete_studies"] = g["complete"].sum().reindex(idx).fillna(0).astype(int)
    out["has_complete"] = out["n_complete_studies"] > 0
    out["ambiguous_study"] = out["n_complete_studies"] > 1  # hay que elegir cuál es el preoperatorio
    return out


_TCGA_ID = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", re.I)


def extract_tcga_ids(names: Iterable[str]) -> list[str]:
    """Extrae IDs tipo TCGA-XX-XXXX de nombres de carpetas/archivos (sin duplicados, ordenados)."""
    found = set()
    for n in names:
        m = _TCGA_ID.search(str(n))
        if m:
            found.add(m.group(0).upper())
    return sorted(found)


CODING_MUTATIONS = {
    "Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins",
    "In_Frame_Del", "In_Frame_Ins", "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation",
}
_HOTSPOT = re.compile(r"^(R132|R172)")


def derive_idh_from_mutations(mutations: pd.DataFrame, sequenced_patients: Iterable[str]) -> pd.DataFrame:
    """IDH mutante si hay una variante codificante en IDH1/IDH2; wildtype si el paciente
    fue secuenciado y no la tiene. Los no secuenciados quedan fuera (desconocido).

    `mutations` debe traer patientId, mutationType, proteinChange (ya filtrado a IDH1/IDH2).
    """
    seq = sorted(set(sequenced_patients))
    if len(mutations):
        m = mutations[mutations["mutationType"].isin(CODING_MUTATIONS)]
        any_mut = set(m["patientId"])
        hot = set(m.loc[m["proteinChange"].astype(str).str.match(_HOTSPOT), "patientId"])
    else:
        any_mut, hot = set(), set()
    out = pd.DataFrame(index=pd.Index(seq, name="PatientID"))
    out["idh_status"] = ["mutant" if p in any_mut else "wildtype" for p in seq]
    out["idh_canonical_hotspot"] = [p in hot for p in seq]
    return out


def normalize_idh_label(value, attribute_id: str | None = None) -> str | None:
    """Mapea etiquetas heterogéneas de IDH a mutant/wildtype.

    Cubre dos estilos de codificación en cBioPortal:
    - Textual ('Mutant', 'WT', 'Wildtype', 'IDH1 mutant'...)
    - Booleana ('YES'/'NO'), típica de columnas tipo <GEN>_MUTATION: por defecto
      YES=mutant, NO=wildtype, salvo que `attribute_id` contenga 'wild'
      (p. ej. una columna 'IDH_WILDTYPE'), en cuyo caso se invierte.
    """
    if not isinstance(value, str):
        return None
    v = value.strip().lower()
    if v in {"wt", "wildtype", "wild-type", "wild type"} or "wild" in v:
        return "wildtype"
    if "mut" in v:
        return "mutant"
    is_wild_attr = bool(attribute_id) and "wild" in attribute_id.lower()
    if v in {"yes", "y", "true", "1"}:
        return "wildtype" if is_wild_attr else "mutant"
    if v in {"no", "n", "false", "0"}:
        return "mutant" if is_wild_attr else "wildtype"
    return None


def combine_idh_sources(*serieses: pd.Series) -> pd.Series:
    """Combina varias Series idh_status (index=PatientID); para cada paciente usa
    el primer valor no nulo según el orden de los argumentos (prioridad decreciente).
    Útil para rellenar pacientes sin llamada de mutaciones con un atributo clínico
    oficial, o con un segundo estudio de cBioPortal.
    """
    if not serieses:
        return pd.Series(dtype="object")
    out = serieses[0].copy()
    for s in serieses[1:]:
        out = out.combine_first(s)
    return out


def scenario_counts(patients: Iterable[str], idh: pd.Series) -> dict:
    """Cuenta pacientes con IDH conocido por clase para un conjunto de pacientes."""
    s = idh.reindex(sorted(set(patients))).dropna()
    return {
        "pacientes": len(set(patients)),
        "con_IDH": len(s),
        "mutant": int((s == "mutant").sum()),
        "wildtype": int((s == "wildtype").sum()),
    }


# ---------------------------------------------------------------- digest de TCIA (xlsx "nbia-digest")
_DIGEST_RENAME = {
    "Patient ID": "PatientID",
    "Study Instance UID": "StudyInstanceUID",
    "Series Instance UID": "SeriesInstanceUID",
    "Series Description": "SeriesDescription",
    "Study Date": "StudyDate",
    "Patient Sex": "PatientSex",
    "Patient Age": "PatientAge",
}


def load_tcia_digest(path) -> pd.DataFrame:
    """Lee el xlsx de metadatos exportado desde TCIA ('View' de la colección) y normaliza columnas."""
    df = pd.read_excel(path)
    return df.rename(columns={k: v for k, v in _DIGEST_RENAME.items() if k in df.columns})


def digest_patient_table(digest: pd.DataFrame) -> pd.DataFrame:
    """Una fila por paciente: nº de series/estudios y sexo/edad según el DICOM (edad al momento del estudio)."""
    g = digest.groupby("PatientID")
    out = pd.DataFrame({
        "n_series": g["SeriesInstanceUID"].nunique(),
        "n_studies": g["StudyInstanceUID"].nunique(),
        "sex_dicom": g["PatientSex"].first(),
    })
    age = digest.groupby("PatientID")["PatientAge"].first().astype("string").str.extract(r"(\d+)")[0]
    out["age_dicom"] = pd.to_numeric(age, errors="coerce")
    return out
