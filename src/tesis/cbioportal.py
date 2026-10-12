"""Acceso mínimo a la API pública de cBioPortal para obtener el estado IDH de TCGA-LGG.

Nota: escrito según la API REST documentada de cBioPortal; verificar sobre datos reales.
"""
from __future__ import annotations

import pandas as pd
import requests

BASE = "https://www.cbioportal.org/api"
_HEADERS = {"Accept": "application/json"}


def _get(path: str, **params):
    r = requests.get(f"{BASE}{path}", params=params, headers=_HEADERS, timeout=90)
    r.raise_for_status()
    return r.json()


def _post(path: str, body: dict, **params):
    r = requests.post(f"{BASE}{path}", json=body, params=params,
                      headers={**_HEADERS, "Content-Type": "application/json"}, timeout=180)
    r.raise_for_status()
    return r.json()


def list_studies(keyword: str | None = None) -> pd.DataFrame:
    df = pd.DataFrame(_get("/studies", projection="SUMMARY"))
    if keyword:
        mask = df["studyId"].str.contains(keyword, case=False) | df["name"].str.contains(keyword, case=False)
        df = df[mask]
    cols = [c for c in ["studyId", "name", "allSampleCount"] if c in df.columns]
    return df[cols].reset_index(drop=True)


def clinical_attributes(study_id: str) -> pd.DataFrame:
    return pd.DataFrame(_get(f"/studies/{study_id}/clinical-attributes"))


def clinical_data_wide(study_id: str, kind: str = "PATIENT") -> pd.DataFrame:
    """kind: 'PATIENT' o 'SAMPLE'. Devuelve una fila por paciente/muestra."""
    rows = _get(f"/studies/{study_id}/clinical-data", clinicalDataType=kind,
                projection="SUMMARY", pageSize=100000)
    df = pd.DataFrame(rows)
    idx = "patientId" if kind == "PATIENT" else "sampleId"
    return df.pivot_table(index=idx, columns="clinicalAttributeId", values="value", aggfunc="first")


def gene_entrez(symbol: str) -> int:
    return int(_get(f"/genes/{symbol}")["entrezGeneId"])


def idh_mutations(study_id: str) -> tuple[pd.DataFrame, list[str]]:
    """Devuelve (mutaciones en IDH1/IDH2, pacientes secuenciados) del estudio."""
    profiles = _get(f"/studies/{study_id}/molecular-profiles")
    mut = [p["molecularProfileId"] for p in profiles if p.get("molecularAlterationType") == "MUTATION_EXTENDED"]
    if not mut:
        raise RuntimeError(f"{study_id}: sin perfil de mutaciones")
    lists = _get(f"/studies/{study_id}/sample-lists")
    seq = [s["sampleListId"] for s in lists if s["sampleListId"].endswith("_sequenced")]
    if not seq:
        raise RuntimeError(f"{study_id}: sin lista de muestras secuenciadas")
    sample_ids = _get(f"/sample-lists/{seq[0]}/sample-ids")
    patients = sorted({s[:12] for s in sample_ids})  # TCGA-XX-XXXX-01 -> TCGA-XX-XXXX
    genes = [gene_entrez("IDH1"), gene_entrez("IDH2")]
    rows = _post(f"/molecular-profiles/{mut[0]}/mutations/fetch",
                 {"sampleListId": seq[0], "entrezGeneIds": genes}, projection="SUMMARY")
    return pd.DataFrame(rows), patients
