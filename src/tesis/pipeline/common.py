"""Utilidades compartidas: configuración, semillas, rutas y logging."""
from __future__ import annotations

import argparse
import logging
import os
import random
from pathlib import Path

import numpy as np
import yaml

from ..config import project_root

LOG = logging.getLogger("idh")


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")


def load_config(path: str | os.PathLike) -> dict:
    """Carga el YAML del pipeline. Las rutas relativas se resuelven contra la raíz del proyecto,
    así el pipeline funciona igual desde cualquier directorio."""
    root = project_root()
    path = Path(path) if Path(path).exists() else root / path
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_config_path"] = str(path.resolve())
    for key in ("output_dir", "results_dir"):
        if cfg.get(key):
            cfg[key] = str(root / cfg[key])
    for c in cfg["cohorts"].values():
        for key in ("images_root", "clinical_csv"):
            c[key] = str(root / c[key])
    return cfg


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default="configs/pipeline.yaml", help="ruta al archivo YAML de configuración")
    return p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def out_dir(cfg: dict, *parts: str) -> Path:
    # los resultados (métricas, predicciones, curvas) van a results_dir; lo pesado y regenerable, a output_dir
    if parts and parts[0] == "results" and cfg.get("results_dir"):
        p = Path(cfg["results_dir"]).joinpath(*parts[1:])
    else:
        p = Path(cfg["output_dir"]).joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_device(cfg: dict):
    import torch
    want = cfg.get("features", {}).get("device", "auto")
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want)
