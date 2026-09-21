from __future__ import annotations

from pathlib import Path

import yaml


def project_root(start: Path | None = None) -> Path:
    """Sube desde el directorio actual hasta encontrar configs/config.yaml."""
    p = (start or Path.cwd()).resolve()
    for d in [p, *p.parents]:
        if (d / "configs" / "config.yaml").exists():
            return d
    raise FileNotFoundError(f"No se encontró configs/config.yaml subiendo desde {p}")


def load_config(root: Path | str | None = None) -> dict:
    """Carga config.yaml y convierte las rutas de cfg['paths'] a Path absolutos."""
    root = Path(root) if root else project_root()
    with open(root / "configs" / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["root"] = root
    cfg["paths"] = {k: root / v for k, v in cfg["paths"].items()}
    return cfg
