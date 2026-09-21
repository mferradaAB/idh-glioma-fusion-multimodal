# Tesis: fusión multimodal MRI + datos clínicos para predicción de IDH en glioma

## Estructura
- `configs/config.yaml` — parámetros y rutas centrales (semilla, tamaño de imagen, validación...)
- `src/tesis/` — código reutilizable (importable desde los notebooks)
- `notebooks/` — un notebook por etapa, numerados según los objetivos específicos
- `data/` — `raw/`, `interim/`, `processed/` (fuera de git) y `splits/` (versionado)
- `results/` — tablas, figuras y modelos
- `scripts/` — verificación de entorno
- `docs/` — anteproyecto y registro de decisiones

## Convenciones
1. La lógica reutilizable vive en `src/`, no se copia entre notebooks.
2. Primera celda de cada notebook: `from tesis.env import init; tf = init()`.
3. Las particiones se definen una vez (`data/splits/`) y las usan las tres arquitecturas.
4. Las decisiones metodológicas se anotan en `docs/decisiones.md`.

## Entorno
Gestionado con `uv`. `uv sync` recrea el entorno a partir de `uv.lock`.
