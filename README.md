# Tesis: fusión multimodal MRI + datos clínicos para predicción de IDH en glioma

## Estructura
- `configs/config.yaml` — rutas centrales y resumen del diseño (lo leen los notebooks)
- `configs/pipeline.yaml` — parámetros del pipeline: cohortes, preprocesamiento, backbones, cabeza, evaluación
- `src/tesis/` — código reutilizable (importable desde los notebooks)
- `src/tesis/pipeline/` — pipeline en PyTorch: manifiesto → cortes → features → LOO + validación externa → comparación
- `tests/` — generador de cohortes sintéticas para probar el pipeline sin datos reales
- `notebooks/` — un notebook por etapa, numerados según los objetivos específicos
- `data/` — `raw/`, `interim/`, `processed/` (fuera de git) y `splits/` (versionado)
- `results/` — tablas, figuras y modelos
- `scripts/` — verificación de entorno
- `docs/` — anteproyecto y registro de decisiones

## Convenciones
1. La lógica reutilizable vive en `src/`, no se copia entre notebooks.
2. Primera celda de cada notebook: `from tesis.env import init; tf = init()`.
3. Entrenamiento en UCSF-PDGM (grado 2–3) con leave-one-out a nivel de paciente; BraTS-TCGA-LGG es solo validación externa. Todos los modelos se evalúan sobre los mismos pacientes (los del manifiesto).
4. Las decisiones metodológicas se anotan en `docs/decisiones.md`.

## Pipeline del baseline
La forma habitual de correrlo es desde los notebooks, que llaman al código de `src/tesis/pipeline/` y muestran tablas y figuras:

| Notebook | Paso | Qué muestra |
|---|---|---|
| `03_cohortes.ipynb` | manifiesto | flujo de inclusión, balance de clases, edad y sexo por cohorte |
| `04_preprocesamiento.ipynb` | cortes 2D + descriptores | los cortes que ve el backbone, descriptores de realce |
| `05_baseline_unimodal.ipynb` | features + LOO + externa | métricas con IC 95 %, ROC, probabilidades por paciente, matrices de confusión, DeLong/McNemar |

Los mismos pasos se pueden lanzar por terminal (útil para corridas largas), desde la raíz del proyecto; usa `configs/pipeline.yaml` por defecto (`--config` para otro archivo):

```
uv run python -m tesis.pipeline.manifest         # cohortes y criterios de inclusión
uv run python -m tesis.pipeline.preprocess       # cortes 2D + descriptores de realce
uv run python -m tesis.pipeline.features         # features con backbone congelado
uv run python -m tesis.pipeline.train_baseline   # LOO + validación externa
uv run python -m tesis.pipeline.compare a.csv b.csv   # DeLong + McNemar + Holm
```

Lo pesado y regenerable (manifiestos, cortes, features) queda en `data/processed/`, fuera de git; las métricas, predicciones por paciente y curvas ROC, en `results/metrics/`. El CSV clínico de BraTS-TCGA-LGG es `results/tables/cohorte_brats_lgg.csv`, generado por `notebooks/01_conteo_cohorte.ipynb`.

## Entorno
Gestionado con `uv`. `uv sync` recrea el entorno a partir de `uv.lock`. Incluye TensorFlow (notebooks 00–02) y PyTorch (pipeline).
