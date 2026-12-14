# Tesis: fusión multimodal MRI + datos clínicos para predicción de IDH en glioma

Autor: Martin Alfonso Ferrada Barahona

## Estructura
- `configs/config.yaml` — rutas centrales y resumen del diseño (lo leen los notebooks)
- `configs/pipeline.yaml` — parámetros del pipeline: cohortes, preprocesamiento, backbones, cabeza, evaluación
- `src/tesis/` — código reutilizable (importable desde los notebooks)
- `src/tesis/pipeline/` — pipeline en PyTorch: manifiesto → cortes → features → LOO + validación externa (baseline y fusión) → comparación → interpretabilidad
- `tests/` — generador de cohortes sintéticas para probar el pipeline sin datos reales
- `notebooks/` — un notebook por etapa, numerados según los objetivos específicos
- `data/` — `raw/`, `interim/`, `processed/` (fuera de git) y `splits/` (versionado)
- `results/` — tablas, figuras y modelos
- `scripts/` — verificación de entorno
- `docs/` — registro de decisiones metodológicas

## Convenciones
1. La lógica reutilizable vive en `src/`, no se copia entre notebooks.
2. Primera celda de cada notebook: `from tesis.env import init; tf = init()`.
3. Entrenamiento en UCSF-PDGM (grado 2–3) con leave-one-out a nivel de paciente; BraTS-TCGA-LGG es solo validación externa. Todos los modelos se evalúan sobre los mismos pacientes (los del manifiesto).
4. Las decisiones metodológicas se anotan en `docs/decisiones.md`.

## Pipeline
La forma habitual de correrlo es desde los notebooks, que llaman al código de `src/tesis/pipeline/` y muestran tablas y figuras:

| Notebook | Paso | Qué muestra |
|---|---|---|
| `03_cohortes.ipynb` | manifiesto | flujo de inclusión, balance de clases, edad y sexo por cohorte |
| `04_preprocesamiento.ipynb` | cortes 2D + descriptores | los cortes que ve el backbone, descriptores de realce |
| `05_baseline_unimodal.ipynb` | features + LOO + externa | métricas con IC 95 %, ROC, probabilidades por paciente, matrices de confusión, DeLong/McNemar |
| `06_fusion_multimodal.ipynb` | modelo clínico + fusiones (OE3) | métricas, ROC, probabilidades, matrices de confusión, comparación preliminar |
| `07_comparacion.ipynb` | comparación (OE4) | familia pre-especificada DeLong/McNemar + Holm, brecha de generalización, calibración |
| `08_interpretabilidad.ipynb` | interpretabilidad (OE5) | ablación, oclusión por secuencia, permutación, Grad-CAM, compuerta |
| `09_exploraciones_post_hoc.ipynb` | análisis post hoc | fusión sin edad (`configs/pipeline_sin_edad.yaml`) y backbone MedSigLIP (`configs/pipeline_medsiglip.yaml`); exploratorios, no reemplazan a los modelos principales |

Los mismos pasos se pueden lanzar por terminal (útil para corridas largas), desde la raíz del proyecto; usa `configs/pipeline.yaml` por defecto (`--config` para otro archivo):

```
uv run python -m tesis.pipeline.manifest         # cohortes y criterios de inclusión
uv run python -m tesis.pipeline.preprocess       # cortes 2D + descriptores de realce
uv run python -m tesis.pipeline.features         # features con backbone congelado
uv run python -m tesis.pipeline.train_baseline   # LOO + validación externa
uv run python -m tesis.pipeline.train_fusion     # modelo clínico + fusiones (OE3)
uv run python -m tesis.pipeline.compare          # familia de comparaciones de OE4 (o: compare a.csv b.csv)
uv run python -m tesis.pipeline.interpret        # interpretabilidad (OE5), ~30 min en GPU
```

Lo pesado y regenerable (manifiestos, cortes, features) queda en `data/processed/`, fuera de git; las métricas, predicciones por paciente y curvas ROC, en `results/metrics/`. El CSV clínico de BraTS-TCGA-LGG es `results/tables/cohorte_brats_lgg.csv`, generado por `notebooks/01_conteo_cohorte.ipynb`.

## Datos
Las imágenes y los datos clínicos **no se incluyen en este repositorio**. Son públicos y se descargan de The Cancer Imaging Archive (TCIA, https://www.cancerimagingarchive.net), sujetos a sus términos de uso:

| Cohorte | Uso | Colección TCIA | Dónde va |
|---|---|---|---|
| UCSF-PDGM (v5) | entrenamiento, LOO | UCSF-PDGM, DOI [10.7937/tcia.bdgf-8v37](https://doi.org/10.7937/tcia.bdgf-8v37) | NIfTI en `data/raw/UCSF-PDGM-v5/`; CSV clínico en `data/interim/UCSF-PDGM-metadata_v5.csv` |
| BraTS-TCGA-LGG | validación externa | BraTS-TCGA-LGG, DOI [10.7937/K9/TCIA.2017.GJQ7R0EF](https://doi.org/10.7937/K9/TCIA.2017.GJQ7R0EF) | NIfTI en `data/raw/BraTS-TCGA-LGG/` |

El estado IDH de BraTS-TCGA-LGG se obtiene de cBioPortal (estudios `lgg_tcga` y `lgg_tcga_pan_can_atlas_2018`) con `notebooks/01_conteo_cohorte.ipynb`; el resultado ya está versionado en `results/tables/cohorte_brats_lgg.csv`. Las rutas y los nombres de columna esperados están en `configs/pipeline.yaml`.

## Reproducir los resultados
1. `uv sync`
2. Ubicar los datos como se indica arriba.
3. Correr los notebooks 03 → 08 en orden (o los comandos de terminal de la sección *Pipeline*).

Semilla fija (`seed: 42`) e hiperparámetros fijados a priori en `configs/pipeline.yaml`; las decisiones metodológicas, con fecha, están en `docs/decisiones.md`. Los resultados reportados en la tesis están en `results/metrics/` (predicciones por paciente, métricas con IC 95 %) y `results/figures/`. Los notebooks se versionan sin salidas (`nbstripout`).

El backbone MedSigLIP del análisis post hoc requiere además el paquete `transformers` (no incluido en `pyproject.toml`) y aceptar los términos del modelo `google/medsiglip-448` en Hugging Face.

## Entorno
Gestionado con `uv`. `uv sync` recrea el entorno a partir de `uv.lock`. Incluye TensorFlow (notebooks 00–02) y PyTorch (pipeline).

## Licencia
El código se distribuye bajo licencia MIT (ver `LICENSE`). Los datos de imagen y clínicos mantienen las licencias y términos de uso de sus fuentes (TCIA, cBioPortal).
