# Contexto del proyecto

Tesis de pregrado (Ing. Civil Informática, UCM): predicción del estado de mutación IDH en
glioma de grado 2–3 con MRI (T1c, T2, FLAIR) + edad, sexo y descriptores de realce.
Entrenamiento: UCSF-PDGM (LOO a nivel de paciente). Validación externa: BraTS-TCGA-LGG.
Backbones congelados VGG16 y ResNet50 (ImageNet). Etapa actual: **baseline unimodal (OE1 + OE2)**.

## Estructura
- `src/tesis/pipeline/` — pipeline (PyTorch); `configs/pipeline.yaml` es la fuente de verdad de sus parámetros.
- `src/tesis/` — utilidades de los notebooks 00–02 (TensorFlow, cBioPortal, exploración).
- `docs/decisiones.md` — registro de decisiones metodológicas; anotar ahí cada decisión nueva.
- Entorno con `uv`; rutas del config relativas a la raíz del proyecto.

## Pipeline (ejecutar desde la raíz; `--config` por defecto = `configs/pipeline.yaml`)
1. `uv run python -m tesis.pipeline.manifest`  → cruza imágenes y CSV clínico, criterios de inclusión
2. `uv run python -m tesis.pipeline.preprocess`  → cortes 2D (k, 3, 224, 224) + descriptores de realce
3. `uv run python -m tesis.pipeline.features`  → features con backbone congelado (+ vistas aumentadas)
4. `uv run python -m tesis.pipeline.train_baseline` → LOO + validación externa, métricas con IC 95 %
5. `uv run python -m tesis.pipeline.compare a.csv b.csv` → DeLong + McNemar + Holm (para OE4)

Los notebooks `03_cohortes`, `04_preprocesamiento` y `05_baseline_unimodal` ejecutan estos mismos pasos
(vía `run(cfg)` / `run_all(cfg)` de cada módulo) y generan tablas y figuras con `tesis.pipeline.viz`.
La lógica va en `src/`, nunca copiada en el notebook.

Salidas: `data/processed/{manifest,slices,features,descriptors}` (fuera de git) y `results/metrics/`.
Datos: `data/raw/UCSF-PDGM-v5`, `data/interim/UCSF-PDGM-metadata_v5.csv`, `data/raw/BraTS-TCGA-LGG`,
`results/tables/cohorte_brats_lgg.csv` (generado por `notebooks/01_conteo_cohorte.ipynb`).

## Estado (2026-10-22)
- Pipeline completo (pasos 1–5) probado de punta a punta con datos sintéticos
  (`tests/make_synthetic.py`, `pretrained: false`, `n_aug: 3`, `n_seeds: 1`, `bootstrap: 300`).
  El AUC de `delong_test` coincide con `sklearn.metrics.roc_auc_score`.
- Paso 1 corrido con datos reales: UCSF-PDGM 99 incluidos (75 IDH-mut / 24 IDH-wt; 396 excluidos
  por grado 4), BraTS-TCGA-LGG 65 incluidos (53 / 12). Columnas del CSV de UCSF verificadas
  contra `UCSF-PDGM-metadata_v5.csv`.
- Pasos 2–4 corridos con datos reales (13/10/2026) y **baseline fijado** el 22/10/2026 (tag `baseline-v1`,
  resultados en `docs/decisiones.md`): AUC LOO VGG16 0,726 / ResNet50 0,653; externa 0,681 / 0,643.
  No re-correr con otros parámetros para reemplazarlo; las variantes son exploración aparte.
- **Siguiente:** DeLong VGG16 vs. ResNet50; decisiones pendientes con el profesor guía (biopsia previa,
  exploración anidada, población grado 2–3, segmentación) antes de OE3.
- Convención de segmentación distinta entre cohortes: en UCSF-PDGM solo 13 de 99 pacientes tienen
  etiqueta 1 (en BraTS-TCGA-LGG, los 65), así que `et_fraction_tc` no es comparable; revisar antes de OE3.

## Decisiones metodológicas (no cambiar sin discutir)
- Hiperparámetros fijados a priori; nada se ajusta mirando el LOO ni la cohorte externa.
- Estandarización y pesos de clase se calculan dentro de cada fold (solo entrenamiento).
- Probabilidad del paciente = promedio de sus cortes; métricas siempre a nivel de paciente.
- Pacientes sin edad o sexo se excluyen también del baseline, para que todos los modelos
  se comparen sobre los mismos pacientes.
- Etiqueta 1 = IDH-mutante. Métricas principales: AUC y F1 macro (clases desbalanceadas ~3:1).

## Inconsistencias del anteproyecto ya señaladas al estudiante
1. Jiang, Zanazzi y Hassanpour (2021) usa histopatología (WSI), no MRI; está citado como fusión MRI + clínica.
2. UCSF-PDGM gradúa con WHO CNS 2021 y TCGA-LGG con gradación histológica: "grado 2–3" no es la misma población.
3. OE1 menciona T1, T1c, T2, FLAIR; la propuesta usa solo T1c, T2, FLAIR.
4. "Ajuste de hiperparámetros" + LOO sin anidar sesga la estimación.
5. Falta criterio sobre "Biopsy prior to imaging" (`exclude_prior_biopsy` en config).
6. Comparaciones múltiples → corrección de Holm.

## Reglas del proyecto
Asistente académico: no inventar autores, referencias, datos ni resultados; señalar
inconsistencias antes de continuar; estilo académico en español.
