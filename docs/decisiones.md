# Registro de decisiones

Anota cada decisión con fecha, alternativas consideradas y motivo. Sirve directamente para la sección de metodología.

## Pendientes
- [X] Cómo alimentar VGG16 (3 canales): ¿T1c+T2+FLAIR? ¿una secuencia por experimento?
- [X] Selección de cortes 2D → 10 cortes axiales de mayor área tumoral (ver 12/10/2026)
- [X] Agregación de predicciones por paciente → promedio de probabilidades de sus cortes
- [X] Protocolo de validación → leave-one-out en UCSF-PDGM + validación externa en BraTS-TCGA-LGG
- [X] Manejo del desbalance de clases → pesos de clase por paciente, calculados dentro de cada fold
- [X] Pruebas de significancia → IC 95 % por bootstrap estratificado, DeLong, McNemar, corrección de Holm
- [ ] ¿Excluir pacientes con biopsia previa a la imagen? (`exclude_prior_biopsy` en `configs/pipeline.yaml`; hoy `false`). En UCSF-PDGM grado 2–3 son 9 de 99. **Discutir con el profesor guía.**
- [ ] "Grado 2–3" no es la misma población en ambas cohortes: UCSF-PDGM gradúa con WHO CNS 2021 y TCGA-LGG con gradación histológica. Declararlo como limitación o redefinir el criterio.
- [ ] Las segmentaciones no usan la misma convención: en UCSF-PDGM solo 13 de 99 pacientes tienen etiqueta 1 (el tumor no realzante queda dentro de la etiqueta 2), en BraTS-TCGA-LGG la tienen los 65. `et_fraction_tc` no es comparable entre cohortes; definir qué descriptores de realce se usan en OE3.
- [ ] Correcciones al anteproyecto: (a) Jiang, Zanazzi y Hassanpour (2021) usa histopatología (WSI), no MRI; (b) OE1 menciona T1, T1c, T2, FLAIR y la propuesta usa T1c, T2, FLAIR; (c) "ajuste de hiperparámetros" con LOO sin anidar sesga la estimación.

## Entorno (fijado 2026-09-21)
| Componente | Versión |
|---|---|
| Python | 3.12.14 |
| TensorFlow / Keras | 2.21.0 / 3.15.1 |
| CUDA runtime (pip) | 12.9.79 |
| cuDNN (pip) | 9.26 |
| Driver NVIDIA | 615.71.09 |
| GPU | RTX 5060 (cc 12.0, kernels por JIT desde PTX) |
| PyTorch / torchvision (agregado 2026-10-12) | 2.14.1+cu130 / 0.29.1+cu130 |

## Decisiones tomadas
(fecha — decisión — alternativas — motivo)

28/09/2026 - slice_selection: "max_tumor_area" - no hay - ningun paciente dio voxel = 0 en el tumor

28/09/2026 - canales a ocupar [t1c, t2, flair] - no hay - como es la estructura sin nada del cerebro no da la suficiente informacion del tumor

12/10/2026 - cambio de diseño: entrenamiento en UCSF-PDGM (grado 2–3) con leave-one-out a nivel de paciente y BraTS-TCGA-LGG solo como validación externa - k-fold (5) dentro de BraTS-TCGA-LGG - BraTS-TCGA-LGG tiene 65 pacientes y 12 IDH-wildtype, insuficiente para entrenar y evaluar; reemplaza `validation.n_splits: 5`

12/10/2026 - 10 cortes axiales por paciente (los de mayor área tumoral, mínimo 50 vóxeles de tumor) - un único corte de máxima área (decisión del 28/09/2026) - más muestras por paciente; la probabilidad del paciente es el promedio de sus cortes y las métricas se calculan siempre a nivel de paciente

12/10/2026 - backbones congelados VGG16 y ResNet50 (ImageNet) con features precalculadas y cabeza MLP; implementación en PyTorch (`src/tesis/pipeline/`) - fine-tuning; TensorFlow/Keras - el LOO solo reentrena la cabeza, viable en una GPU de 8 GB; el código del baseline ya estaba escrito en PyTorch. TensorFlow sigue instalado para los notebooks 00–02

12/10/2026 - hiperparámetros fijados a priori (`configs/pipeline.yaml`), sin ajuste mirando el LOO ni la cohorte externa - búsqueda de hiperparámetros - con LOO sin anidar el ajuste sesga la estimación

12/10/2026 - estandarización de features y pesos de clase calculados dentro de cada fold, solo con pacientes de entrenamiento - calcularlos sobre toda la cohorte - evitar fuga de información

12/10/2026 - pacientes sin edad o sexo se excluyen también del baseline - excluirlos solo de los modelos con rama clínica - que todos los modelos se comparen sobre los mismos pacientes (en los datos reales no excluye a nadie)

12/10/2026 - etiqueta 1 = IDH-mutante; métricas principales AUC y F1 macro - accuracy - clases desbalanceadas (~3:1)

12/10/2026 - se descartan los 6 estudios de seguimiento de UCSF-PDGM (`_FUnnnd`, carpetas y filas del CSV) - no hay - no son la MRI preoperatoria; los 6 son grado 4, así que no cambian la cohorte

12/10/2026 - `IDH2 p.Arg172Trp` e `IDH1 p.Arg132His` cuentan como IDH-mutante (se agregó `arg132|arg172` a `mutant_regex`) - no hay - el patrón original solo reconocía la notación de una letra (R132/R172) y habría excluido a 2 pacientes mutantes como "IDH no interpretable"

### Cohortes resultantes (paso 1 del pipeline, 12/10/2026)
| Cohorte | Incluidos | IDH-mutante | IDH-wildtype | Excluidos |
|---|---|---|---|---|
| UCSF-PDGM (entrenamiento) | 99 de 495 | 75 | 24 | 396 por grado 4 |
| BraTS-TCGA-LGG (externa) | 65 de 65 | 53 | 12 | 0 |

En BraTS-TCGA-LGG, 62 de 65 segmentaciones son `GlistrBoost_ManuallyCorrected`; las 3 restantes son `GlistrBoost` sin corrección manual.

22/10/2026 - se fija como baseline unimodal (OE1 + OE2) el resultado de los pasos 2–4 corridos con datos reales el 13/10/2026, con `configs/pipeline.yaml` sin cambios (sha256 `8b6cbb8b…13faf6`, tag git `baseline-v1`) - re-correr con otros hiperparámetros hasta mejorar el AUC - los hiperparámetros se fijaron a priori; los resultados ya se vieron, así que cualquier variante posterior debe declararse como exploración (idealmente con LOO anidado) y compararse contra esta referencia, no reemplazarla

### Resultados del baseline unimodal (fijados 22/10/2026)
Umbral 0,5; métricas a nivel de paciente; IC 95 % por bootstrap estratificado (2000 remuestreos). Detalle en `results/metrics/{vgg16,resnet50}/baseline/` y `results/tables/baseline_metricas.csv`.

| Backbone | Evaluación | n (mut / wt) | AUC [IC 95 %] | F1 macro [IC 95 %] | Acc. balanceada | Sens. | Esp. |
|---|---|---|---|---|---|---|---|
| VGG16 | LOO UCSF-PDGM | 75 / 24 | 0,726 [0,596–0,834] | 0,668 [0,559–0,773] | 0,655 | 0,893 | 0,417 |
| VGG16 | Externa BraTS-TCGA-LGG | 53 / 12 | 0,681 [0,517–0,835] | 0,567 [0,442–0,697] | 0,586 | 0,755 | 0,417 |
| ResNet50 | LOO UCSF-PDGM | 75 / 24 | 0,653 [0,508–0,788] | 0,624 [0,516–0,739] | 0,613 | 0,893 | 0,333 |
| ResNet50 | Externa BraTS-TCGA-LGG | 53 / 12 | 0,643 [0,431–0,840] | 0,574 [0,452–0,707] | 0,608 | 0,717 | 0,500 |

Con el umbral de Youden elegido solo sobre el LOO (VGG16: 0,614; ResNet50: 0,621), la cohorte externa queda en F1 macro 0,539, sensibilidad 0,660 y especificidad 0,500 para ambos backbones. Pendiente: comparar VGG16 vs. ResNet50 con DeLong + McNemar (`tesis.pipeline.compare`).
