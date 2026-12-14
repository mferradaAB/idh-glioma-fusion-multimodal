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
- [ ] Validar con el profesor guía la familia de comparaciones de OE4 y el diseño de interpretabilidad de OE5 (ver sus secciones más abajo).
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

### OE3 – Modelos multimodales (pre-especificados el 22/10/2026, antes de correr con datos reales)

22/10/2026 - estrategia de fusión: dos variantes de fusión intermedia, *single-level* (ramas de imagen y tabular concatenadas una vez) y *attention-based* (la rama tabular genera pesos sigmoides por canal sobre la representación de imagen) - fusión temprana (concatenar features en una sola cabeza); fusión tardía / stacking - en la temprana, 6 variables tabulares quedan diluidas entre 512–2048 features de imagen; la tardía necesita LOO anidado para no filtrar información (99 × 98 entrenamientos). Las dos intermedias se entrenan una vez por fold, como el baseline

22/10/2026 - variables tabulares: edad, sexo (M = 1), log(1 + volumen tumoral), log(1 + volumen de realce), fracción de realce sobre el tumor completo y presencia de realce - solo edad y sexo, posponiendo los descriptores hasta resolver la segmentación - decisión del estudiante: incluirlos y declarar como limitación que la convención de segmentación difiere entre cohortes (con realce: 24 % en UCSF-PDGM vs. 69 % en BraTS-TCGA-LGG). Los volúmenes van en logaritmo por su asimetría

22/10/2026 - se excluye `et_fraction_tc` - incluirlo - depende de la etiqueta 1, que en UCSF-PDGM solo tienen 13 de 99 pacientes por convención de anotación: dentro de la cohorte de entrenamiento mide un artefacto, no biología

22/10/2026 - hiperparámetros de la fusión: rama de imagen y entrenamiento idénticos al baseline (`train`: Linear(D→256) + ReLU + dropout 0,5, AdamW lr 1e-3, weight decay 1e-3, 40 épocas, 3 semillas, pesos de clase y por paciente); rama tabular Linear(6→16) + ReLU; estandarización tabular por paciente dentro de cada fold - ajustarlos - que la única diferencia con el baseline sea la información tabular; 16 es pequeño a propósito (6 variables de entrada, 24 IDH-wildtype)

22/10/2026 - se agrega un modelo de referencia solo clínico (regresión logística L2, C = 1, pesos de clase balanceados, mismas 6 variables) - comparar la fusión solo contra el baseline de imagen - la edad por sí sola separa las clases (mediana 37 vs. 57 años en UCSF-PDGM); sin esta referencia no se puede saber si la imagen aporta información más allá de lo clínico. La comparación que responde la pregunta de la tesis es fusión vs. solo clínico

22/10/2026 - código validado de punta a punta con datos sintéticos antes de correr con datos reales (`train_fusion.py`, `compare.py` sobre sus salidas)

### OE4 – Comparación cuantitativa con validación interna y externa (fijada el 22/10/2026)

Se fija **después** de ver los resultados de OE3 y su comparación preliminar (notebook 06, sección G). Para no elegir comparaciones según sus p-valores, la familia se define por pregunta de investigación y **amplía** la del preliminar (10 → 13 por evaluación), lo que con Holm solo puede volver más conservadas las conclusiones. Diseño propuesto por el estudiante; **pendiente de validar con el profesor guía**.

22/10/2026 - familia de comparaciones pareadas (DeLong para AUC y McNemar exacto al umbral 0,5), 13 por evaluación: (P1) VGG16 vs. ResNet50 en el baseline; (P2) baseline vs. clínico, por backbone (2); (P3) cada fusión vs. clínico (4), que es la pregunta central de la tesis; (P4) cada fusión vs. su baseline (4); (P5) *attention* vs. *single-level*, por backbone (2) - Holm sobre las 26 comparaciones juntas; corregir solo la pregunta central - la evaluación interna (LOO) y la externa responden preguntas distintas (rendimiento estimado vs. generalización a otra institución), así que Holm se aplica por separado dentro de cada una, igual que en el preliminar. La conclusión principal se apoya en DeLong; McNemar es secundario

22/10/2026 - brecha de generalización por modelo: AUC LOO − AUC externa, con IC 95 % por bootstrap independiente en cada cohorte (pacientes distintos, no pareado) - prueba de hipótesis - es descriptiva: el cambio de dominio (institución, escáner, gradación y convención de segmentación) no se puede separar del sobreajuste con estos datos

22/10/2026 - Brier score como métrica secundaria de calibración, solo descriptiva - no reportar calibración - el modelo *attention* entrega probabilidades extremas (cercanas a 0 o 1) y el AUC no detecta ese problema; no entra en las pruebas para no agrandar la familia

### OE5 – Interpretabilidad de los modelos multimodales (pre-especificada el 22/10/2026, antes de correr con datos reales)

Diseño propuesto por el estudiante; **pendiente de validar con el profesor guía**. Todos los análisis son descriptivos (sin p-valores): la incertidumbre se informa con IC 95 % por bootstrap pareado o con la dispersión entre permutaciones.

22/10/2026 - modelos interpretados: las dos fusiones con ambos backbones (objetivo del OE5); el baseline de imagen como referencia para los análisis de imagen y el modelo clínico como referencia para la importancia de variables - interpretar solo las fusiones - sin referencia no se puede saber si lo que se observa es propio de la fusión

22/10/2026 - dónde se interpreta: (a) en el LOO, con el modelo de cada fold reentrenado con las mismas semillas, que reproduce exactamente las predicciones guardadas (comprobado en un fold: 0,9999971 vs. 0,9999971), y (b) en la cohorte externa, con el modelo final - interpretar solo un modelo entrenado con toda la cohorte - así las interpretaciones del LOO corresponden a predicciones fuera de muestra, igual que las métricas

22/10/2026 - ablación de modalidad: la entrada estandarizada de imagen (o la tabular) se reemplaza por 0, que es la media del entrenamiento del fold; se informa el ΔAUC con IC por bootstrap pareado - reentrenar sin la modalidad - reentrenar responde otra pregunta (cuánto se puede lograr sin ella); la ablación mide cuánto se apoya en ella el modelo ya entrenado

22/10/2026 - descomposición del logit de las fusiones: como la capa de salida es lineal, logit = w_img · h_img + w_tab · h_tab + b de forma exacta; se informa el AUC de cada término por separado. En *attention*, el término de imagen ya incluye la modulación clínica de la compuerta, y así se declara - SHAP sobre el modelo completo - la descomposición es exacta y no requiere supuestos ni una distribución de referencia

22/10/2026 - importancia por permutación de cada variable tabular: el valor del paciente se reemplaza por el de otro paciente de la misma cohorte (30 permutaciones), y se informa el ΔAUC medio y su desviación estándar; mismo procedimiento para el modelo clínico - coeficientes o SHAP - es agnóstica al modelo, así que permite comparar el clínico con las fusiones en la misma escala

22/10/2026 - oclusión por secuencia: el canal T1c, T2 o FLAIR del corte se pone en 0 (valor del fondo) antes del backbone y se informa el ΔAUC con IC por bootstrap pareado - permutar la secuencia entre pacientes - la permutación mezcla anatomías distintas en un mismo corte. Limitación declarada: la imagen ocluida queda fuera de la distribución de entrenamiento

22/10/2026 - Grad-CAM (Selvaraju et al., 2017) sobre la última capa convolucional (VGG16: conv5_3 con su ReLU, 14 × 14; ResNet50: salida de layer4, 7 × 7). El objetivo es el logit promedio de las semillas, con el signo de la clase predicha para el paciente (umbral 0,5). Métrica: fracción de la energía del mapa dentro del tumor completo (segmentación > 0), comparada con la fracción del área que ocupa el tumor (enriquecimiento = energía / área); por paciente, promedio de sus cortes, separando aciertos y errores - solo figuras de ejemplo - las figuras sueltas se pueden elegir a conveniencia; la métrica resume a todos los pacientes

22/10/2026 - prueba de cordura de Grad-CAM (Adebayo et al., 2018): se repite el mapa con cabezas de igual arquitectura sin entrenar y se informa la correlación de Spearman con el mapa del modelo entrenado. Si es alta, el mapa refleja al backbone de ImageNet y no lo que aprendió el modelo IDH, y así se declara

22/10/2026 - compuerta del modelo *attention*: pesos por paciente del modelo final en ambas cohortes; se informa su variabilidad entre pacientes y la correlación de su primera componente principal con cada variable tabular y con la clase. Se analiza cada semilla por separado - promediar entre folds o semillas - las 256 unidades ocultas no se corresponden entre modelos entrenados por separado

10/11/2026 - **complemento post hoc de Grad-CAM** (agregado DESPUÉS de ver los resultados; no reemplaza la métrica pre-especificada): (a) fracción de la energía del mapa que cae fuera del cerebro; (b) enriquecimiento medido dentro del cerebro = media(energía en tumor / energía en cerebro) / media(área del tumor / área del cerebro); (c) IC 95 % por bootstrap de pacientes para ambos enriquecimientos. Se calcula desde los mapas guardados (`gradcam_*.npz`), sin reentrenar (`interpret --solo-resumen`; salida `results/metrics/interpret/gradcam_cerebro.csv`) - dejar solo el enriquecimiento sobre el corte completo - el fondo ocupa cerca de la mitad del corte (47–48 %) y los mapas ponen ahí entre 39 % y 61 % de su energía (ResNet50 más que el fondo, VGG16 menos); como el área de referencia del enriquecimiento pre-especificado incluye ese fondo, no distingue "evita el fondo" de "prefiere el tumor dentro del cerebro"; además, el diseño de OE5 pide informar la incertidumbre y la tabla de Grad-CAM no tenía IC. Se mantienen sin cambios la capa, el objetivo y el método (cambiarlos después de ver los mapas sería ajustar a conveniencia)

22/10/2026 - atención sobre cortes (*attention-based MIL*; Ilse, Tomczak y Welling, 2018) queda fuera por ahora - agregarla como modelo adicional - cambia la agregación por promedio de cortes (decisión metodológica fijada); se discutirá con el profesor guía

### Análisis exploratorio post hoc: modelos sin la edad (11/11/2026)

Pedido por el profesor guía **después** de ver los resultados de OE5 (la edad domina la importancia por permutación y la compuerta de *attention* se correlaciona con la edad, Spearman 0,77–0,96). Es exploratorio: **no reemplaza** los modelos principales de OE3/OE4 ni entra en la familia de comparaciones de OE4.

11/11/2026 - se reentrenan el modelo clínico y las cuatro fusiones (*single-level* y *attention* × VGG16 y ResNet50) **sin la variable `age`** (5 variables tabulares; la rama tabular pasa a Linear(5→16)). Todo lo demás es idéntico: mismos pacientes, LOO, semillas, hiperparámetros y validación externa. Los baselines de imagen no se reentrenan (nunca usaron la edad). Configuración: `configs/pipeline_sin_edad.yaml` (copia de `configs/pipeline.yaml` que solo cambia `fusion.tabular` y `results_dir`); resultados en `results/metrics_sin_edad/`, sin tocar `results/metrics/` - quitar la edad solo al predecir con los modelos ya entrenados - eso ya lo mide la importancia por permutación (OE5, sección D) y responde cuánto depende de la edad el modelo actual; reentrenar responde si, sin la edad, el modelo aprende a apoyarse en otra información (imagen, volúmenes)

11/11/2026 - comparación (`notebooks/09_exploraciones_post_hoc.ipynb`, sección A): (A) cada modelo con edad vs. el mismo sin edad y (B) cada fusión sin edad vs. el baseline de imagen de su backbone, ambas pareadas sobre los mismos pacientes con la diferencia de AUC e IC 95 % por DeLong, por separado en el LOO y en la cohorte externa. Los p-valores se informan solo como referencia, sin corrección por multiplicidad ni lectura confirmatoria - incluir estas comparaciones en la familia de OE4 con Holm - la familia de OE4 se fijó antes; agregarle comparaciones decididas después de ver los resultados la alteraría

Resultados (11/11/2026; tabla `results/tables/sin_edad_comparaciones.csv`, generada por el notebook 09; log en `results/metrics_sin_edad/train.log`):

| Modelo | AUC LOO con → sin edad (Δ [IC 95 % DeLong]) | AUC externa con → sin edad (Δ [IC 95 %]) |
|---|---|---|
| Clínico | 0,863 → 0,488 (0,375 [0,236–0,514]) | 0,698 → 0,825 (−0,127 [−0,345–0,090]) |
| ResNet50 *single-level* | 0,690 → 0,647 (0,043 [−0,002–0,089]) | 0,643 → 0,598 (0,045 [−0,019–0,108]) |
| ResNet50 *attention* | 0,843 → 0,668 (0,175 [0,088–0,262]) | 0,664 → 0,605 (0,059 [−0,044–0,162]) |
| VGG16 *single-level* | 0,757 → 0,725 (0,032 [0,008–0,056]) | 0,693 → 0,665 (0,028 [−0,028–0,084]) |
| VGG16 *attention* | 0,856 → 0,737 (0,119 [0,050–0,188]) | 0,764 → 0,689 (0,075 [−0,050–0,201]) |

- Sin edad, las cuatro fusiones quedan prácticamente iguales a su baseline de imagen (|Δ| ≤ 0,045, todos los IC cruzan 0) y desaparece la ventaja de *attention* sobre *single-level*: la ventaja de las fusiones con lo clínico venía de la edad; las otras 5 variables no le agregan nada a la imagen.
- El clínico sin edad cae al azar en el LOO (0,488) pero da 0,825 [0,691–0,960] en la externa. AUC univariada de `wt_volume_log`: 0,62 en UCSF-PDGM vs. 0,81 en BraTS-TCGA-LGG (mayor volumen → más IDH-mutante); la edad separa menos en la externa (0,65 vs. 0,88, invirtiendo el signo). No se interpreta como que el clínico sin edad sea mejor: el LOO no muestra señal y la diferencia entre cohortes puede deberse a la convención de segmentación (ver OE3, 22/10/2026), así que se informa como observación que motiva cautela con los descriptores volumétricos.

### Análisis exploratorio post hoc: backbone médico MedSigLIP (11/11/2026)

Pedido por el profesor guía después de ver OE5 (la imagen aporta poco y Grad-CAM casi no cae en el tumor): probar un modelo específico de imagen médica, MedGemma. Exploratorio: **no reemplaza** a `baseline-v1` ni entra en la familia de OE4.

11/11/2026 - se usa como tercer backbone congelado el **codificador de imagen de MedGemma, MedSigLIP-448** (`google/medsiglip-448`, ViT de ~400M parámetros, D = 1152, pooling por atención propio del modelo), en vez del modelo MedGemma completo - usar MedGemma 4B completo (genera texto) - el pipeline necesita un extractor de features por corte para la misma cabeza MLP, LOO y fusiones; MedSigLIP es exactamente el codificador que usa MedGemma. Declarado: según su ficha, MedSigLIP se adaptó con radiografía de tórax, dermatología, fondo de ojo e histopatología (la MRI se agregó en MedGemma 1.5 al entrenar el modelo de lenguaje, no el codificador)

11/11/2026 - entrada idéntica a la de VGG16/ResNet50: los mismos cortes de 224 × 224 (T1c, T2, FLAIR como R, G, B) y la misma aumentación, llevados a 448 × 448 por interpolación bilineal y normalizados como SigLIP (media 0,5, DE 0,5); inferencia en bfloat16 en GPU. Cabeza, fusiones e hiperparámetros sin cambios (`configs/pipeline_medsiglip.yaml`; solo cambian `features.backbones`, `features.batch_size` y `results_dir`). Resultados en `results/metrics_medsiglip/` - repreprocesar los cortes a 448 × 448 - así la única diferencia con los otros backbones es el preentrenamiento. Grad-CAM no aplica (ViT sin capa convolucional), así que OE5 no se extiende a este backbone

Resultados (11/11/2026; `results/metrics_medsiglip/`, comparaciones y análisis edad vs. imagen en `notebooks/09_exploraciones_post_hoc.ipynb`, sección B (tablas `results/tables/medsiglip_*.csv`); hiperparámetros sin tocar, una sola corrida):

| Modelo | AUC LOO [IC 95 %] | AUC externa [IC 95 %] | Esp. LOO / externa (umbral 0,5) |
|---|---|---|---|
| Imagen MedSigLIP | 0,879 [0,787–0,948] | 0,726 [0,593–0,854] | 0,75 / 0,17 |
| Imagen VGG16 / ResNet50 (`baseline-v1`) | 0,726 / 0,653 | 0,681 / 0,643 | 0,42 / 0,42 · 0,33 / 0,50 |
| Fusión *single-level* MedSigLIP | 0,868 [0,779–0,939] | 0,709 [0,568–0,843] | |
| Fusión *attention* MedSigLIP | 0,900 [0,818–0,963] | 0,730 [0,596–0,852] | |
| Clínico (referencia) | 0,863 | 0,698 | |

- LOO: la imagen con MedSigLIP supera a la de ImageNet (ΔAUC DeLong +0,153 [0,059–0,248] vs. VGG16 y +0,226 [0,113–0,338] vs. ResNet50) y queda al nivel del modelo clínico (+0,016 [−0,096–0,127]). En la externa la ventaja sobre ImageNet se mantiene en el punto (+0,05 / +0,08) pero los IC cruzan 0.
- La señal de imagen no parece ser la edad "vista" en la imagen: dentro de cada clase la correlación probabilidad–edad es ≈ 0 en el LOO (mutantes −0,01, *wildtype* −0,05), y agregar el logit de imagen a la edad en una regresión logística sobre las predicciones fuera de muestra mejora el ajuste (razón de verosimilitud 18,8, p < 0,001; AUC 0,881 → 0,941, optimista por ajustarse en la misma muestra). Con ImageNet ese aporte no era claro (RV 2,9–3,2, p ≈ 0,07–0,09). En la externa el aporte sobre la edad no es claro (RV 2,1, p = 0,15).
- En la externa, al umbral 0,5 la especificidad cae a 0,17 (2 de 12 *wildtype*): el AUC se conserva pero las probabilidades se desplazan entre cohortes (problema de calibración/umbral por cambio de dominio).
- Las fusiones con MedSigLIP no mejoran a su propia imagen (ΔAUC −0,011 y +0,021 en LOO; IC cruzan 0) ni superan claramente al clínico.
- Análisis decidido después de ver los resultados de OE5: se lee como exploración prometedora, no como resultado confirmatorio.

