# Registro de decisiones

Anota cada decisión con fecha, alternativas consideradas y motivo. Sirve directamente para la sección de metodología.

## Pendientes
- [X] Cómo alimentar VGG16 (3 canales): ¿T1c+T2+FLAIR? ¿una secuencia por experimento?
- [ ] Selección de cortes 2D (¿máscaras tumorales? ¿cortes centrales? ¿cuántos por paciente?)
- [ ] Agregación de predicciones por paciente (media de probabilidades, voto, etc.)
- [ ] Protocolo de validación (k-fold estratificado a nivel de paciente, ¿repetido?)
- [ ] Manejo del desbalance de clases (pesos de clase, estratificación)
- [ ] Pruebas de significancia (bootstrap sobre predicciones fuera de fold, DeLong, McNemar)

## Entorno (fijado 2026-09-21)
| Componente | Versión |
|---|---|
| Python | 3.12.14 |
| TensorFlow / Keras | 2.21.0 / 3.15.1 |
| CUDA runtime (pip) | 12.9.79 |
| cuDNN (pip) | 9.26 |
| Driver NVIDIA | 615.71.09 |
| GPU | RTX 5060 (cc 12.0, kernels por JIT desde PTX) |

## Decisiones tomadas
(fecha — decisión — alternativas — motivo)

28/09/2026 - slice_selection: "max_tumor_area" - no hay - ningun paciente dio voxel = 0 en el tumor

28/09/2026 - canales a ocupar [t1c, t2, flair] - no hay - como es la estructura sin nada del cerebro no da la suficiente informacion del tumor
