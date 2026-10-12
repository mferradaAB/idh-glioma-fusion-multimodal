"""Inicialización del entorno: semillas, GPU y corrección de libcusolver.

Uso, en la primera celda de cada notebook:

    from tesis.env import init
    tf = init()                 # con TensorFlow
    init(use_tf=False)          # notebooks sin TensorFlow (datos, EDA, estadística)

Si el notebook ya importó TensorFlow antes de llamar a init(), reinicia el kernel.
"""
from __future__ import annotations

import ctypes
import glob
import os
import random
import site

import numpy as np
import pandas as pd

from .config import load_config

# pandas 3 usa PyArrow para columnas de texto si está instalado. Si el pyarrow del
# entorno queda incompleto o desincronizado (p. ej. tras instalar/quitar un paquete
# que lo trae como dependencia transitiva, como idc-index), operaciones tan básicas
# como value_counts() fallan con ModuleNotFoundError. Se desactiva para no depender
# del estado de esa librería, que este proyecto no necesita.
pd.set_option("future.infer_string", False)


def _preload_cusolver() -> bool:
    """TF 2.21 no encuentra libcusolver.so.11 por nombre; se precarga por ruta absoluta."""
    for sp in site.getsitepackages():
        pattern = os.path.join(sp, "nvidia", "cusolver", "lib", "libcusolver.so.*")
        for path in glob.glob(pattern):
            try:
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                return True
            except OSError as e:
                print(f"[env] No se pudo precargar {path}: {e}")
    return False


def init(seed: int | None = None, use_tf: bool = True, deterministic: bool = False):
    cfg = load_config()
    seed = cfg["seed"] if seed is None else seed

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
    # Caché de kernels compilados por JIT (Blackwell): evita recompilar en cada sesión.
    os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(4 * 1024**3))

    random.seed(seed)
    np.random.seed(seed)
    print(f"[env] semilla = {seed}")

    if not use_tf:
        return None

    _preload_cusolver()
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)  # fija random, numpy y TF a la vez
    if deterministic:
        tf.config.experimental.enable_op_determinism()  # más lento; usar solo si hace falta

    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError:
            pass  # ya inicializada
    print(f"[env] TensorFlow {tf.__version__} | GPUs: {len(gpus)}")
    if not gpus:
        print("[env] AVISO: sin GPU. Reinicia el kernel y revisa scripts/check_gpu.py")
    return tf
