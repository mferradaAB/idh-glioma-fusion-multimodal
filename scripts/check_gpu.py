"""
Verificación del entorno de entrenamiento (TensorFlow + GPU + VGG16).

Uso:
    python check_gpu.py

Comprueba, en orden:
  1. Versiones de Python / TensorFlow / CUDA / cuDNN con las que se compiló TF
  2. Que el driver NVIDIA responda (nvidia-smi)
  3. Que TensorFlow detecte la GPU
  4. Que una multiplicación de matrices realmente corra en GPU (vs. CPU)
  5. Que VGG16 (ImageNet, congelada) + cabeza densa entrene en GPU

Sale con código 1 si algo crítico falla.
"""
import os
import platform
import subprocess
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")  # menos ruido en consola

import numpy as np
import tensorflow as tf


def section(title: str) -> None:
    print(f"\n{'=' * 8} {title} {'=' * 8}")


def fail(msg: str) -> None:
    print(f"[FALLO] {msg}")
    sys.exit(1)


# ---------------------------------------------------------------- 1. Versiones
section("1. Versiones")
print(f"Python       : {platform.python_version()}")
print(f"Sistema      : {platform.platform()}")
print(f"TensorFlow   : {tf.__version__}")
print(f"Keras        : {tf.keras.__version__}")
build = tf.sysconfig.get_build_info()
print(f"Build CUDA   : {build.get('is_cuda_build')}")
print(f"CUDA (build) : {build.get('cuda_version')}")
print(f"cuDNN (build): {build.get('cudnn_version')}")

# ---------------------------------------------------------------- 2. nvidia-smi
section("2. Driver NVIDIA (nvidia-smi)")
try:
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,compute_cap",
            "--format=csv",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    print(out.stdout.strip() or out.stderr.strip())
except FileNotFoundError:
    print("[AVISO] nvidia-smi no encontrado en el PATH.")
except Exception as e:  # noqa: BLE001
    print(f"[AVISO] No se pudo ejecutar nvidia-smi: {e}")

# ---------------------------------------------------------------- 3. Detección
section("3. Detección de GPU por TensorFlow")
gpus = tf.config.list_physical_devices("GPU")
print(f"GPUs detectadas: {gpus}")
if not gpus:
    fail(
        "TensorFlow no ve ninguna GPU. Revisa: driver NVIDIA cargado, "
        "instalación con soporte CUDA (p. ej. `pip install tensorflow[and-cuda]`), "
        "y compatibilidad de versiones CUDA/cuDNN."
    )
for g in gpus:
    details = tf.config.experimental.get_device_details(g)
    print(f"  {g.name}: {details}")
    tf.config.experimental.set_memory_growth(g, True)

# ---------------------------------------------------------------- 4. Matmul
section("4. Multiplicación de matrices GPU vs CPU")


def bench_matmul(device: str, n: int = 4096, reps: int = 10) -> float:
    with tf.device(device):
        a = tf.random.normal((n, n))
        b = tf.random.normal((n, n))
        _ = tf.matmul(a, b).numpy()  # warm-up (aquí puede haber compilación JIT)
        t0 = time.perf_counter()
        for _ in range(reps):
            c = tf.matmul(a, b)
        _ = c.numpy()  # fuerza sincronización
        return (time.perf_counter() - t0) / reps


try:
    t_gpu = bench_matmul("/GPU:0")
    t_cpu = bench_matmul("/CPU:0", reps=3)
    print(f"GPU: {t_gpu * 1000:.1f} ms por matmul 4096x4096")
    print(f"CPU: {t_cpu * 1000:.1f} ms por matmul 4096x4096")
    print(f"Aceleración: ~{t_cpu / t_gpu:.0f}x")
except Exception as e:  # noqa: BLE001
    fail(f"Falló la operación en GPU: {e}")

# ---------------------------------------------------------------- 5. VGG16
section("5. VGG16 congelada + cabeza densa (entrenamiento de prueba)")
try:
    base = tf.keras.applications.VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3),
        pooling="avg",
    )
    print("Pesos ImageNet cargados correctamente.")
except Exception as e:  # noqa: BLE001
    print(f"[AVISO] No se pudieron descargar los pesos ImageNet ({e}).")
    print("        Se continúa con pesos aleatorios solo para probar la GPU.")
    base = tf.keras.applications.VGG16(
        weights=None,
        include_top=False,
        input_shape=(224, 224, 3),
        pooling="avg",
    )

base.trainable = False
inputs = tf.keras.Input(shape=(224, 224, 3))
x = base(inputs, training=False)
x = tf.keras.layers.Dense(64, activation="relu")(x)
outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
model = tf.keras.Model(inputs, outputs)
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["AUC"])

rng = np.random.default_rng(42)
X = rng.random((128, 224, 224, 3), dtype=np.float32)
y = rng.integers(0, 2, size=(128, 1)).astype(np.float32)

epoch_times = []
for epoch in range(3):
    t0 = time.perf_counter()
    model.fit(X, y, batch_size=16, epochs=1, verbose=0)
    epoch_times.append(time.perf_counter() - t0)
    print(f"Época {epoch + 1}: {epoch_times[-1]:.1f} s")

print(
    "\nNota: la época 1 incluye compilación/autotuning y suele ser bastante más lenta. "
    "Lo representativo son las épocas 2 y 3."
)

# ---------------------------------------------------------------- Resumen
section("RESUMEN")
print("Entorno OK: TensorFlow entrena en GPU.")
print(f"Tiempo por época (128 imgs, batch 16): ~{np.mean(epoch_times[1:]):.1f} s")