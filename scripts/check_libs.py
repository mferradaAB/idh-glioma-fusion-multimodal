"""
Diagnóstico de bajo nivel: prueba cada pieza del stack CUDA por separado
(sin pasar por TensorFlow) para ver el error real de cada una.

Uso (desde la raíz del proyecto):
    env -u LD_LIBRARY_PATH .venv/bin/python scripts/check_libs.py
"""
import ctypes
import glob
import os
import site


def line(title):
    print(f"\n=== {title} ===")


sp = site.getsitepackages()[0]
nvdir = os.path.join(sp, "nvidia")

# ---------------------------------------------------------------- 1. Driver
line("1. Driver (libcuda.so.1)")
try:
    cuda = ctypes.CDLL("libcuda.so.1")
    print(f"cuInit(0)          -> {cuda.cuInit(0)}  (0 = OK)")
    ver = ctypes.c_int()
    cuda.cuDriverGetVersion(ctypes.byref(ver))
    print(f"Versión del driver -> {ver.value}  (p. ej. 12090 = CUDA 12.9)")
    n = ctypes.c_int()
    print(f"cuDeviceGetCount   -> {cuda.cuDeviceGetCount(ctypes.byref(n))}, dispositivos: {n.value}")
except OSError as e:
    print(f"[FALLO] {e}")

# ---------------------------------------------------------------- 2. Libs pip
line("2. Librerías nvidia-* instaladas por pip")
print(f"Directorio: {nvdir}")
libs = sorted(glob.glob(os.path.join(nvdir, "*", "lib", "lib*.so*")))
if not libs:
    print("[FALLO] No se encontraron librerías en site-packages/nvidia")
for path in libs:
    name = os.path.relpath(path, nvdir)
    try:
        ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        print(f"  OK     {name}")
    except OSError as e:
        print(f"  FALLO  {name}\n         -> {e}")
print("(Un FALLO aislado puede ser solo orden de carga; fíjate en el mensaje.)")

# ---------------------------------------------------------------- 3. cudart
line("3. CUDA runtime (cudart)")
try:
    cands = glob.glob(os.path.join(nvdir, "cuda_runtime", "lib", "libcudart.so*"))
    rt = ctypes.CDLL(cands[0])
    v = ctypes.c_int()
    print(f"cudaRuntimeGetVersion -> {rt.cudaRuntimeGetVersion(ctypes.byref(v))}, versión: {v.value}")
    c = ctypes.c_int()
    st = rt.cudaGetDeviceCount(ctypes.byref(c))
    print(f"cudaGetDeviceCount    -> {st} (0 = OK), dispositivos: {c.value}")
except Exception as e:  # noqa: BLE001
    print(f"[FALLO] {e}")

# ---------------------------------------------------------------- 4. cuDNN
line("4. cuDNN")
try:
    cands = glob.glob(os.path.join(nvdir, "cudnn", "lib", "libcudnn.so*"))
    dnn = ctypes.CDLL(cands[0])
    print(f"cudnnGetVersion -> {dnn.cudnnGetVersion()}")
    handle = ctypes.c_void_p()
    st = dnn.cudnnCreate(ctypes.byref(handle))
    print(f"cudnnCreate     -> {st} (0 = CUDNN_STATUS_SUCCESS)")
except Exception as e:  # noqa: BLE001
    print(f"[FALLO] {e}")
