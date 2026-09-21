# src/cuda_setup.py
import ctypes, glob, os, site

def preload_cusolver():
    """Debe llamarse ANTES de `import tensorflow`."""
    for sp in site.getsitepackages():
        for p in glob.glob(os.path.join(sp, "nvidia", "cusolver", "lib", "libcusolver.so.11")):
            ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
            return