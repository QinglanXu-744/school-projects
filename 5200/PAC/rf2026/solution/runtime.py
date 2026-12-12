"""Project-local runtime setup; does not modify the user's system installation."""
import importlib.util
import os
from pathlib import Path
import sys


def bootstrap():
    root = Path(__file__).resolve().parent
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".matplotlib"))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
    os.environ.setdefault("OMP_NUM_THREADS", "3")
    if sys.platform == "darwin" and not os.environ.get("PAC_LIBOMP_BOOTSTRAPPED"):
        spec = importlib.util.find_spec("sklearn")
        library_dir = Path(spec.origin).parent / ".dylibs" if spec else None
        if library_dir and (library_dir / "libomp.dylib").exists():
            os.environ["DYLD_LIBRARY_PATH"] = str(library_dir) + os.pathsep + os.environ.get("DYLD_LIBRARY_PATH", "")
            os.environ["PAC_LIBOMP_BOOTSTRAPPED"] = "1"
            os.execv(sys.executable, [sys.executable, *sys.argv])
