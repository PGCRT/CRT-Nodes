"""Automatic dependency installer for CRT-Nodes (Google GNM v4 stack).

Invoked automatically by:
  - OpenBlender's `install_comfyui_aio.bat` (Fresh Install & Check/Update)
  - OpenBlender's `tools/node_checker.py`
  - ComfyUI-Manager on install/update
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys

# PyPI runtime dependencies for CRT/3D/GNM nodes (all have Windows Python 3.12+/3.13 wheels)
GNM_PYPI_PACKAGES: list[tuple[str, str]] = [
    ("ai_edge_litert", "ai-edge-litert"),
    ("jax", "jax"),
    ("optax", "optax>=0.2.4"),
    ("chex", "chex"),
    ("etils", "etils"),
    ("immutabledict", "immutabledict"),
    ("jaxtyping", "jaxtyping"),
    ("typeguard", "typeguard==2.13.3"),
    ("opt_einsum", "opt-einsum"),
    ("pygltflib", "pygltflib"),
    ("rtree", "rtree"),
]

# Installed with --no-deps so heavy upstream demo/TF dependencies
# (tensorflow, notebook, ipywidgets) are not pulled into ComfyUI's embedded Python.
# Uses a pinned GitHub archive ZIP URL so git.exe is not required at pip install time.
GNM_NO_DEPS_PACKAGES: list[tuple[str, str]] = [
    (
        "gnm",
        "https://github.com/google/GNM/archive/3a687b72ddd38fa29e43d01683ab7eca0dcb1dbc.zip",
    ),
]


def _is_installed(import_name: str) -> bool:
    return importlib.util.find_spec(import_name) is not None


def _pip_install(args: list[str]) -> None:
    cmd = [
        sys.executable,
        "-s",
        "-m",
        "pip",
        "install",
        "--break-system-packages",
        "--timeout",
        "120",
        "--retries",
        "3",
        *args,
    ]
    print(f"[CRT-Nodes] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def install_missing_dependencies() -> bool:
    """Install any missing GNM runtime packages into the active Python environment."""
    installed_any = False

    missing_pypi = [spec for mod, spec in GNM_PYPI_PACKAGES if not _is_installed(mod)]
    if missing_pypi:
        print(
            f"[CRT-Nodes] Installing missing GNM PyPI deps: {', '.join(missing_pypi)}",
            flush=True,
        )
        _pip_install(missing_pypi)
        installed_any = True

    for mod, url in GNM_NO_DEPS_PACKAGES:
        if not _is_installed(mod):
            print(f"[CRT-Nodes] Installing {mod} (--no-deps)...", flush=True)
            _pip_install(["--no-deps", url])
            installed_any = True

    return installed_any


if __name__ == "__main__":
    changed = install_missing_dependencies()
    if not changed:
        print("[CRT-Nodes] All GNM dependencies already installed.", flush=True)
    else:
        print("[CRT-Nodes] GNM dependency installation complete.", flush=True)
