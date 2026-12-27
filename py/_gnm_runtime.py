# Shared runtime, lazy model cache, OpenXR LiteRT mapper, pose conversion,
# OpenCV visualizations, stability metrics, and animated GLB exporter for
# CRT/3D/GNM nodes (Google GNM v4 ecosystem wrapper).
#
# All google-gnm / ai-edge-litert / jax imports are strictly lazy so CRT-Nodes
# continues to import cleanly even when optional GNM packages are not installed.

from __future__ import annotations

import dataclasses
import gc
import json
import math
import struct
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

TAG = "CRT GNM"

# Flip diagonal mapping GNM Head rest frame (+X viewer-right, +Y up, +Z toward viewer)
# to OpenCV camera / Face_Pose_MP_FaceMesh canonical frame (+X right, +Y down, +Z away).
_GNM_TO_CV_DIAG = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

_CACHE_LOCK = threading.RLock()
_MODEL_CACHE: dict[tuple[Any, ...], Any] = {}
_AUTO_ACCEL_GPU_BROKEN: bool = False
_DXC_INITIALIZED: bool = False
_DXC_HANDLES: list[Any] = []
_BOOTSTRAP_LOCK = threading.RLock()

_INSTALL_HINT = (
    "Install Google GNM prediction dependencies into your ComfyUI Python environment:\n"
    "  pip install ai-edge-litert jax optax chex etils immutabledict jaxtyping "
    "\"typeguard==2.13.3\" opt-einsum pygltflib rtree\n"
    "  pip install --no-deps \"https://github.com/google/GNM/archive/"
    "3a687b72ddd38fa29e43d01683ab7eca0dcb1dbc.zip\""
)

# Official Microsoft DirectXShaderCompiler Windows x64 release (MIT license)
# Used ONLY as an automatic fallback if a stripped/LTSC Windows install lacks
# Windows' built-in Microsoft-Edge-WebView\dxcompiler.dll.
_DXC_FALLBACK_ZIP_URL = (
    "https://github.com/microsoft/DirectXShaderCompiler/releases/download/"
    "v1.8.2505.1/dxc_2025_07_14.zip"
)


def _download_fallback_dxc(bin_dir: Path) -> Path | None:
    """Download official Microsoft dxcompiler.dll + dxil.dll into ComfyUI/models/gnm/bin/."""
    import io
    import urllib.request
    import zipfile

    target_dll = bin_dir / "dxcompiler.dll"
    if target_dll.is_file() and target_dll.stat().st_size > 0:
        return target_dll
    try:
        bin_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[{TAG}] Windows WebView dxcompiler.dll not found; "
            "auto-downloading Microsoft DXC runtime for GPU acceleration...",
            flush=True,
        )
        req = urllib.request.Request(
            _DXC_FALLBACK_ZIP_URL, headers={"User-Agent": "CRT-Nodes-GNM/1.0"}
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            for member in zf.namelist():
                norm = member.replace("\\", "/").lower()
                if norm.endswith("bin/x64/dxcompiler.dll") or norm.endswith("bin/x64/dxil.dll"):
                    out_file = bin_dir / Path(member).name
                    out_file.write_bytes(zf.read(member))
        if target_dll.is_file() and target_dll.stat().st_size > 0:
            return target_dll
    except Exception as exc:
        print(f"[{TAG}] Auto-download of DXC GPU runtime failed ({exc}); CPU fallback remains available.")
    return None


def _ensure_windows_dxc_dlls() -> None:
    """Make dxcompiler.dll visible to LiteRT's Dawn D3D12 WebGPU delegate on Windows.

    1. Checks ComfyUI/models/gnm/bin/ and Windows' built-in Edge WebView2 folders.
    2. If missing (e.g. stripped/LTSC Windows), auto-downloads Microsoft's official
       DirectXShaderCompiler x64 DLLs into ComfyUI/models/gnm/bin/ once.
    """
    global _DXC_INITIALIZED
    if _DXC_INITIALIZED:
        return
    _DXC_INITIALIZED = True
    import ctypes
    import os
    import sys

    if sys.platform != "win32":
        return

    bin_dir = get_gnm_cache_root() / "bin"
    sys_root = os.environ.get("SystemRoot", r"C:\Windows")
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    candidates = [
        bin_dir / "dxcompiler.dll",
        Path(sys_root) / "System32" / "Microsoft-Edge-WebView" / "dxcompiler.dll",
        Path(sys_root) / "System32" / "dxcompiler.dll",
    ]
    webview_app = Path(pf86) / "Microsoft" / "EdgeWebView" / "Application"
    if webview_app.is_dir():
        for p in sorted(webview_app.glob("*/dxcompiler.dll"), reverse=True):
            candidates.append(p)
            break

    found = next((p for p in candidates if p.is_file() and p.stat().st_size > 0), None)
    if found is None:
        found = _download_fallback_dxc(bin_dir)

    if found is not None:
        dll_dir = str(found.parent)
        cur_path = os.environ.get("PATH", "")
        if dll_dir.lower() not in cur_path.lower():
            os.environ["PATH"] = dll_dir + os.pathsep + cur_path
        if hasattr(os, "add_dll_directory"):
            try:
                _DXC_HANDLES.append(os.add_dll_directory(dll_dir))
            except Exception:
                pass
        try:
            _DXC_HANDLES.append(ctypes.WinDLL(str(found)))
            print(f"[{TAG}] Enabled Windows DXC WebGPU runtime: {found}", flush=True)
        except Exception as exc:
            print(f"[{TAG}] Could not pre-load {found}: {exc}", flush=True)


def _try_auto_install_gnm() -> bool:
    """Self-heal missing GNM Python packages by running CRT-Nodes/install.py once."""
    import importlib
    import subprocess
    import sys

    install_py = Path(__file__).resolve().parent.parent / "install.py"
    if not install_py.is_file():
        return False
    with _BOOTSTRAP_LOCK:
        print(
            f"[{TAG}] GNM runtime packages missing; running {install_py.name} automatically...",
            flush=True,
        )
        try:
            subprocess.run([sys.executable, "-s", str(install_py)], check=True)
            importlib.invalidate_caches()
            return True
        except Exception as exc:
            print(f"[{TAG}] Automatic GNM dependency install failed: {exc}", flush=True)
            return False


def require_gnm() -> None:
    """Verify google-gnm + ai-edge-litert are importable; auto-install via install.py if missing."""
    def _missing():
        out = []
        for mod in ("gnm", "ai_edge_litert"):
            try:
                __import__(mod)
            except Exception:
                out.append(mod)
        return out

    missing = _missing()
    if missing:
        _try_auto_install_gnm()
        missing = _missing()
    if missing:
        raise RuntimeError(
            f"[{TAG}] Missing required package(s): {', '.join(missing)}.\n"
            "Run the OpenBlender AIO Installer (Check & Update) or install manually:\n"
            f"{_INSTALL_HINT}"
        )


def require_jax() -> None:
    """Verify jax + optax are importable for FirstOrderFitter; auto-install if missing."""
    def _missing():
        out = []
        for mod in ("jax", "optax"):
            try:
                __import__(mod)
            except Exception:
                out.append(mod)
        return out

    missing = _missing()
    if missing:
        _try_auto_install_gnm()
        missing = _missing()
    if missing:
        raise RuntimeError(
            f"[{TAG}] GNM 3D Fitter requires {', '.join(missing)}.\n"
            "Run the OpenBlender AIO Installer (Check & Update) or install manually:\n"
            f"{_INSTALL_HINT}"
        )


def get_gnm_cache_root() -> Path:
    """Default cache root inside ComfyUI/models/gnm/."""
    try:
        import folder_paths

        root = Path(folder_paths.models_dir) / "gnm"
    except Exception:
        root = Path.home() / ".cache" / "gnm"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _resolve_remote_source(source_name: str):
    from gnm.shape import gnm_numpy

    key = (source_name or "HTTP").strip().upper()
    mapping = {
        "HTTP": gnm_numpy.GNMRemoteSource.HTTP,
        "HUGGING_FACE": gnm_numpy.GNMRemoteSource.HUGGING_FACE,
        "KAGGLE": gnm_numpy.GNMRemoteSource.KAGGLE,
    }
    if key not in mapping:
        raise ValueError(f"[{TAG}] Unknown GNM remote source: {source_name!r}")
    return mapping[key]


def _check_comfy_interrupt() -> None:
    try:
        import comfy.model_management as mm

        mm.throw_exception_if_processing_interrupted()
    except ImportError:
        pass


def _make_tflite_options(accelerator: str, cpu_threads: int):
    import os
    from gnm.prediction.predictors.backends import tflite as tflite_backend

    if cpu_threads and int(cpu_threads) > 0:
        threads = int(cpu_threads)
    else:
        threads = max(4, min(16, (os.cpu_count() or 8)))
    return tflite_backend.TFLiteOptions(accelerator=accelerator, num_threads=threads)


def load_landmark_model(
    preset: str = "vit_large",
    *,
    accelerator: str = "auto",
    cpu_threads: int = 4,
    source: str = "HTTP",
    cache_root: Path | None = None,
):
    """Load & cache GLR LandmarkModel (with automatic GPU -> CPU fallback on auto)."""
    global _AUTO_ACCEL_GPU_BROKEN
    require_gnm()
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import landmarks
    from gnm.shape import gnm_numpy

    root = cache_root or get_gnm_cache_root()
    pred_cache = root / "prediction"
    pred_cache.mkdir(parents=True, exist_ok=True)
    remote_src = _resolve_remote_source(source)
    preset_enum = catalog.LandmarkModelPreset(preset)

    req_acc = (accelerator or "auto").strip().lower()
    if req_acc in ("auto", "gpu"):
        _ensure_windows_dxc_dlls()
    if req_acc == "auto":
        candidates = ["cpu"] if _AUTO_ACCEL_GPU_BROKEN else ["gpu", "cpu"]
    else:
        candidates = [req_acc]

    with _CACHE_LOCK:
        for cand in candidates:
            key = ("glr", preset, cand, int(cpu_threads), source, str(pred_cache))
            if key in _MODEL_CACHE:
                return _MODEL_CACHE[key], cand

        last_err: Exception | None = None
        for cand in candidates:
            key = ("glr", preset, cand, int(cpu_threads), source, str(pred_cache))
            try:
                print(
                    f"[{TAG}] Loading GLR ({preset}, accelerator={cand}, threads={cpu_threads})...",
                    flush=True,
                )
                opts = _make_tflite_options(cand, cpu_threads)
                model = landmarks.LandmarkModel.from_remote(
                    version=gnm_numpy.GNMMajorVersion.V4,
                    variant=gnm_numpy.GNMVariant.HEAD,
                    preset=preset_enum,
                    source=remote_src,
                    cache_dir=pred_cache,
                    backend_options=opts,
                )
                _MODEL_CACHE[key] = model
                return model, cand
            except Exception as exc:
                last_err = exc
                if req_acc == "auto" and cand == "gpu":
                    _AUTO_ACCEL_GPU_BROKEN = True
                    print(
                        f"[{TAG}] LiteRT GPU delegate unavailable for GLR ({type(exc).__name__}); "
                        "falling back to XNNPACK CPU.",
                        flush=True,
                    )
                    continue
                raise
        raise RuntimeError(f"[{TAG}] Failed to load GLR ({preset}): {last_err}")


def load_gmr_model(
    preset: str = "vit_large",
    *,
    signature: str = "inference_with_camera_to_image",
    accelerator: str = "auto",
    cpu_threads: int = 4,
    source: str = "HTTP",
    cache_root: Path | None = None,
):
    """Load & cache GMR GMRModel (with automatic GPU -> CPU fallback on auto)."""
    require_gnm()
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import gmr
    from gnm.shape import gnm_numpy

    root = cache_root or get_gnm_cache_root()
    pred_cache = root / "prediction"
    pred_cache.mkdir(parents=True, exist_ok=True)
    remote_src = _resolve_remote_source(source)
    preset_enum = catalog.GMRModelPreset(preset)

    req_acc = (accelerator or "auto").strip().lower()
    if req_acc in ("auto", "gpu"):
        _ensure_windows_dxc_dlls()
    if req_acc == "auto":
        candidates = ["cpu"] if _AUTO_ACCEL_GPU_BROKEN else ["gpu", "cpu"]
    else:
        candidates = [req_acc]

    with _CACHE_LOCK:
        for cand in candidates:
            key = ("gmr", preset, signature, cand, int(cpu_threads), source, str(pred_cache))
            if key in _MODEL_CACHE:
                return _MODEL_CACHE[key], cand

        last_err: Exception | None = None
        for cand in candidates:
            key = ("gmr", preset, signature, cand, int(cpu_threads), source, str(pred_cache))
            try:
                print(
                    f"[{TAG}] Loading GMR ({preset}, signature={signature}, "
                    f"accelerator={cand}, threads={cpu_threads})...",
                    flush=True,
                )
                opts = _make_tflite_options(cand, cpu_threads)
                model = gmr.GMRModel.from_remote(
                    version=gnm_numpy.GNMMajorVersion.V4,
                    variant=gnm_numpy.GNMVariant.HEAD,
                    preset=preset_enum,
                    source=remote_src,
                    signature=signature,
                    cache_dir=pred_cache,
                    backend_options=opts,
                )
                _MODEL_CACHE[key] = model
                return model, cand
            except Exception as exc:
                last_err = exc
                if req_acc == "auto" and cand == "gpu":
                    print(
                        f"[{TAG}] LiteRT GPU delegate unavailable for GMR ({type(exc).__name__}); "
                        "falling back to XNNPACK CPU.",
                        flush=True,
                    )
                    continue
                raise
        raise RuntimeError(f"[{TAG}] Failed to load GMR ({preset}): {last_err}")


def load_gnm_shape_model(
    variant: str = "HEAD",
    *,
    source: str = "HTTP",
    cache_root: Path | None = None,
):
    """Load & cache GNM v4 shape model (`HEAD` or `OPENXR_HEAD`) with fitter vertex groups."""
    require_gnm()
    from gnm.prediction import gnm_loader
    from gnm.shape import gnm_numpy

    root = cache_root or get_gnm_cache_root()
    shape_cache = root / "shape"
    shape_cache.mkdir(parents=True, exist_ok=True)
    remote_src = _resolve_remote_source(source)
    variant_key = (variant or "HEAD").strip().upper()
    variant_enum = (
        gnm_numpy.GNMVariant.OPENXR_HEAD
        if variant_key == "OPENXR_HEAD"
        else gnm_numpy.GNMVariant.HEAD
    )

    key = ("shape", variant_key, source, str(shape_cache))
    with _CACHE_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        print(f"[{TAG}] Loading GNM v4 {variant_key} shape model...")
        if variant_enum == gnm_numpy.GNMVariant.HEAD:
            model = gnm_loader.load_gnm_from_remote(
                gnm_numpy.GNM,
                version=gnm_numpy.GNMMajorVersion.V4,
                variant=variant_enum,
                source=remote_src,
                cache_dir=shape_cache,
            )
        else:
            model = gnm_numpy.GNM.from_remote(
                version=gnm_numpy.GNMMajorVersion.V4,
                variant=variant_enum,
                source=remote_src,
                cache_dir=shape_cache,
            )
        _MODEL_CACHE[key] = model
        return model


class LiteRTExpressionMapper:
    """Runs Google's GNM v4 PCA (383-d) -> OpenXR (68-d) TFLite MLP via ai_edge_litert
    without requiring full TensorFlow, with EyeLookConverter + postprocessor support."""

    def __init__(
        self,
        tflite_path: Path,
        metadata: Any,
        *,
        num_threads: int = 4,
    ):
        self.tflite_path = Path(tflite_path)
        self.metadata = metadata
        self.input_dimension: int = int(metadata.input_dimension)
        self.output_dimension: int = int(metadata.output_dimension)
        self.output_names: tuple[str, ...] = tuple(metadata.output_expression_names)
        self._lock = threading.RLock()

        # Prefer lightweight ai_edge_litert.interpreter.Interpreter; fall back to tf.lite.
        interp_cls = None
        try:
            from ai_edge_litert.interpreter import Interpreter as _LiteRTInterp

            interp_cls = _LiteRTInterp
        except Exception:
            try:
                import tensorflow as tf

                interp_cls = tf.lite.Interpreter
            except Exception as exc:
                raise RuntimeError(
                    f"[{TAG}] Neither ai_edge_litert.interpreter nor tensorflow is available "
                    f"to run the OpenXR Expression Mapper: {exc}"
                ) from exc

        self._interpreter = interp_cls(
            model_path=str(self.tflite_path),
            num_threads=max(1, int(num_threads)),
        )
        self._interpreter.allocate_tensors()
        in_details = self._interpreter.get_input_details()
        out_details = self._interpreter.get_output_details()
        self._input_index = int(in_details[0]["index"])
        self._output_index = int(out_details[0]["index"])
        shape_sig = tuple(int(d) for d in in_details[0].get("shape_signature", in_details[0]["shape"]))
        self._dynamic_batch = len(shape_sig) >= 1 and shape_sig[0] == -1
        self._alloc_batch = int(in_details[0]["shape"][0])

    def map_expression(
        self,
        expression: np.ndarray,
        *,
        left_eye_rotation: np.ndarray | None = None,
        right_eye_rotation: np.ndarray | None = None,
    ) -> np.ndarray:
        """Map (..., 383) PCA expression array -> (..., 68) OpenXR blendshapes in [0, 1]."""
        arr = np.asarray(expression, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
            squeeze = True
        else:
            squeeze = False
        batch_shape = arr.shape[:-1]
        flat = np.ascontiguousarray(arr.reshape(-1, self.input_dimension), dtype=np.float32)
        n = flat.shape[0]
        if n == 0:
            out = np.empty((*batch_shape, self.output_dimension), dtype=np.float32)
            return out[0] if squeeze else out

        with self._lock:
            if not self._dynamic_batch and n > 1:
                flat_out = np.empty((n, self.output_dimension), dtype=np.float32)
                for i in range(n):
                    self._interpreter.set_tensor(self._input_index, flat[i : i + 1])
                    self._interpreter.invoke()
                    flat_out[i] = self._interpreter.get_tensor(self._output_index)[0]
            else:
                if self._alloc_batch != n:
                    self._interpreter.resize_tensor_input(
                        self._input_index, [n, self.input_dimension]
                    )
                    self._interpreter.allocate_tensors()
                    self._alloc_batch = n
                self._interpreter.set_tensor(self._input_index, flat)
                self._interpreter.invoke()
                flat_out = np.array(
                    self._interpreter.get_tensor(self._output_index), dtype=np.float32
                )

        result = flat_out.reshape(*batch_shape, self.output_dimension)

        if left_eye_rotation is not None and right_eye_rotation is not None:
            from gnm.shape.conversion.openxr.pca_to_openxr import eye_look_converter

            eye_conv = eye_look_converter.EyeLookConverter(
                expression_names=self.output_names
            )
            l_rot = np.asarray(left_eye_rotation, dtype=np.float32)
            r_rot = np.asarray(right_eye_rotation, dtype=np.float32)
            if squeeze and l_rot.ndim == 1:
                l_rot = l_rot[None, :]
                r_rot = r_rot[None, :]
            result = np.asarray(eye_conv(result, l_rot, r_rot), dtype=np.float32)

        result = np.clip(result, 0.0, 1.0)
        return result[0] if squeeze else result


def load_openxr_mapper(
    *,
    cpu_threads: int = 4,
    source: str = "HTTP",
    cache_root: Path | None = None,
) -> LiteRTExpressionMapper:
    """Download/locate and cache the GNM v4 OpenXR Expression Mapper (2.58 MiB)."""
    require_gnm()
    from gnm.shape import gnm_numpy
    from gnm.shape.conversion.openxr.pca_to_openxr import (
        expression_mapper_metadata,
        model_loader,
    )

    root = cache_root or get_gnm_cache_root()
    mapper_cache = root / "openxr_mapper"
    mapper_cache.mkdir(parents=True, exist_ok=True)
    remote_src = _resolve_remote_source(source)

    key = ("openxr_mapper", int(cpu_threads), source, str(mapper_cache))
    with _CACHE_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        print(f"[{TAG}] Loading GNM v4 OpenXR Expression Mapper (LiteRT)...")
        mapper_dir = Path(
            model_loader.resolve_openxr_mapper_dir_from_remote(
                gnm_numpy.GNMMajorVersion.V4,
                source=remote_src,
                cache_dir=mapper_cache,
            )
        )
        tflite_file = mapper_dir / "model.tflite"
        meta_file = mapper_dir / "metadata.json"
        metadata = expression_mapper_metadata.ExpressionMapperMetadata.from_json_file(
            meta_file
        )
        mapper = LiteRTExpressionMapper(
            tflite_file, metadata, num_threads=max(1, int(cpu_threads))
        )
        _MODEL_CACHE[key] = mapper
        return mapper


def apply_openxr_postprocessors(
    blendshapes: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    selective_smoothing: bool = True,
    tongue_postprocessor: bool = True,
    eye_wink_postprocessor: bool = True,
    eye_close_threshold: float = 0.8,
    eye_start_closing_threshold: float = 0.7,
) -> np.ndarray:
    """Apply GNM's official stateful OpenXR postprocessors frame-by-frame."""
    arr = np.asarray(blendshapes, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr.copy()
    if not (selective_smoothing or tongue_postprocessor or eye_wink_postprocessor):
        return arr.copy()

    from gnm.shape.conversion.openxr.pca_to_openxr.postprocessing import (
        animation_signal_postprocessor as asp,
    )

    processors = []
    if selective_smoothing:
        processors.append(asp.SelectiveSmoothingPostprocessor())
    if tongue_postprocessor:
        processors.append(asp.TonguePostprocessor())
    if eye_wink_postprocessor:
        processors.append(
            asp.EyeWinkPostprocessor(
                eye_close_threshold=float(eye_close_threshold),
                eye_start_closing_threshold=float(eye_start_closing_threshold),
            )
        )

    out = arr.copy()
    for i in range(arr.shape[0]):
        if valid_mask is not None and not bool(valid_mask[i]):
            continue
        frame_vals = out[i]
        for proc in processors:
            frame_vals = np.asarray(proc.postprocess(frame_vals), dtype=np.float32)
        out[i] = np.clip(frame_vals, 0.0, 1.0)
    return out


def enhance_openxr_blinks_from_glr(
    oxr: np.ndarray,
    oxr_names: list[str],
    fit: GNMFitData,
    bundle: GNMModelBundle | None,
) -> tuple[np.ndarray, bool]:
    """Calibrate OpenXR eyes_closed_l/r directly from GLR's 2D eyelid landmarks
    and de-spike eyes_look_down_l/r during blinks (for feed-forward GMR fits)."""
    out = np.asarray(oxr, dtype=np.float32).copy()
    if (
        fit.landmarks_data is None
        or fit.landmarks_data.landmarks_2d is None
        or len(out) < 3
        or bundle is None
        or fit.stage == "fitter"
    ):
        return out, False

    try:
        gnm_shape = fit.gnm_shape or bundle.ensure_shape()
        oxr_shape = bundle.ensure_openxr_shape()
    except Exception as exc:
        print(f"[{TAG}] GLR blink calibration skipped (shape load failed): {exc}")
        return out, False

    if gnm_shape is None or oxr_shape is None:
        return out, False

    names_low = [n.lower() for n in oxr_names]
    basis_names_low = [n.lower() for n in oxr_shape.expression_names]
    lm_idx = np.asarray(fit.landmarks_data.landmark_indices, dtype=np.int64)
    pts = np.asarray(fit.landmarks_data.landmarks_2d, dtype=np.float64)
    K = len(out)
    if pts.shape[0] != K or lm_idx.ndim != 1 or len(lm_idx) == 0:
        return out, False

    rest_v = np.asarray(
        gnm_shape.vertex_positions_bind_pose(
            np.zeros(gnm_shape.identity_dim, dtype=np.float32),
            np.zeros(gnm_shape.expression_dim, dtype=np.float32),
        ),
        dtype=np.float64,
    )
    lm_v = rest_v[lm_idx]
    basis = np.asarray(oxr_shape.expression_basis, dtype=np.float64)

    # Mild head-pitch compensation from neck + head rotvecs
    rot_sum = np.asarray(fit.rotations[:, 0, :], dtype=np.float64) + np.asarray(
        fit.rotations[:, 1, :], dtype=np.float64
    )
    pitch_rad = rot_sum[:, 0]
    cos_p = np.clip(np.cos(pitch_rad), 0.72, 1.0)

    calibrated_any = False
    for s in ("l", "r"):
        ec_name = f"eyes_closed_{s}"
        ed_name = f"eyes_look_down_{s}"
        if ec_name not in names_low or ec_name not in basis_names_low:
            continue
        idx_ec = names_low.index(ec_name)
        idx_ed = names_low.index(ed_name) if ed_name in names_low else -1
        ec_basis = basis[basis_names_low.index(ec_name)]
        lm_ec_mag = np.linalg.norm(ec_basis[lm_idx], axis=-1)

        side_mask = (lm_v[:, 0] > 0.0) if s == "l" else (lm_v[:, 0] < 0.0)
        if not np.any(side_mask):
            continue
        side_slots = np.where(side_mask)[0]
        u_peak = int(side_slots[int(np.argmax(lm_ec_mag[side_slots]))])
        peak_mag = float(lm_ec_mag[u_peak])
        if peak_mag < 0.003:
            continue
        u_peak_x = float(lm_v[u_peak, 0])

        u_cands = [
            int(sl)
            for sl in side_slots
            if abs(float(lm_v[sl, 0]) - u_peak_x) < 0.006
            and float(lm_ec_mag[sl]) > 0.65 * peak_mag
        ]
        u_cands = sorted(u_cands, key=lambda sl: -float(lm_ec_mag[sl]))[:3]
        u_slots = sorted(u_cands, key=lambda sl: float(lm_v[sl, 0]))

        pairs: list[tuple[int, int]] = []
        for u in u_slots:
            ux, uy, uz = float(lm_v[u, 0]), float(lm_v[u, 1]), float(lm_v[u, 2])
            lo_cands = [
                int(sl)
                for sl in side_slots
                if abs(float(lm_v[sl, 0]) - ux) < 0.004
                and 0.004 < (uy - float(lm_v[sl, 1])) < 0.016
                and abs(float(lm_v[sl, 2]) - uz) < 0.008
                and float(lm_ec_mag[sl]) < 0.002
            ]
            if not lo_cands:
                continue
            lo = min(
                lo_cands,
                key=lambda sl: abs(float(lm_v[sl, 0]) - ux)
                + abs((uy - float(lm_v[sl, 1])) - 0.010),
            )
            pairs.append((u, lo))

        if not pairs:
            continue

        mid_y = float(np.mean([0.5 * (lm_v[u, 1] + lm_v[lo, 1]) for u, lo in pairs]))
        uz_ref = float(np.mean([lm_v[u, 2] for u, _ in pairs]))
        corner_cands = [
            int(sl)
            for sl in side_slots
            if abs(float(lm_v[sl, 1]) - mid_y) < 0.006
            and abs(float(lm_v[sl, 2]) - uz_ref) < 0.012
        ]
        if len(corner_cands) < 2:
            continue
        in_s = min(corner_cands, key=lambda sl: abs(float(lm_v[sl, 0])))
        out_s = max(corner_cands, key=lambda sl: abs(float(lm_v[sl, 0])))
        if in_s == out_s:
            continue

        d_open_3d = float(
            np.mean([np.linalg.norm(rest_v[lm_idx[u]] - rest_v[lm_idx[lo]]) for u, lo in pairs])
        )
        d_closed_3d = float(
            np.mean(
                [
                    np.linalg.norm(
                        (rest_v[lm_idx[u]] + ec_basis[lm_idx[u]])
                        - (rest_v[lm_idx[lo]] + ec_basis[lm_idx[lo]])
                    )
                    for u, lo in pairs
                ]
            )
        )
        closed_frac = float(np.clip(d_closed_3d / max(d_open_3d, 1e-4), 0.25, 0.55))

        h_px = np.mean(
            [np.linalg.norm(pts[:, u] - pts[:, lo], axis=-1) for u, lo in pairs],
            axis=0,
        )
        w_px = np.maximum(np.linalg.norm(pts[:, out_s] - pts[:, in_s], axis=-1), 1.0)
        ear = h_px / w_px
        ear_c = ear / cos_p

        valid = np.asarray(fit.detected, dtype=bool) & np.isfinite(ear_c) & (w_px > 4.0)
        if int(valid.sum()) < 3:
            continue

        ear_open = max(0.06, float(np.percentile(ear_c[valid], 60.0)))
        ear_closed = ear_open * max(closed_frac, 0.34)
        raw_b = np.clip((ear_open - ear_c) / max(ear_open - ear_closed, 1e-4), 0.0, 1.0)
        blink_glr = np.clip((raw_b - 0.20) / 0.72, 0.0, 1.0)
        blink_glr = np.where(valid, blink_glr, 0.0)

        gmr_ec = out[:, idx_ec].astype(np.float64)
        gmr_base = float(np.percentile(gmr_ec[valid], 20.0))
        gmr_ec_clean = np.clip(
            (gmr_ec - gmr_base - 0.04) / max(1.0 - gmr_base - 0.04, 0.35),
            0.0,
            1.0,
        )
        ec_final = np.maximum(gmr_ec_clean, blink_glr)
        out[:, idx_ec] = np.clip(ec_final, 0.0, 1.0).astype(np.float32)

        if idx_ed >= 0:
            ed_clean = out[:, idx_ed].astype(np.float64).copy()
            bmask = blink_glr > 0.25
            if np.any(bmask):
                bmask_d = bmask.copy()
                if K > 1:
                    bmask_d[1:] |= bmask[:-1]
                    bmask_d[:-1] |= bmask[1:]
                good_idx = np.flatnonzero(~bmask_d & valid)
                bad_idx = np.flatnonzero(bmask_d)
                if len(good_idx) >= 1 and len(bad_idx) >= 1:
                    ed_clean[bad_idx] = np.interp(bad_idx, good_idx, ed_clean[good_idx])
            out[:, idx_ed] = np.clip(ed_clean, 0.0, 1.0).astype(np.float32)

        calibrated_any = True

    return out, calibrated_any


def release_gnm_cache() -> None:
    """Clear all cached GNM models and free RAM/VRAM."""
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Typed pipe containers passed between CRT/3D/GNM ComfyUI nodes
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class GNMModelBundle:
    glr_preset: str
    gmr_preset: str
    gmr_signature: str
    accelerator_requested: str
    accelerator_resolved: str
    cpu_threads: int
    source: str
    cache_root: Path
    keep_models_loaded: bool = True
    landmark_model: Any = None
    gmr_model: Any = None
    gnm_shape: Any = None
    openxr_mapper: LiteRTExpressionMapper | None = None

    def ensure_glr(self):
        if self.landmark_model is None:
            self.landmark_model, self.accelerator_resolved = load_landmark_model(
                self.glr_preset,
                accelerator=self.accelerator_requested,
                cpu_threads=self.cpu_threads,
                source=self.source,
                cache_root=self.cache_root,
            )
        return self.landmark_model

    def ensure_gmr(self):
        if self.gmr_model is None:
            self.gmr_model, self.accelerator_resolved = load_gmr_model(
                self.gmr_preset,
                signature=self.gmr_signature,
                accelerator=self.accelerator_requested,
                cpu_threads=self.cpu_threads,
                source=self.source,
                cache_root=self.cache_root,
            )
        return self.gmr_model

    def ensure_shape(self):
        if self.gnm_shape is None:
            self.gnm_shape = load_gnm_shape_model(
                "HEAD", source=self.source, cache_root=self.cache_root
            )
        return self.gnm_shape

    def ensure_openxr_shape(self):
        return load_gnm_shape_model(
            "OPENXR_HEAD", source=self.source, cache_root=self.cache_root
        )

    def ensure_openxr_mapper(self) -> LiteRTExpressionMapper:
        if self.openxr_mapper is None:
            self.openxr_mapper = load_openxr_mapper(
                cpu_threads=self.cpu_threads,
                source=self.source,
                cache_root=self.cache_root,
            )
        return self.openxr_mapper


@dataclasses.dataclass
class GNMLandmarksData:
    frames_rgb: list[np.ndarray]          # list of (H, W, 3) uint8 RGB
    frame_indices: list[int]              # original sequence frame index per slot
    timestamps: list[float | None]        # seconds or None
    source_kind: str                      # "video_file" or "image_batch"
    source_path: str
    image_size: tuple[int, int]           # (width, height)
    fps: float | None                     # known container or user fps
    detected: np.ndarray                  # (N,) bool
    boxes_xyxy: np.ndarray                # (N, 4) float32 (NaN if undetected)
    box_confidences: np.ndarray           # (N,) float32
    landmarks_2d: np.ndarray              # (N, 729, 2) float32 pixel coords (NaN if undetected)
    sigmas_2d: np.ndarray                 # (N, 729, 1) float32 pixel sigmas (NaN if undetected)
    landmark_indices: tuple[int, ...]     # 729 vertex indices into GNM HEAD mesh
    connectivity: np.ndarray | None       # (E, 2) int32
    glr_preset: str
    detector_mode: str
    elapsed_sec: float = 0.0


@dataclasses.dataclass
class GNMFitData:
    landmarks_data: GNMLandmarksData
    stage: str                            # "glr_only", "gmr", "fitter"
    detected: np.ndarray                  # (N,) bool
    identity: np.ndarray                  # (N, 253) float32
    expression: np.ndarray                # (N, 383) float32
    rotations: np.ndarray                 # (N, 4, 3) float32 axis-angle (neck, head, left_eye, right_eye)
    translation: np.ndarray               # (N, 3) float32 meters in camera space
    camera_K: np.ndarray                  # (N, 3, 3) float32 pinhole intrinsics
    camera_R: np.ndarray | None = None    # (N, 3, 3) float32 world->cam rotation (None = identity)
    camera_t: np.ndarray | None = None    # (N, 3) float32 camera position in world space (None = 0)
    openxr_blendshapes: np.ndarray | None = None  # (N, 68) float32 in [0, 1]
    openxr_names: tuple[str, ...] | None = None
    openxr_postprocessed: bool = False
    gnm_shape: Any = None                 # cached gnm_numpy.GNM HEAD reference
    elapsed_sec: float = 0.0
    extra_meta: dict[str, Any] = dataclasses.field(default_factory=dict)


# ---------------------------------------------------------------------------
# Frame loading (mirrors CRT_FacePoseMPFaceMesh._iter_source)
# ---------------------------------------------------------------------------

def load_source_frames(
    images: torch.Tensor | None,
    video_path: str = "",
    *,
    frame_stride: int = 1,
    max_frames: int = 0,
    timestamp_fps: float = 0.0,
) -> tuple[list[np.ndarray], list[int], list[float | None], str, str, tuple[int, int], float | None]:
    """Load RGB uint8 frames from either video_path (takes precedence) or IMAGE tensor."""
    stride = max(1, int(frame_stride or 1))
    cap_limit = max(0, int(max_frames or 0))
    user_fps = float(timestamp_fps) if timestamp_fps and float(timestamp_fps) > 0 else None

    frames_rgb: list[np.ndarray] = []
    frame_indices: list[int] = []
    timestamps: list[float | None] = []
    image_size: tuple[int, int] | None = None

    vpath = (video_path or "").strip().strip('"')
    if vpath:
        path = Path(vpath).expanduser()
        if not path.is_file() and not path.is_absolute():
            try:
                import folder_paths

                cand = Path(folder_paths.get_input_directory()) / path
                if cand.is_file():
                    path = cand
            except Exception:
                pass
        if not path.is_file():
            raise FileNotFoundError(f"[{TAG}] Video file not found: {path}")
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"[{TAG}] Could not open video: {path}")
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = float(raw_fps) if raw_fps and raw_fps > 0 else user_fps
        idx = 0
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if idx % stride == 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    if image_size is None:
                        image_size = (int(rgb.shape[1]), int(rgb.shape[0]))
                    frames_rgb.append(rgb)
                    frame_indices.append(idx)
                    timestamps.append((idx / fps) if fps else None)
                    if cap_limit and len(frames_rgb) >= cap_limit:
                        break
                idx += 1
        finally:
            cap.release()
        if not frames_rgb or image_size is None:
            raise RuntimeError(f"[{TAG}] No frames read from video: {path}")
        return frames_rgb, frame_indices, timestamps, "video_file", str(path), image_size, fps

    if images is None:
        raise ValueError(f"[{TAG}] Connect an IMAGE input or set video_path.")

    batch = images.detach().cpu()
    if batch.ndim == 3:
        batch = batch.unsqueeze(0)
    total = int(batch.shape[0])
    for idx in range(0, total, stride):
        frame = batch[idx, ..., :3].clamp(0.0, 1.0)
        rgb = (frame * 255.0 + 0.5).to(torch.uint8).numpy()
        if image_size is None:
            image_size = (int(rgb.shape[1]), int(rgb.shape[0]))
        frames_rgb.append(np.ascontiguousarray(rgb))
        frame_indices.append(idx)
        timestamps.append((idx / user_fps) if user_fps else None)
        if cap_limit and len(frames_rgb) >= cap_limit:
            break
    if not frames_rgb or image_size is None:
        raise RuntimeError(f"[{TAG}] Empty IMAGE batch provided.")
    return frames_rgb, frame_indices, timestamps, "image_batch", "image_batch", image_size, user_fps


def frames_to_comfy_tensor(frames_rgb: list[np.ndarray]) -> torch.Tensor:
    """Stack list of uint8 RGB numpy arrays into ComfyUI [B, H, W, 3] float32 [0, 1] tensor."""
    if not frames_rgb:
        return torch.zeros((1, 64, 64, 3), dtype=torch.float32)
    first = frames_rgb[0]
    if all(f.shape == first.shape for f in frames_rgb):
        return torch.from_numpy(np.stack(frames_rgb)).float() / 255.0
    max_h = max(f.shape[0] for f in frames_rgb)
    max_w = max(f.shape[1] for f in frames_rgb)
    padded = []
    for f in frames_rgb:
        canvas = np.zeros((max_h, max_w, 3), dtype=np.uint8)
        canvas[: f.shape[0], : f.shape[1]] = f
        padded.append(canvas)
    return torch.from_numpy(np.stack(padded)).float() / 255.0


# ---------------------------------------------------------------------------
# Stage 1: GLR Landmarks + Tracking
# ---------------------------------------------------------------------------

def run_glr_landmarks(
    bundle: GNMModelBundle,
    frames_rgb: list[np.ndarray],
    frame_indices: list[int],
    timestamps: list[float | None],
    *,
    source_kind: str,
    source_path: str,
    image_size: tuple[int, int],
    fps: float | None,
    detector_mode: str = "tracker_iterative",
    refinement_steps: int = 1,
    progress_cb=None,
) -> GNMLandmarksData:
    """Run GLR detection/tracking + dense 729 landmark prediction over frames."""
    from gnm.prediction.predictors.detectors import (
        iterative_detector,
        sliding_window_detector,
    )
    from gnm.prediction.predictors.trackers import landmark_tracker

    t0 = time.perf_counter()
    lm_model = bundle.ensure_glr()
    num_frames = len(frames_rgb)

    use_sliding = "sliding" in detector_mode
    use_tracker = detector_mode.startswith("tracker") and num_frames > 1
    detector = (
        sliding_window_detector.SlidingWindowDetector(model=lm_model)
        if use_sliding
        else iterative_detector.IterativeDetector(model=lm_model)
    )

    boxes_per_frame: list[Any] = [None] * num_frames
    if use_tracker:
        tracker = landmark_tracker.LandmarkTracker(
            model=lm_model,
            detector=detector,
            verbose=False,
        )
        frames_arr = np.stack(frames_rgb, axis=0)
        tubes = tracker.track_in_video(frames_arr)
        if tubes:
            for i, box in enumerate(tubes[0].boxes[:num_frames]):
                boxes_per_frame[i] = box
    else:
        for i, rgb in enumerate(frames_rgb):
            found = detector.predict_from_image(rgb)
            if found:
                # Pick highest-confidence box (falls back to largest area).
                best = max(
                    found,
                    key=lambda b: (
                        float(getattr(b, "confidence", 0.0)),
                        float((b.xyxy[2] - b.xyxy[0]) * (b.xyxy[3] - b.xyxy[1])),
                    ),
                )
                boxes_per_frame[i] = best
            if progress_cb is not None:
                progress_cb(i + 1, num_frames * 2)

    active_slots = [i for i, b in enumerate(boxes_per_frame) if b is not None]
    detected = np.zeros(num_frames, dtype=bool)
    boxes_xyxy = np.full((num_frames, 4), np.nan, dtype=np.float32)
    box_conf = np.zeros(num_frames, dtype=np.float32)

    meta = lm_model.decoder.metadata
    lm_indices = tuple(int(v) for v in meta.landmark_indices)
    num_landmarks = len(lm_indices)
    links = meta.connectivity
    connectivity = (
        np.asarray([[link.first, link.second] for link in links], dtype=np.int32)
        if links
        else None
    )

    landmarks_2d = np.full((num_frames, num_landmarks, 2), np.nan, dtype=np.float32)
    sigmas_2d = np.full((num_frames, num_landmarks, 1), np.nan, dtype=np.float32)

    if active_slots:
        active_frames = [frames_rgb[i] for i in active_slots]
        active_rois = [lm_model.roi_from_box(boxes_per_frame[i]) for i in active_slots]
        # Process in chunks so ComfyUI progress bar updates smoothly on long videos.
        chunk_sz = 16
        done = 0
        for start in range(0, len(active_slots), chunk_sz):
            _check_comfy_interrupt()
            sl_slots = active_slots[start : start + chunk_sz]
            sl_frames = active_frames[start : start + chunk_sz]
            sl_rois = active_rois[start : start + chunk_sz]
            pred = lm_model.predict_from_rois(
                sl_frames,
                sl_rois,
                refinement_steps=max(0, int(refinement_steps)),
            )
            coords = np.asarray(pred.image_coordinates, dtype=np.float32)
            sigs = (
                np.asarray(pred.image_sigmas, dtype=np.float32)
                if pred.image_sigmas is not None
                else np.ones((len(sl_slots), num_landmarks, 1), dtype=np.float32)
            )
            if sigs.ndim == 2:
                sigs = sigs[..., None]
            elif sigs.shape[-1] == 2:
                sigs = np.mean(sigs, axis=-1, keepdims=True)
            for local_idx, slot in enumerate(sl_slots):
                b = boxes_per_frame[slot]
                detected[slot] = True
                boxes_xyxy[slot] = np.asarray(b.xyxy, dtype=np.float32)
                box_conf[slot] = float(getattr(b, "confidence", 1.0))
                landmarks_2d[slot] = coords[local_idx]
                sigmas_2d[slot] = sigs[local_idx]
            done += len(sl_slots)
            if progress_cb is not None:
                progress_cb(num_frames + done, num_frames * 2)
            if done == len(active_slots) or (done % 64 == 0):
                dt = time.perf_counter() - t0
                print(
                    f"[{TAG}] GLR landmarks: {done}/{len(active_slots)} frames ({dt:.1f}s)",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    print(
        f"[{TAG}] GLR ({bundle.glr_preset}, {detector_mode}): "
        f"{int(detected.sum())}/{num_frames} frames detected in {elapsed:.2f}s "
        f"({elapsed / max(1, num_frames) * 1000:.1f} ms/frame)"
    )
    return GNMLandmarksData(
        frames_rgb=frames_rgb,
        frame_indices=frame_indices,
        timestamps=timestamps,
        source_kind=source_kind,
        source_path=source_path,
        image_size=image_size,
        fps=fps,
        detected=detected,
        boxes_xyxy=boxes_xyxy,
        box_confidences=box_conf,
        landmarks_2d=landmarks_2d,
        sigmas_2d=sigmas_2d,
        landmark_indices=lm_indices,
        connectivity=connectivity,
        glr_preset=bundle.glr_preset,
        detector_mode=detector_mode,
        elapsed_sec=elapsed,
    )


# ---------------------------------------------------------------------------
# Stage 2: GMR 3D Feed-Forward Mesh Prediction
# ---------------------------------------------------------------------------

def _build_camera_K(width: int, height: int, fov_deg: float = 0.0) -> np.ndarray:
    """Build 3x3 OpenCV pinhole camera matrix (matching GNM default focal=max(W,H) if fov_deg<=0)."""
    if fov_deg and float(fov_deg) > 0.0:
        f = 0.5 * float(max(width, height)) / math.tan(math.radians(float(fov_deg) * 0.5))
    else:
        f = float(max(width, height))
    return np.array(
        [[f, 0.0, width * 0.5], [0.0, f, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def run_gmr_predict(
    bundle: GNMModelBundle,
    lm_data: GNMLandmarksData,
    *,
    use_camera_intrinsics: bool = True,
    fov_deg: float = 0.0,
    progress_cb=None,
) -> GNMFitData:
    """Run feed-forward GMRModel over tracked frames to produce initial 3D GNM Head params."""
    from gnm.prediction.predictors.core import camera, rectangle

    t0 = time.perf_counter()
    gmr_model = bundle.ensure_gmr()
    gnm_shape = bundle.ensure_shape()

    num_frames = len(lm_data.frames_rgb)
    width, height = lm_data.image_size
    K_single = _build_camera_K(width, height, fov_deg=fov_deg)
    camera_K = np.broadcast_to(K_single[None, :, :], (num_frames, 3, 3)).copy()

    identity = np.zeros((num_frames, gnm_shape.identity_dim), dtype=np.float32)
    expression = np.zeros((num_frames, gnm_shape.expression_dim), dtype=np.float32)
    rotations = np.zeros((num_frames, gnm_shape.num_joints, 3), dtype=np.float32)
    translation = np.zeros((num_frames, 3), dtype=np.float32)
    detected = np.zeros(num_frames, dtype=bool)

    active_slots: list[int] = []
    active_rois: list[Any] = []
    for i in range(num_frames):
        if not bool(lm_data.detected[i]):
            continue
        pts = lm_data.landmarks_2d[i]
        sigs = lm_data.sigmas_2d[i, :, 0]
        in_frame = (
            np.all(np.isfinite(pts), axis=-1)
            & np.isfinite(sigs)
            & (pts[:, 0] >= 0.0)
            & (pts[:, 0] < float(width))
            & (pts[:, 1] >= 0.0)
            & (pts[:, 1] < float(height))
        )
        roi = None
        if np.any(in_frame) and not rectangle.Rectangle.from_points(pts[in_frame]).is_empty:
            weights = 0.5 / np.maximum(sigs, 1e-3) ** 2
            roi = gmr_model.roi_from_points(pts, weights=weights, mask=in_frame)
        elif np.all(np.isfinite(lm_data.boxes_xyxy[i])):
            xyxy = lm_data.boxes_xyxy[i]
            rect = rectangle.Rectangle(top_left=xyxy[:2], size=xyxy[2:] - xyxy[:2])
            if not rect.is_empty:
                roi = gmr_model.roi_from_box(rect)
        if roi is not None and not roi.source_rectangle.is_empty:
            active_slots.append(i)
            active_rois.append(roi)

    if active_slots:
        chunk_sz = 16
        done = 0
        has_cam_sig = (
            use_camera_intrinsics
            and getattr(gmr_model, "signature", "") == "inference_with_camera_to_image"
        )
        for start in range(0, len(active_slots), chunk_sz):
            _check_comfy_interrupt()
            sl_slots = active_slots[start : start + chunk_sz]
            sl_frames = [lm_data.frames_rgb[s] for s in sl_slots]
            sl_rois = active_rois[start : start + chunk_sz]
            if has_cam_sig:
                if fov_deg and float(fov_deg) > 0.0:
                    intr = camera.PinholeIntrinsics(
                        camera_to_image=np.stack([K_single] * len(sl_slots), axis=0)
                    )
                else:
                    intr = camera.PinholeIntrinsics.from_image_sizes(
                        [(width, height)] * len(sl_slots)
                    )
                    # Record exact GNM intrinsics back into camera_K
                    for local_i, slot in enumerate(sl_slots):
                        camera_K[slot] = np.asarray(
                            intr.camera_to_image[local_i], dtype=np.float32
                        )
                pred = gmr_model.predict_from_rois(
                    sl_frames,
                    sl_rois,
                    camera_to_image=intr.crop(sl_rois),
                )
            else:
                pred = gmr_model.predict_from_rois(sl_frames, sl_rois)

            for local_i, slot in enumerate(sl_slots):
                detected[slot] = True
                identity[slot] = pred.identity[local_i]
                expression[slot] = pred.expression[local_i]
                rotations[slot] = pred.rotations[local_i]
                translation[slot] = pred.translation[local_i]
            done += len(sl_slots)
            if progress_cb is not None:
                progress_cb(done, len(active_slots))
            if done == len(active_slots) or (done % 32 == 0):
                dt = time.perf_counter() - t0
                rate = done / max(dt, 1e-6)
                eta = (len(active_slots) - done) / max(rate, 1e-6)
                print(
                    f"[{TAG}] GMR 3D mesh: {done}/{len(active_slots)} frames "
                    f"({100.0 * done / max(1, len(active_slots)):.0f}%, {rate:.1f} fps, ETA {eta:.0f}s)",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    print(
        f"[{TAG}] GMR ({bundle.gmr_preset}): {int(detected.sum())}/{num_frames} frames "
        f"in {elapsed:.2f}s ({elapsed / max(1, num_frames) * 1000:.1f} ms/frame)"
    )
    return GNMFitData(
        landmarks_data=lm_data,
        stage="gmr",
        detected=detected,
        identity=identity,
        expression=expression,
        rotations=rotations,
        translation=translation,
        camera_K=camera_K,
        gnm_shape=gnm_shape,
        elapsed_sec=elapsed,
        extra_meta={"gmr_preset": bundle.gmr_preset, "fov_deg": float(fov_deg)},
    )


# ---------------------------------------------------------------------------
# Stage 3: JAX FirstOrderFitter
# ---------------------------------------------------------------------------

def run_jax_fitter(
    bundle: GNMModelBundle,
    lm_data: GNMLandmarksData,
    *,
    initial_fit: GNMFitData | None = None,
    scenario_name: str = "video",
    calibration_steps: int = 500,
    temporal_steps: int = 500,
    chunk_size: int = 65,
    max_calibration_frames: int = 60,
    use_pnp_init: bool = True,
    fov_deg: float = 0.0,
) -> GNMFitData:
    """Refine 3D GNM Head fit using Google's JAX FirstOrderFitter with anatomical & temporal losses."""
    require_gnm()
    require_jax()
    import jax.numpy as jnp
    from gnm.prediction.fitter import (
        bounding_box,
        collection as collection_module,
        first_order_fitter,
        forward,
        landmarks as fitter_landmarks,
        parameters as parameters_module,
        sampling as sampling_module,
    )
    from gnm.prediction.fitter.losses import face_losses
    from gnm.prediction.fitter.processors import (
        gmr as gmr_processor,
        image_io,
        intrinsics,
        landmark_weights,
        landmarks as lm_processor,
        pipeline as pipeline_module,
        pnp_initializer,
    )
    from gnm.prediction.fitter.scenarios import (
        collection_builder,
        presets,
        scenario as scenario_module,
    )
    from gnm.shape import gnm_jax

    t0 = time.perf_counter()
    gnm_np = bundle.ensure_shape()
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
    lm_model = bundle.ensure_glr()

    num_frames = len(lm_data.frames_rgb)
    if not np.any(lm_data.detected):
        raise RuntimeError(f"[{TAG}] Fitter received 0 detected frames.")

    scen_key = (scenario_name or "video").strip().lower()
    if num_frames == 1 and scen_key == "video":
        scen_key = "single_image"

    scen_map = {
        "video": scenario_module.Scenario.SINGLE_PERSON_VIDEO,
        "single_image": scenario_module.Scenario.SINGLE_PERSON_IMAGE,
        "same_person_images": scenario_module.Scenario.SINGLE_PERSON_IMAGES,
        "independent_images": scenario_module.Scenario.INDEPENDENT_IMAGES,
    }
    scen_enum = scen_map.get(scen_key, scenario_module.Scenario.SINGLE_PERSON_VIDEO)

    if scen_enum == scenario_module.Scenario.SINGLE_PERSON_IMAGE:
        img_proc = image_io.ImageProcessor.from_image(lm_data.frames_rgb[0])
    elif scen_enum == scenario_module.Scenario.INDEPENDENT_IMAGES:
        img_proc = image_io.ImageProcessor.from_independent_images(lm_data.frames_rgb)
    else:
        img_proc = image_io.ImageProcessor.from_images(lm_data.frames_rgb)

    builder = collection_builder.CollectionBuilder.from_scenario(
        scen_enum,
        gnm_np=gnm_np,
        image_processor=img_proc,
    )

    # Build customized stage schedule based on user step budgets.
    raw_stages = presets.presets_for_scenario(scen_enum)
    custom_stages = []
    cal_steps = max(10, int(calibration_steps))
    tmp_steps = max(10, int(temporal_steps))
    for st in raw_stages:
        if scen_enum == scenario_module.Scenario.SINGLE_PERSON_VIDEO:
            if st.name == "calibration":
                sampler = sampling_module.UniformFrameSampler(
                    max_frames=max(1, min(num_frames, int(max_calibration_frames)))
                )
                custom_stages.append(
                    dataclasses.replace(
                        st,
                        num_steps=cal_steps,
                        learning_rate=presets.warmup_cosine_schedule(cal_steps),
                        sampler=sampler,
                    )
                )
            elif st.name == "temporal_fitting":
                sampler = sampling_module.ChunkSampler(
                    chunk_size=max(8, int(chunk_size)),
                    overlap=1,
                    steps_per_chunk=tmp_steps,
                    freeze_overlap=True,
                )
                custom_stages.append(
                    dataclasses.replace(
                        st,
                        num_steps=tmp_steps,
                        learning_rate=presets.warmup_cosine_schedule(tmp_steps),
                        sampler=sampler,
                    )
                )
            else:
                custom_stages.append(st)
        else:
            steps = min(st.num_steps, cal_steps) if st.name == "rigid_alignment" else cal_steps
            custom_stages.append(
                dataclasses.replace(
                    st,
                    num_steps=steps,
                    learning_rate=presets.warmup_cosine_schedule(steps),
                )
            )

    # Seed image + default GNM/camera parameters via builder.
    observations, fit_params = builder.build()

    # Inject precomputed boxes & 729 landmarks directly (avoids re-running GLR!).
    is_independent = scen_enum == scenario_module.Scenario.INDEPENDENT_IMAGES
    p_dim = num_frames if is_independent else 1
    f_dim = 1 if is_independent else num_frames

    xyxy_pfu = np.full((p_dim, f_dim, 1, 4), np.nan, dtype=np.float32)
    conf_pfu = np.zeros((p_dim, f_dim, 1), dtype=np.float32)
    mask_pfu = np.zeros((p_dim, f_dim, 1), dtype=bool)

    n_lm = lm_data.landmarks_2d.shape[1]
    pts_pfu = np.full((p_dim, f_dim, 1, n_lm, 2), np.nan, dtype=np.float32)
    wts_pfu = np.zeros((p_dim, f_dim, 1, n_lm), dtype=np.float32)
    lm_mask_pfu = np.zeros((p_dim, f_dim, 1, n_lm), dtype=bool)

    for i in range(num_frames):
        pi, fi = (i, 0) if is_independent else (0, i)
        if bool(lm_data.detected[i]):
            xyxy_pfu[pi, fi, 0] = lm_data.boxes_xyxy[i]
            conf_pfu[pi, fi, 0] = lm_data.box_confidences[i]
            mask_pfu[pi, fi, 0] = True
            pts = lm_data.landmarks_2d[i]
            sigs = lm_data.sigmas_2d[i, :, 0]
            valid_pts = np.all(np.isfinite(pts), axis=-1) & np.isfinite(sigs)
            pts_pfu[pi, fi, 0] = pts
            wts_pfu[pi, fi, 0] = np.where(
                valid_pts, 0.5 / np.maximum(sigs, 1e-3) ** 2, 0.0
            )
            lm_mask_pfu[pi, fi, 0] = valid_pts

    dummy_lm_proc = lm_processor.DenseLandmarksProcessor(model=lm_model, refinement_steps=0)
    boxes_obj = bounding_box.BoundingBox.create(
        xyxy=jnp.asarray(xyxy_pfu),
        confidence=jnp.asarray(conf_pfu),
        mask=jnp.asarray(mask_pfu),
    )
    landmarks_obj = fitter_landmarks.Landmarks.create(
        points=jnp.asarray(pts_pfu, dtype=jnp.float32),
        correspondences=dummy_lm_proc.correspondences,
        weights=jnp.asarray(wts_pfu, dtype=jnp.float32),
        mask=jnp.asarray(lm_mask_pfu, dtype=bool),
        connectivity=dummy_lm_proc.connectivity,
    )
    observations = observations.replace(boxes=boxes_obj, landmarks=landmarks_obj)

    # Run OutOfFrameWeights + Intrinsics + GMR init (or seed from initial_fit) + PnP + Fitter.
    procs: list[Any] = [
        landmark_weights.OutOfFrameWeightsProcessor(),
        intrinsics.IntrinsicsFromImageSizeProcessor(
            fov_degrees=float(fov_deg) if fov_deg and float(fov_deg) > 0 else None
        ),
    ]

    if initial_fit is not None and initial_fit.stage in ("gmr", "fitter"):
        # Seed GNM parameters directly from existing GMR fit to avoid running GMR twice!
        gnm_p = fit_params.gnm
        valid = initial_fit.detected
        if is_independent:
            id_arr = initial_fit.identity[:, None, None, :]
            ex_arr = initial_fit.expression[:, None, None, :]
            rot_arr = initial_fit.rotations[:, None, None, :, :]
            tr_arr = initial_fit.translation[:, None, None, :]
        else:
            mean_id = (
                initial_fit.identity[valid].mean(axis=0, keepdims=True)
                if np.any(valid)
                else initial_fit.identity[:1]
            )
            id_arr = mean_id[:, None, None, :]
            ex_arr = initial_fit.expression[None, :, None, :]
            rot_arr = initial_fit.rotations[None, :, None, :, :]
            tr_arr = initial_fit.translation[None, :, None, :]
        gnm_p = gnm_p.replace(
            identity=gnm_p.identity.replace(value=jnp.asarray(id_arr, dtype=jnp.float32)),
            expression=gnm_p.expression.replace(value=jnp.asarray(ex_arr, dtype=jnp.float32)),
            rotations=gnm_p.rotations.replace(value=jnp.asarray(rot_arr, dtype=jnp.float32)),
            translation=gnm_p.translation.replace(value=jnp.asarray(tr_arr, dtype=jnp.float32)),
        )
        fit_params = fit_params.replace(gnm=gnm_p)
    else:
        gmr_model = bundle.ensure_gmr()
        procs.append(gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np))

    if use_pnp_init:
        procs.append(pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np))

    fitter = first_order_fitter.FirstOrderFitter(
        stages=tuple(custom_stages),
        forward_fn=lambda p, c: forward.landmark_fitting_forward(
            gnm_jnp=gnm_jnp, parameters=p, collection=c
        ),
        losses=face_losses.build_face_loss(gnm_np=gnm_np),
        verbose=True,
    )
    procs.append(fitter)

    pipe = pipeline_module.ProcessorPipeline(processors=tuple(procs))
    print(
        f"[{TAG}] Running JAX FirstOrderFitter (scenario={scen_key}, "
        f"frames={num_frames}, cal_steps={cal_steps}, temporal_steps={tmp_steps})..."
    )
    observations, fitted_params = pipe.process(observations, fit_params)

    # Broadcast fitted GNM + Camera params back to per-frame (N, ...) numpy arrays.
    b_gnm = fitted_params.gnm.broadcast_to((p_dim, f_dim, 1))
    b_cam = fitted_params.camera.broadcast_to((p_dim, f_dim, 1))

    id_np = np.asarray(b_gnm.identity.value, dtype=np.float32).reshape(num_frames, -1)
    ex_np = np.asarray(b_gnm.expression.value, dtype=np.float32).reshape(num_frames, -1)
    rot_np = np.asarray(b_gnm.rotations.value, dtype=np.float32).reshape(
        num_frames, gnm_np.num_joints, 3
    )
    tr_np = np.asarray(b_gnm.translation.value, dtype=np.float32).reshape(num_frames, 3)

    # Extract fitted camera K, R, position.
    from scipy.spatial.transform import Rotation

    fl = np.asarray(b_cam.focal_length.value, dtype=np.float32).reshape(num_frames, 2)
    pp = np.asarray(b_cam.principal_point.value, dtype=np.float32).reshape(num_frames, 2)
    cam_K = np.zeros((num_frames, 3, 3), dtype=np.float32)
    cam_K[:, 0, 0] = fl[:, 0]
    cam_K[:, 1, 1] = fl[:, 1]
    cam_K[:, 0, 2] = pp[:, 0]
    cam_K[:, 1, 2] = pp[:, 1]
    cam_K[:, 2, 2] = 1.0

    cam_rot_aa = np.asarray(b_cam.rotation.value, dtype=np.float32).reshape(num_frames, 3)
    cam_R = Rotation.from_rotvec(cam_rot_aa).as_matrix().astype(np.float32)
    cam_t = np.asarray(b_cam.position.value, dtype=np.float32).reshape(num_frames, 3)

    elapsed = time.perf_counter() - t0
    print(
        f"[{TAG}] JAX Fitter complete ({num_frames} frames in {elapsed:.2f}s, "
        f"{elapsed / max(1, num_frames) * 1000:.1f} ms/frame)"
    )
    return GNMFitData(
        landmarks_data=lm_data,
        stage="fitter",
        detected=lm_data.detected.copy(),
        identity=id_np,
        expression=ex_np,
        rotations=rot_np,
        translation=tr_np,
        camera_K=cam_K,
        camera_R=cam_R,
        camera_t=cam_t,
        gnm_shape=gnm_np,
        elapsed_sec=elapsed,
        extra_meta={
            "scenario": scen_key,
            "calibration_steps": cal_steps,
            "temporal_steps": tmp_steps,
            "chunk_size": int(chunk_size),
        },
    )


# ---------------------------------------------------------------------------
# Stage A fallback: GLR-only 729-landmark PnP pose fit
# ---------------------------------------------------------------------------

def build_glr_only_fit(
    bundle: GNMModelBundle,
    lm_data: GNMLandmarksData,
    *,
    fov_deg: float = 0.0,
) -> GNMFitData:
    """Create a GNMFitData using GLR's 729 2D landmarks + neutral GNM 3D landmark PnP."""
    t0 = time.perf_counter()
    gnm_shape = bundle.ensure_shape()
    num_frames = len(lm_data.frames_rgb)
    width, height = lm_data.image_size
    K_single = _build_camera_K(width, height, fov_deg=fov_deg)
    camera_K = np.broadcast_to(K_single[None, :, :], (num_frames, 3, 3)).copy()

    z_id = np.zeros(gnm_shape.identity_dim, dtype=np.float32)
    z_ex = np.zeros(gnm_shape.expression_dim, dtype=np.float32)
    z_rot = np.zeros((gnm_shape.num_joints, 3), dtype=np.float32)
    z_tr = np.zeros(3, dtype=np.float32)
    rest_verts = gnm_shape(identity=z_id, expression=z_ex, rotations=z_rot, translation=z_tr)
    lm_idx = np.asarray(lm_data.landmark_indices, dtype=np.int64)
    rest_lm = np.asarray(rest_verts[lm_idx], dtype=np.float64)
    # Use the 663 facial landmarks (exclude 66 intraoral tongue landmarks if present)
    face_mask_base = np.ones(len(lm_idx), dtype=bool)
    if len(lm_idx) > 663:
        face_mask_base[663:] = False

    neck_pivot = np.asarray(gnm_shape.template_joint_positions[0], dtype=np.float64)

    identity = np.zeros((num_frames, gnm_shape.identity_dim), dtype=np.float32)
    expression = np.zeros((num_frames, gnm_shape.expression_dim), dtype=np.float32)
    rotations = np.zeros((num_frames, gnm_shape.num_joints, 3), dtype=np.float32)
    translation = np.zeros((num_frames, 3), dtype=np.float32)
    detected = np.zeros(num_frames, dtype=bool)

    prev_rt = None
    for i in range(num_frames):
        if not bool(lm_data.detected[i]):
            continue
        pts = lm_data.landmarks_2d[i].astype(np.float64)
        sigs = lm_data.sigmas_2d[i, :, 0].astype(np.float64)
        valid = face_mask_base & np.all(np.isfinite(pts), axis=-1) & np.isfinite(sigs)
        if valid.sum() < 6:
            continue
        # Select the top 128 lowest-sigma facial landmarks for robust PnP
        valid_idx = np.where(valid)[0]
        if len(valid_idx) > 128:
            order = np.argsort(sigs[valid_idx])[:128]
            use_idx = valid_idx[order]
        else:
            use_idx = valid_idx

        obj_pts = rest_lm[use_idx]
        img_pts = pts[use_idx]
        ok = False
        rvec = None
        tvec = None
        if prev_rt is not None:
            try:
                ok, rvec, tvec = cv2.solvePnP(
                    obj_pts,
                    img_pts,
                    K_single.astype(np.float64),
                    None,
                    prev_rt[0].copy(),
                    prev_rt[1].copy(),
                    useExtrinsicGuess=True,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
            except cv2.error:
                ok = False
        if not ok:
            try:
                ok, rvec, tvec = cv2.solvePnP(
                    obj_pts,
                    img_pts,
                    K_single.astype(np.float64),
                    None,
                    flags=cv2.SOLVEPNP_SQPNP,
                )
            except cv2.error:
                ok = False
        if not ok or rvec is None or tvec is None:
            continue

        R, _ = cv2.Rodrigues(rvec)
        # GNM root rotation rotates around neck_pivot:
        # X_cam = R @ (X_rest - neck_pivot) + neck_pivot + translation
        # Whereas solvePnP gives: X_cam = R @ X_rest + tvec
        # => translation = tvec + R @ neck_pivot - neck_pivot
        t_gnm = tvec.reshape(3) + R @ neck_pivot - neck_pivot
        rotations[i, 0] = rvec.reshape(3).astype(np.float32)
        translation[i] = t_gnm.astype(np.float32)
        detected[i] = True
        prev_rt = (rvec, tvec)

    return GNMFitData(
        landmarks_data=lm_data,
        stage="glr_only",
        detected=detected,
        identity=identity,
        expression=expression,
        rotations=rotations,
        translation=translation,
        camera_K=camera_K,
        gnm_shape=gnm_shape,
        elapsed_sec=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Exact Head Pose Convention (matches CRT_FacePoseMPFaceMesh sign-for-sign)
# ---------------------------------------------------------------------------

def _euler_from_cv_rotation(R: np.ndarray) -> tuple[float, float, float]:
    """Identical to Face_Pose_MP_FaceMesh._euler_from_rotation:
      yaw_deg   > 0 : face turned toward image right (subject's left)
      pitch_deg > 0 : face looking down
      roll_deg  > 0 : top of head tilted toward image right (clockwise to viewer)
    """
    yaw_y = math.atan2(float(R[0, 2]), float(R[2, 2]))
    pitch_x = math.atan2(-float(R[1, 2]), math.hypot(float(R[0, 2]), float(R[2, 2])))
    roll_z = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return -math.degrees(yaw_y), math.degrees(pitch_x), math.degrees(roll_z)


def head_rotation_to_crt_pose(
    rotations_4x3: np.ndarray,
    camera_R: np.ndarray | None = None,
) -> tuple[float, float, float, np.ndarray]:
    """Convert GNM per-frame joint rotations (4, 3) axis-angle -> (yaw, pitch, roll, R_cv_3x3).

    GNM head world orientation is R_neck @ R_head (joint 0 -> joint 1).
    Camera space orientation is R_cam @ R_neck @ R_head.
    Right-multiplying by diag(1, -1, -1) maps GNM rest (+Y up, +Z toward viewer) to
    OpenCV canonical frontal head (+Y down, +Z away from viewer) so identity = frontal.
    """
    from scipy.spatial.transform import Rotation

    R_neck = Rotation.from_rotvec(np.asarray(rotations_4x3[0], dtype=np.float64)).as_matrix()
    R_head = Rotation.from_rotvec(np.asarray(rotations_4x3[1], dtype=np.float64)).as_matrix()
    R_world = R_neck @ R_head
    if camera_R is not None:
        R_world = np.asarray(camera_R, dtype=np.float64) @ R_world
    R_cv = R_world @ _GNM_TO_CV_DIAG
    yaw, pitch, roll = _euler_from_cv_rotation(R_cv)
    return float(yaw), float(pitch), float(roll), R_cv


def _wrap_degrees(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def _round(value, digits: int = 4):
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def project_gnm_points(
    points_3d: np.ndarray,
    K: np.ndarray,
    camera_R: np.ndarray | None = None,
    camera_t: np.ndarray | None = None,
) -> np.ndarray:
    """Project (..., N, 3) 3D world points into 2D image pixels using GNM pinhole camera."""
    pts = np.asarray(points_3d, dtype=np.float64)
    if camera_t is not None:
        pts = pts - np.asarray(camera_t, dtype=np.float64)
    if camera_R is not None:
        pts = pts @ np.asarray(camera_R, dtype=np.float64).T
    z = np.where(np.abs(pts[..., 2:3]) < 1e-6, 1e-6, pts[..., 2:3])
    nx = pts[..., 0:1] / z
    ny = pts[..., 1:2] / z
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    px = fx * nx + cx
    py = fy * ny + cy
    return np.concatenate([px, py], axis=-1)


# ---------------------------------------------------------------------------
# OpenCV Overlays (zero Mitsuba/LLVM dependency)
# ---------------------------------------------------------------------------

def draw_landmarks_overlay(
    rgb_np: np.ndarray,
    bbox: np.ndarray | None,
    coords_2d: np.ndarray | None,
    sigmas_2d: np.ndarray | None = None,
    connectivity: np.ndarray | None = None,
    draw_connectivity: bool = True,
    text_lines: list[str] | None = None,
) -> np.ndarray:
    canvas = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
    h, w = canvas.shape[:2]

    if bbox is not None and np.all(np.isfinite(bbox)):
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 120), 2)

    if coords_2d is not None and np.any(np.isfinite(coords_2d)):
        if draw_connectivity and connectivity is not None and len(connectivity) > 0:
            for a, b in connectivity:
                pa = coords_2d[a]
                pb = coords_2d[b]
                if np.all(np.isfinite(pa)) and np.all(np.isfinite(pb)):
                    cv2.line(
                        canvas,
                        (int(round(float(pa[0]))), int(round(float(pa[1])))),
                        (int(round(float(pb[0]))), int(round(float(pb[1])))),
                        (60, 180, 90),
                        1,
                        cv2.LINE_AA,
                    )
        radius = max(1, min(2, min(w, h) // 360))
        sigs = sigmas_2d[:, 0] if (sigmas_2d is not None and sigmas_2d.ndim == 2) else None
        for idx, pt in enumerate(coords_2d):
            if not np.all(np.isfinite(pt)):
                continue
            # Color by uncertainty: crisp green (low sigma) -> yellow -> orange/red (high sigma)
            if sigs is not None and np.isfinite(sigs[idx]):
                t = min(1.0, max(0.0, float(sigs[idx]) / 8.0))
                color = (0, int(round(255 * (1.0 - 0.65 * t))), int(round(255 * t)))
            else:
                color = (0, 255, 100)
            cv2.circle(
                canvas,
                (int(round(float(pt[0]))), int(round(float(pt[1])))),
                radius,
                color,
                -1,
            )

    if text_lines:
        _draw_hud_text(canvas, text_lines)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def draw_gnm_fit_overlay(
    rgb_np: np.ndarray,
    *,
    bbox: np.ndarray | None = None,
    proj_landmarks: np.ndarray | None = None,
    glr_landmarks: np.ndarray | None = None,
    connectivity: np.ndarray | None = None,
    R_cv: np.ndarray | None = None,
    axis_origin_px: tuple[float, float] | None = None,
    text_lines: list[str] | None = None,
    openxr_values: np.ndarray | None = None,
    openxr_names: tuple[str, ...] | None = None,
    draw_blendshape_bars: bool = True,
) -> np.ndarray:
    canvas = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
    h, w = canvas.shape[:2]

    if bbox is not None and np.all(np.isfinite(bbox)):
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (80, 200, 255), 1)

    # Faint green dots for raw GLR 2D landmarks (so reprojection error vs fitted 3D is visible!)
    if glr_landmarks is not None and np.any(np.isfinite(glr_landmarks)):
        for pt in glr_landmarks[::2]:
            if np.all(np.isfinite(pt)):
                cv2.circle(
                    canvas,
                    (int(round(float(pt[0]))), int(round(float(pt[1])))),
                    1,
                    (0, 210, 80),
                    -1,
                )

    # Cyan wireframe + points for projected 3D GNM landmarks
    if proj_landmarks is not None and np.any(np.isfinite(proj_landmarks)):
        if connectivity is not None and len(connectivity) > 0:
            for a, b in connectivity:
                pa = proj_landmarks[a]
                pb = proj_landmarks[b]
                if np.all(np.isfinite(pa)) and np.all(np.isfinite(pb)):
                    cv2.line(
                        canvas,
                        (int(round(float(pa[0]))), int(round(float(pa[1])))),
                        (int(round(float(pb[0]))), int(round(float(pb[1])))),
                        (255, 210, 60),
                        1,
                        cv2.LINE_AA,
                    )
        radius = max(1, min(2, min(w, h) // 360))
        for pt in proj_landmarks:
            if np.all(np.isfinite(pt)):
                cv2.circle(
                    canvas,
                    (int(round(float(pt[0]))), int(round(float(pt[1])))),
                    radius,
                    (255, 235, 100),
                    -1,
                )

    # 3D Head axes (identical colors to CRT_FacePoseMPFaceMesh: X red, Y green, Z blue)
    if R_cv is not None and axis_origin_px is not None:
        ox, oy = int(round(float(axis_origin_px[0]))), int(round(float(axis_origin_px[1])))
        axis_len = max(
            24.0,
            0.35 * float(bbox[2] - bbox[0])
            if (bbox is not None and np.all(np.isfinite(bbox)))
            else 48.0,
        )
        colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # BGR: X red, Y green, Z blue
        for col in range(3):
            vec = R_cv[:, col] * axis_len
            end = (int(round(ox + vec[0])), int(round(oy + vec[1])))
            cv2.line(canvas, (ox, oy), end, colors[col], 2, cv2.LINE_AA)

    if text_lines:
        _draw_hud_text(canvas, text_lines)

    # Optional OpenXR top-10 active blendshape mini HUD on top-right
    if (
        draw_blendshape_bars
        and openxr_values is not None
        and openxr_names is not None
        and len(openxr_values) == len(openxr_names)
    ):
        top_k = min(10, len(openxr_values))
        top_idx = np.argsort(-openxr_values)[:top_k]
        bar_w = min(140, max(70, w // 6))
        panel_w = bar_w + 150
        if w >= panel_w + 20 and h >= 220:
            x0 = w - panel_w - 8
            y0 = 10
            row_h = 18
            panel_h = top_k * row_h + 14
            overlay = canvas.copy()
            cv2.rectangle(overlay, (x0 - 6, y0 - 4), (w - 4, y0 + panel_h), (15, 18, 22), -1)
            cv2.addWeighted(overlay, 0.58, canvas, 0.42, 0.0, canvas)
            for r_i, idx in enumerate(top_idx):
                val = float(np.clip(openxr_values[idx], 0.0, 1.0))
                name = openxr_names[idx][:20]
                ry = y0 + 14 + r_i * row_h
                cv2.putText(
                    canvas,
                    name,
                    (x0, ry),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (230, 235, 240),
                    1,
                    cv2.LINE_AA,
                )
                bx = x0 + 142
                cv2.rectangle(canvas, (bx, ry - 9), (bx + bar_w, ry - 1), (60, 65, 75), -1)
                fill_w = int(round(bar_w * val))
                if fill_w > 0:
                    cv2.rectangle(
                        canvas, (bx, ry - 9), (bx + fill_w, ry - 1), (80, 220, 255), -1
                    )

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def _draw_hud_text(canvas: np.ndarray, text_lines: list[str]) -> None:
    h, w = canvas.shape[:2]
    scale = min(1.0, max(0.4, min(w, h) / 480.0))
    thickness = max(1, int(round(2 * scale)))
    y = int(24 * scale) + 4
    for line in text_lines:
        cv2.putText(
            canvas, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA
        )
        cv2.putText(
            canvas, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA
        )
        y += int(26 * scale) + 4


# ---------------------------------------------------------------------------
# Pose Payload, CSV, and Stability Metrics (A/B comparison with MP FaceMesh)
# ---------------------------------------------------------------------------

def build_pose_and_comparison_outputs(
    fit: GNMFitData,
    *,
    smoothing_alpha: float = 1.0,
    fill_missing: bool = True,
    draw_overlay: bool = True,
    draw_blendshape_bars: bool = True,
    include_landmarks: bool = False,
    include_gnm_params: bool = False,
    include_openxr_in_pose_json: bool = True,
) -> tuple[torch.Tensor, str, str, str, float, int]:
    """Produce (pose_overlay, pose_json, pose_csv, blendshapes_csv, detection_ratio, frames_processed)."""
    lm_data = fit.landmarks_data
    num_frames = len(lm_data.frames_rgb)
    width, height = lm_data.image_size
    gnm_shape = fit.gnm_shape
    lm_idx = np.asarray(lm_data.landmark_indices, dtype=np.int64)

    # Identify a stable frontal nose-tip landmark index for drawing pose axes.
    axis_lm_local = 0
    if gnm_shape is not None:
        z_v = gnm_shape(
            identity=np.zeros(gnm_shape.identity_dim, dtype=np.float32),
            expression=np.zeros(gnm_shape.expression_dim, dtype=np.float32),
            rotations=np.zeros((gnm_shape.num_joints, 3), dtype=np.float32),
            translation=np.zeros(3, dtype=np.float32),
        )
        axis_lm_local = int(np.argmax(z_v[lm_idx, 2]))

    results: list[dict[str, Any]] = []
    output_frames: list[np.ndarray] = []
    ema: list[float] | None = None
    last_pose: tuple[float, float, float, np.ndarray] | None = None
    detected_count = 0
    reproj_rms_list: list[float] = []
    sigma_means: list[float] = []

    for i in range(num_frames):
        frame_index = lm_data.frame_indices[i]
        ts = lm_data.timestamps[i]
        rgb = lm_data.frames_rgb[i]
        is_det = bool(fit.detected[i])
        bbox = lm_data.boxes_xyxy[i] if bool(lm_data.detected[i]) else None

        entry: dict[str, Any] = {
            "frame": int(frame_index),
            "timestamp_sec": _round(ts, 4),
            "detected": False,
            "interpolated": False,
            "score": None,
            "bbox_xyxy": None,
            "yaw_deg": None,
            "pitch_deg": None,
            "roll_deg": None,
            "rotation_matrix": None,
            "reprojection_rms_px": None,
            "mean_landmark_sigma_px": None,
            "translation_m": None,
            "left_eye_rotvec": None,
            "right_eye_rotvec": None,
        }
        if include_landmarks:
            entry["landmarks_norm"] = None
        if include_gnm_params:
            entry["gnm_identity"] = None
            entry["gnm_expression"] = None
            entry["gnm_rotations"] = None

        proj_lm = None
        R_cv = None
        reproj_rms = None
        mean_sigma = None

        if is_det:
            detected_count += 1
            entry["detected"] = True
            entry["score"] = _round(float(lm_data.box_confidences[i]), 4)
            if bbox is not None and np.all(np.isfinite(bbox)):
                entry["bbox_xyxy"] = [_round(float(v), 2) for v in bbox]

            cam_R_i = fit.camera_R[i] if fit.camera_R is not None else None
            cam_t_i = fit.camera_t[i] if fit.camera_t is not None else None
            yaw, pitch, roll, R_cv = head_rotation_to_crt_pose(fit.rotations[i], cam_R_i)
            last_pose = (yaw, pitch, roll, R_cv)

            entry["translation_m"] = [_round(float(v), 5) for v in fit.translation[i]]
            entry["left_eye_rotvec"] = [_round(float(v), 5) for v in fit.rotations[i, 2]]
            entry["right_eye_rotvec"] = [_round(float(v), 5) for v in fit.rotations[i, 3]]

            # Project 3D GNM landmarks for reprojection RMS & overlay (skip heavy 17k-vert eval when draw_overlay=False)
            if draw_overlay and gnm_shape is not None:
                verts_i = gnm_shape(
                    identity=fit.identity[i],
                    expression=fit.expression[i],
                    rotations=fit.rotations[i],
                    translation=fit.translation[i],
                )
                lm3d = verts_i[lm_idx]
                proj_lm = project_gnm_points(lm3d, fit.camera_K[i], cam_R_i, cam_t_i)
                glr_pts = lm_data.landmarks_2d[i]
                valid_cmp = np.all(np.isfinite(glr_pts), axis=-1) & np.all(
                    np.isfinite(proj_lm), axis=-1
                )
                if np.any(valid_cmp):
                    diff = proj_lm[valid_cmp] - glr_pts[valid_cmp]
                    reproj_rms = float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))
                    reproj_rms_list.append(reproj_rms)

            sigs = lm_data.sigmas_2d[i, :, 0]
            if np.any(np.isfinite(sigs)):
                mean_sigma = float(np.nanmean(sigs))
                sigma_means.append(mean_sigma)

            if include_landmarks and np.any(np.isfinite(lm_data.landmarks_2d[i])):
                pts = lm_data.landmarks_2d[i]
                norm = np.empty((pts.shape[0], 3), dtype=np.float64)
                norm[:, 0] = pts[:, 0] / max(1, width)
                norm[:, 1] = pts[:, 1] / max(1, height)
                norm[:, 2] = lm_data.sigmas_2d[i, :, 0] / max(1, max(width, height))
                entry["landmarks_norm"] = [[_round(v, 5) for v in row] for row in norm]

            if include_gnm_params:
                entry["gnm_identity"] = [_round(v, 5) for v in fit.identity[i]]
                entry["gnm_expression"] = [_round(v, 5) for v in fit.expression[i]]
                entry["gnm_rotations"] = [
                    [_round(v, 5) for v in row] for row in fit.rotations[i]
                ]

            if (
                include_openxr_in_pose_json
                and fit.openxr_blendshapes is not None
                and fit.openxr_names is not None
            ):
                entry["openxr_blendshapes"] = {
                    name: _round(float(fit.openxr_blendshapes[i, j]), 4)
                    for j, name in enumerate(fit.openxr_names)
                }

            angles = [yaw, pitch, roll]
            if ema is None or float(smoothing_alpha) >= 1.0:
                ema = list(angles)
            else:
                alpha = float(smoothing_alpha)
                ema = [
                    _wrap_degrees(prev + alpha * _wrap_degrees(cur - prev))
                    for prev, cur in zip(ema, angles)
                ]
            entry["yaw_deg"] = _round(ema[0])
            entry["pitch_deg"] = _round(ema[1])
            entry["roll_deg"] = _round(ema[2])
            entry["rotation_matrix"] = [[_round(v, 6) for v in row] for row in R_cv]
            entry["reprojection_rms_px"] = _round(reproj_rms, 3)
            entry["mean_landmark_sigma_px"] = _round(mean_sigma, 3)

        elif fill_missing and last_pose is not None and ema is not None:
            entry["interpolated"] = True
            entry["yaw_deg"] = _round(ema[0])
            entry["pitch_deg"] = _round(ema[1])
            entry["roll_deg"] = _round(ema[2])
            entry["rotation_matrix"] = [[_round(v, 6) for v in row] for row in last_pose[3]]

        if draw_overlay:
            if entry["detected"]:
                lines = [
                    f"GNM ({fit.stage})  yaw {entry['yaw_deg']:+.1f}  pitch {entry['pitch_deg']:+.1f}  roll {entry['roll_deg']:+.1f}"
                ]
                if reproj_rms is not None:
                    lines.append(
                        f"reproj_rms {reproj_rms:.2f}px  sigma {mean_sigma:.2f}px"
                        if mean_sigma is not None
                        else f"reproj_rms {reproj_rms:.2f}px"
                    )
            elif entry["interpolated"]:
                lines = [
                    f"GNM ({fit.stage}) NO FACE (held pose)",
                    f"yaw {entry['yaw_deg']:+.1f}  pitch {entry['pitch_deg']:+.1f}  roll {entry['roll_deg']:+.1f}",
                ]
            else:
                lines = [f"GNM ({fit.stage}) NO FACE"]

            origin_px = None
            if proj_lm is not None and np.all(np.isfinite(proj_lm[axis_lm_local])):
                origin_px = (float(proj_lm[axis_lm_local, 0]), float(proj_lm[axis_lm_local, 1]))
            elif is_det and np.all(np.isfinite(lm_data.landmarks_2d[i, axis_lm_local])):
                origin_px = (
                    float(lm_data.landmarks_2d[i, axis_lm_local, 0]),
                    float(lm_data.landmarks_2d[i, axis_lm_local, 1]),
                )

            oxr_vals = (
                fit.openxr_blendshapes[i]
                if (is_det and fit.openxr_blendshapes is not None)
                else None
            )
            output_frames.append(
                draw_gnm_fit_overlay(
                    rgb,
                    bbox=bbox,
                    proj_landmarks=proj_lm,
                    glr_landmarks=lm_data.landmarks_2d[i] if is_det else None,
                    connectivity=lm_data.connectivity,
                    R_cv=R_cv if is_det else None,
                    axis_origin_px=origin_px,
                    text_lines=lines,
                    openxr_values=oxr_vals,
                    openxr_names=fit.openxr_names,
                    draw_blendshape_bars=draw_blendshape_bars,
                )
            )
        else:
            output_frames.append(rgb)

        results.append(entry)

    ratio = (detected_count / num_frames) if num_frames else 0.0

    def _angle_stats(key: str):
        vals = [r[key] for r in results if r["detected"] and r[key] is not None]
        if not vals:
            return {"mean": None, "min": None, "max": None, "vel_rms": None, "jitter_rms": None}
        arr = np.asarray(vals, dtype=np.float64)
        vel = np.diff(arr) if len(arr) >= 2 else np.array([], dtype=np.float64)
        acc = np.diff(vel) if len(vel) >= 2 else np.array([], dtype=np.float64)
        return {
            "mean": _round(float(arr.mean()), 3),
            "min": _round(float(arr.min()), 3),
            "max": _round(float(arr.max()), 3),
            "vel_rms": _round(float(np.sqrt(np.mean(vel * vel))), 4) if len(vel) else 0.0,
            "jitter_rms": _round(float(np.sqrt(np.mean(acc * acc))), 4) if len(acc) else 0.0,
        }

    payload = {
        "model": f"google/GNM-v4 ({fit.stage})",
        "source": lm_data.source_kind,
        "source_path": lm_data.source_path,
        "image_size": [int(width), int(height)],
        "landmark_count": int(len(lm_data.landmark_indices)),
        "angle_convention": "yaw>0 toward image right; pitch>0 looking down; roll>0 top of head toward image right",
        "settings": {
            "stage": fit.stage,
            "glr_preset": lm_data.glr_preset,
            "detector_mode": lm_data.detector_mode,
            "smoothing_alpha": float(smoothing_alpha),
            "fill_missing": bool(fill_missing),
            "openxr_postprocessed": bool(fit.openxr_postprocessed),
            **fit.extra_meta,
        },
        "summary": {
            "frames_processed": num_frames,
            "frames_detected": detected_count,
            "detection_ratio": _round(ratio, 4),
            "yaw_deg": _angle_stats("yaw_deg"),
            "pitch_deg": _angle_stats("pitch_deg"),
            "roll_deg": _angle_stats("roll_deg"),
            "reprojection_rms_px_mean": _round(float(np.mean(reproj_rms_list)), 3)
            if reproj_rms_list
            else None,
            "mean_landmark_sigma_px": _round(float(np.mean(sigma_means)), 3)
            if sigma_means
            else None,
            "glr_elapsed_sec": _round(lm_data.elapsed_sec, 3),
            "fit_elapsed_sec": _round(fit.elapsed_sec, 3),
        },
        "frames": results,
    }
    pose_json = json.dumps(payload, indent=2)

    # Pose CSV: exact same first 13 columns as CRT_FacePoseMPFaceMesh + GNM extras
    csv_lines = [
        "frame,timestamp_sec,detected,interpolated,yaw_deg,pitch_deg,roll_deg,score,"
        "bbox_x1,bbox_y1,bbox_x2,bbox_y2,reprojection_rms_px,mean_landmark_sigma_px"
    ]
    for r in results:
        b = r["bbox_xyxy"] or [None] * 4

        def _cell(v):
            return "" if v is None else str(v)

        csv_lines.append(
            ",".join(
                _cell(v)
                for v in [
                    r["frame"],
                    r["timestamp_sec"],
                    int(r["detected"]),
                    int(r["interpolated"]),
                    r["yaw_deg"],
                    r["pitch_deg"],
                    r["roll_deg"],
                    r["score"],
                    b[0],
                    b[1],
                    b[2],
                    b[3],
                    r["reprojection_rms_px"],
                    r["mean_landmark_sigma_px"],
                ]
            )
        )
    pose_csv = "\n".join(csv_lines)

    blendshapes_csv = format_openxr_csv(fit)
    stacked = frames_to_comfy_tensor(output_frames)
    return stacked, pose_json, pose_csv, blendshapes_csv, float(ratio), int(num_frames)


def format_openxr_csv(fit: GNMFitData) -> str:
    """Format 68 OpenXR blendshapes per frame as CSV (empty string if not computed)."""
    if fit.openxr_blendshapes is None or fit.openxr_names is None:
        return ""
    lm_data = fit.landmarks_data
    header = ["frame", "timestamp_sec", "detected"] + list(fit.openxr_names)
    lines = [",".join(header)]
    for i in range(len(lm_data.frame_indices)):
        ts = _round(lm_data.timestamps[i], 4)
        det = int(bool(fit.detected[i]))
        vals = (
            [f"{float(v):.5f}" for v in fit.openxr_blendshapes[i]]
            if det
            else [""] * len(fit.openxr_names)
        )
        lines.append(
            ",".join([str(lm_data.frame_indices[i]), "" if ts is None else str(ts), str(det)] + vals)
        )
    return "\n".join(lines)


def format_openxr_json(fit: GNMFitData) -> str:
    """Format 68 OpenXR blendshapes per frame as structured JSON."""
    if fit.openxr_blendshapes is None or fit.openxr_names is None:
        return json.dumps({"blendshape_names": [], "frames": []}, indent=2)
    lm_data = fit.landmarks_data
    frames_out = []
    for i in range(len(lm_data.frame_indices)):
        det = bool(fit.detected[i])
        frames_out.append(
            {
                "frame": int(lm_data.frame_indices[i]),
                "timestamp_sec": _round(lm_data.timestamps[i], 4),
                "detected": det,
                "blendshapes": (
                    {
                        name: _round(float(fit.openxr_blendshapes[i, j]), 5)
                        for j, name in enumerate(fit.openxr_names)
                    }
                    if det
                    else None
                ),
            }
        )
    payload = {
        "model": "google/gnm-expression-mapper-v4",
        "stage": fit.stage,
        "postprocessed": bool(fit.openxr_postprocessed),
        "blendshape_count": len(fit.openxr_names),
        "blendshape_names": list(fit.openxr_names),
        "frames": frames_out,
    }
    return json.dumps(payload, indent=2)


# ---------------------------------------------------------------------------
# Blender-Ready Animated GLB Exporter
# ---------------------------------------------------------------------------

def _resolve_output_glb_path(save_path: str) -> Path:
    out_path = Path(save_path.strip().strip('"')).expanduser()
    if not out_path.is_absolute():
        try:
            import folder_paths

            out_path = Path(folder_paths.get_output_directory()) / out_path
        except Exception:
            out_path = out_path.resolve()
    if out_path.suffix.lower() != ".glb":
        out_path = out_path.with_suffix(".glb")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return out_path


def _pack_glb(gltf: dict[str, Any], blob: bytearray, save_path: str) -> Path:
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)
    bin_bytes = bytes(blob) + b"\x00" * ((4 - len(blob) % 4) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    payload = (
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A)
        + json_bytes
        + struct.pack("<II", len(bin_bytes), 0x004E4942)
        + bin_bytes
    )
    out_path = _resolve_output_glb_path(save_path)
    out_path.write_bytes(payload)
    return out_path


def _compute_vertex_normals_np(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    lens = np.linalg.norm(vn, axis=-1, keepdims=True)
    vn = np.where(lens > 1e-12, vn / np.maximum(lens, 1e-12), np.array([0.0, 0.0, 1.0]))
    return vn.astype(np.float32)


def _compute_times(lm_data: GNMLandmarksData, sampled_slots: list[int], fps_fallback: float) -> np.ndarray:
    ts = [lm_data.timestamps[s] for s in sampled_slots]
    if all(t is not None for t in ts):
        t_arr = np.array(ts, dtype=np.float64)
        t_arr = t_arr - t_arr[0]
        if len(t_arr) <= 1 or bool(np.all(np.diff(t_arr) > 0)):
            return t_arr.astype(np.float32)
    fps = float(lm_data.fps or fps_fallback or 24.0)
    if fps <= 0:
        fps = 24.0
    step_idx = np.array([lm_data.frame_indices[s] for s in sampled_slots], dtype=np.float64)
    step_idx = step_idx - step_idx[0]
    if len(step_idx) > 1 and np.all(np.diff(step_idx) > 0):
        return (step_idx / fps).astype(np.float32)
    return (np.arange(len(sampled_slots), dtype=np.float64) / fps).astype(np.float32)


def export_gnm_glb(
    fit: GNMFitData,
    save_path: str,
    *,
    glb_mode: str = "gnm_head_openxr",
    fps_fallback: float = 24.0,
    every_n_frames: int = 1,
    bundle: GNMModelBundle | None = None,
    max_pca_targets: int = 40,
) -> Path:
    """Export an animated Blender-ready glTF 2.0 GLB from a GNMFitData.

    Modes:
      - `gnm_head_openxr`: Full 3D GNM v4 Head mesh + 4-bone skeleton (neck/head/eyes) +
        68 named OpenXR morph targets driven by animated blendshape weights.
      - `gnm_head_pca`: Full 3D GNM v4 Head mesh + 4-bone skeleton + clip-exact SVD/PCA
        morph targets capturing 99.9% of fitted GNM PCA expression deformation.
      - `gnm_landmarks_rig`: Animated 729-bone per-landmark skinned rig (`head` + `lm_000..728`)
        with `crt_registration` extras (parallel to CRT_FacePoseMPFaceMesh's GLB for A/B testing).
    """
    from scipy.spatial.transform import Rotation

    lm_data = fit.landmarks_data
    det_slots = [i for i in range(len(lm_data.frames_rgb)) if bool(fit.detected[i])]
    if not det_slots:
        raise RuntimeError("No detected frames available to export.")

    every = max(1, int(every_n_frames or 1))
    sampled = det_slots[::every]
    times = _compute_times(lm_data, sampled, fps_fallback)
    K_frames = len(sampled)

    gnm_shape = fit.gnm_shape
    if gnm_shape is None and bundle is not None:
        gnm_shape = bundle.ensure_shape()
    if gnm_shape is None:
        raise RuntimeError("GNM HEAD shape model is required for GLB export.")

    mode = (glb_mode or "gnm_head_openxr").strip().lower()

    # Common glTF binary builder helpers
    blob = bytearray()
    accessors: list[dict[str, Any]] = []
    buffer_views: list[dict[str, Any]] = []

    def add_accessor(arr: np.ndarray, component_type: int, acc_type: str, minmax: bool = False) -> int:
        while len(blob) % 4:
            blob.append(0)
        data = np.ascontiguousarray(arr).tobytes()
        offset = len(blob)
        blob.extend(data)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data)})
        acc: dict[str, Any] = {
            "bufferView": len(buffer_views) - 1,
            "componentType": component_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if minmax:
            acc["min"] = [float(v) for v in np.atleast_1d(np.min(arr, axis=0))]
            acc["max"] = [float(v) for v in np.atleast_1d(np.max(arr, axis=0))]
        accessors.append(acc)
        return len(accessors) - 1

    def ibm_accessor_from_matrices(mats: list[np.ndarray]) -> int:
        ibms = [
            np.linalg.inv(np.asarray(M, dtype=np.float64)).T.reshape(-1) for M in mats
        ]
        return add_accessor(np.array(ibms, dtype=np.float32), 5126, "MAT4")

    time_acc = add_accessor(times.astype(np.float32), 5126, "SCALAR", minmax=True)
    samplers: list[dict[str, Any]] = []
    channels: list[dict[str, Any]] = []

    def add_channel(node_index: int, path: str, arr: np.ndarray, acc_type: str) -> None:
        out_acc = add_accessor(arr.astype(np.float32), 5126, acc_type)
        samplers.append({"input": time_acc, "output": out_acc, "interpolation": "LINEAR"})
        channels.append(
            {"sampler": len(samplers) - 1, "target": {"node": node_index, "path": path}}
        )

    # ------------------------------------------------------------------
    # Mode 1: 729-point per-landmark rig (A/B parity with MP FaceMesh)
    # ------------------------------------------------------------------
    if mode == "gnm_landmarks_rig":
        lm_idx = np.asarray(lm_data.landmark_indices, dtype=np.int64)
        n_lm = len(lm_idx)

        # Evaluate 3D landmark positions in upright glTF space (C @ X_cam):
        # X_gl = diag(1, -1, -1) @ X_cam -> +X viewer right, +Y up, +Z toward viewer!
        mean_id = fit.identity[sampled].mean(axis=0)
        rest_verts = gnm_shape.vertex_positions_bind_pose(
            mean_id, np.zeros(gnm_shape.expression_dim, dtype=np.float32)
        )
        rest_lm = np.asarray(rest_verts[lm_idx], dtype=np.float64)
        rest_centroid = rest_lm.mean(axis=0)
        rest = rest_lm - rest_centroid

        # Compute animated world landmark positions in upright glTF space + head rigid transforms
        # In GNM space, neutral head is upright; camera space applies diag(1, -1, -1) to flip it.
        # Applying C = diag(1, -1, -1) on the left brings the posed camera-space head back upright!
        lm_frames = np.empty((K_frames, n_lm, 3), dtype=np.float64)
        head_R_seq = np.empty((K_frames, 3, 3), dtype=np.float64)
        head_t_seq = np.empty((K_frames, 3), dtype=np.float64)

        first_centroid_gl = None
        for k, s in enumerate(sampled):
            verts_k = gnm_shape(
                identity=fit.identity[s],
                expression=fit.expression[s],
                rotations=fit.rotations[s],
                translation=fit.translation[s],
            )
            pts_cam = np.asarray(verts_k[lm_idx], dtype=np.float64)
            if fit.camera_t is not None:
                pts_cam = pts_cam - fit.camera_t[s].astype(np.float64)
            if fit.camera_R is not None:
                pts_cam = pts_cam @ fit.camera_R[s].astype(np.float64).T
            pts_gl = pts_cam @ _GNM_TO_CV_DIAG.T  # upright glTF (+X right, +Y up, +Z viewer)
            if first_centroid_gl is None:
                first_centroid_gl = pts_gl.mean(axis=0)
            pts_gl = pts_gl - first_centroid_gl
            lm_frames[k] = pts_gl

            # Upright head rotation: C @ R_cam @ R_neck @ R_head
            R_neck = Rotation.from_rotvec(fit.rotations[s, 0].astype(np.float64)).as_matrix()
            R_head = Rotation.from_rotvec(fit.rotations[s, 1].astype(np.float64)).as_matrix()
            R_w = R_neck @ R_head
            if fit.camera_R is not None:
                R_w = fit.camera_R[s].astype(np.float64) @ R_w
            R_gl = _GNM_TO_CV_DIAG @ R_w
            head_R_seq[k] = R_gl
            # Solve best head translation matching rotated rest landmarks to pts_gl
            head_t_seq[k] = pts_gl.mean(axis=0) - (R_gl @ rest.mean(axis=0))

        # Forward bone basis (same as Face_Pose_MP_FaceMesh: bone Y = glTF +Z -> Blender -Y)
        Rf = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        pos_acc = add_accessor(rest.astype(np.float32), 5126, "VEC3", minmax=True)
        joints = np.zeros((n_lm, 4), dtype=np.uint16)
        joints[:, 0] = np.arange(1, n_lm + 1, dtype=np.uint16)
        weights = np.zeros((n_lm, 4), dtype=np.float32)
        weights[:, 0] = 1.0
        joint_acc = add_accessor(joints, 5123, "VEC4")
        weight_acc = add_accessor(weights, 5126, "VEC4")

        head_node = 1
        nodes: list[dict[str, Any]] = [
            {"name": "gnm_landmarks_mesh", "mesh": 0, "skin": 0},
            {
                "name": "head",
                "translation": [0.0, 0.0, 0.0],
                "rotation": [float(v) for v in Rotation.from_matrix(Rf).as_quat()],
                "children": [2 + i for i in range(n_lm)],
            },
        ]
        head_rest = np.eye(4)
        head_rest[:3, :3] = Rf
        ibm_mats = [head_rest]
        for i in range(n_lm):
            nodes.append(
                {
                    "name": f"lm_{i:03d}",
                    "translation": [float(v) for v in Rf.T @ rest[i]],
                }
            )
            M = np.eye(4)
            M[:3, :3] = Rf
            M[:3, 3] = rest[i]
            ibm_mats.append(M)
        ibm_acc = ibm_accessor_from_matrices(ibm_mats)

        head_quats = np.array(
            [Rotation.from_matrix(head_R_seq[k] @ Rf).as_quat() for k in range(K_frames)]
        )
        add_channel(head_node, "translation", head_t_seq, "VEC3")
        add_channel(head_node, "rotation", head_quats, "VEC4")

        local_trans = np.empty((K_frames, n_lm, 3), dtype=np.float64)
        for k in range(K_frames):
            local_trans[k] = (lm_frames[k] - head_t_seq[k]) @ head_R_seq[k] @ Rf
        for i in range(n_lm):
            add_channel(2 + i, "translation", local_trans[:, i, :], "VEC3")

        skin = {
            "name": "gnm_landmarks_skin",
            "joints": [head_node] + [2 + i for i in range(n_lm)],
            "inverseBindMatrices": ibm_acc,
            "skeleton": head_node,
        }
        meshes = [
            {
                "name": f"gnm_landmarks_{n_lm}",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": pos_acc,
                            "JOINTS_0": joint_acc,
                            "WEIGHTS_0": weight_acc,
                        },
                        "mode": 0,  # POINTS
                    }
                ],
            }
        ]
        gltf: dict[str, Any] = {
            "asset": {"version": "2.0", "generator": f"CRT-Nodes GNM ({fit.stage})"},
            "scene": 0,
            "scenes": [{"name": "Scene", "nodes": [0, 1]}],
            "nodes": nodes,
            "meshes": meshes,
            "skins": [skin],
            "accessors": accessors,
            "bufferViews": buffer_views,
            "buffers": [{"byteLength": len(blob)}],
            "animations": [{"name": "GNMFacePose", "samplers": samplers, "channels": channels}],
            "extras": {
                "crt_registration": {
                    "video_width": int(lm_data.image_size[0]),
                    "video_height": int(lm_data.image_size[1]),
                    "rest_landmarks_px": [
                        [round(float(x), 1), round(float(y), 1)]
                        for x, y in np.nanmean(lm_data.landmarks_2d[sampled], axis=0)
                    ],
                },
                "gnm_meta": {"stage": fit.stage, "landmark_count": n_lm},
            },
        }
        return _pack_glb(gltf, blob, save_path)

    # ------------------------------------------------------------------
    # Mode 2 & 3: Full 3D GNM Head Mesh + 4-Bone Skeleton + Morph Targets
    # ------------------------------------------------------------------
    mean_id = fit.identity[sampled].mean(axis=0).astype(np.float32)
    rest_verts = np.asarray(
        gnm_shape.vertex_positions_bind_pose(
            mean_id, np.zeros(gnm_shape.expression_dim, dtype=np.float32)
        ),
        dtype=np.float32,
    )
    rest_joints = np.asarray(
        gnm_shape.joint_positions_bind_pose(mean_id), dtype=np.float64
    )  # (4, 3): neck, head, left_eye, right_eye
    # Center mesh around head joint origin so Blender imports it cleanly at (0, 0, 0)
    origin_shift = rest_joints[0].copy()  # neck joint at origin
    rest_verts_centered = (rest_verts.astype(np.float64) - origin_shift).astype(np.float32)
    rest_joints_centered = rest_joints - origin_shift

    tris = np.asarray(gnm_shape.triangles, dtype=np.uint32)
    normals = _compute_vertex_normals_np(rest_verts_centered, tris)

    # Build morph targets: either 68 OpenXR shapes or compact SVD/PCA clip shapes
    target_names: list[str] = []
    target_deltas: list[np.ndarray] = []
    morph_weights: np.ndarray | None = None

    if mode == "gnm_head_openxr":
        oxr_vals = fit.openxr_blendshapes
        oxr_names = fit.openxr_names
        if oxr_vals is None and bundle is not None:
            mapper = bundle.ensure_openxr_mapper()
            oxr_vals = mapper.map_expression(
                fit.expression,
                left_eye_rotation=fit.rotations[:, 2, :],
                right_eye_rotation=fit.rotations[:, 3, :],
            )
            oxr_names = mapper.output_names
        if oxr_vals is not None and oxr_names is not None and bundle is not None:
            try:
                oxr_shape = bundle.ensure_openxr_shape()
                # oxr_shape.expression_basis has shape (E_oxr, V, 3)
                basis = np.asarray(oxr_shape.expression_basis, dtype=np.float32)
                basis_names = list(oxr_shape.expression_names)
                name_to_idx = {n: idx for idx, n in enumerate(oxr_names)}
                matched_cols = []
                for b_i, b_name in enumerate(basis_names):
                    if b_name in name_to_idx:
                        target_names.append(b_name)
                        target_deltas.append(basis[b_i])
                        matched_cols.append(name_to_idx[b_name])
                if matched_cols:
                    morph_weights = np.asarray(
                        oxr_vals[sampled][:, matched_cols], dtype=np.float32
                    )
            except Exception as exc:
                print(
                    f"[{TAG}] Could not load OPENXR_HEAD basis ({exc}); "
                    "falling back to clip PCA morph targets."
                )

    if morph_weights is None:
        # Clip-exact SVD of the expression coefficients mapped through expression_basis!
        ex_clip = np.asarray(fit.expression[sampled], dtype=np.float64)  # (K, 383)
        if np.any(np.abs(ex_clip) > 1e-6):
            U, S, Vt = np.linalg.svd(ex_clip, full_matrices=False)
            energy = np.cumsum(S * S) / max(1e-12, float(np.sum(S * S)))
            k_keep = int(np.searchsorted(energy, 0.999) + 1)
            k_keep = max(1, min(k_keep, int(max_pca_targets), len(S)))
            # Compute vertex delta for each SVD mode: delta_m = sum_e Vt[m, e] * expression_basis[e]
            basis_flat = np.asarray(gnm_shape.expression_basis, dtype=np.float32).reshape(
                gnm_shape.expression_dim, -1
            )
            deltas_flat = (Vt[:k_keep].astype(np.float32) @ basis_flat).reshape(
                k_keep, gnm_shape.num_vertices, 3
            )
            weights_mat = (U[:, :k_keep] * S[:k_keep]).astype(np.float32)
            for m in range(k_keep):
                target_names.append(f"gnm_expr_mode_{m:02d}")
                target_deltas.append(deltas_flat[m])
            morph_weights = weights_mat

    pos_acc = add_accessor(rest_verts_centered, 5126, "VEC3", minmax=True)
    norm_acc = add_accessor(normals, 5126, "VEC3")
    idx_acc = add_accessor(tris.reshape(-1), 5125, "SCALAR")

    # Skinning weights from GNM (4 joints: neck=0, head=1, left_eye=2, right_eye=3)
    sw = np.asarray(gnm_shape.skinning_weights, dtype=np.float32).T  # (V, 4)
    sw_sum = np.maximum(sw.sum(axis=-1, keepdims=True), 1e-6)
    sw = sw / sw_sum
    joints_attr = np.broadcast_to(
        np.array([[0, 1, 2, 3]], dtype=np.uint16), (gnm_shape.num_vertices, 4)
    ).copy()
    joint_acc = add_accessor(joints_attr, 5123, "VEC4")
    weight_acc = add_accessor(sw.astype(np.float32), 5126, "VEC4")

    primitive: dict[str, Any] = {
        "attributes": {
            "POSITION": pos_acc,
            "NORMAL": norm_acc,
            "JOINTS_0": joint_acc,
            "WEIGHTS_0": weight_acc,
        },
        "indices": idx_acc,
    }
    if target_deltas:
        primitive["targets"] = [
            {"POSITION": add_accessor(d.astype(np.float32), 5126, "VEC3", minmax=True)}
            for d in target_deltas
        ]

    # Skeleton nodes: 0 = mesh, 1 = neck (root), 2 = head, 3 = left_eye, 4 = right_eye
    parents = [int(p) for p in gnm_shape.joint_parent_indices]  # [-1, 0, 1, 1]
    joint_names = list(gnm_shape.joint_names)
    joint_nodes_start = 1
    nodes = [{"name": "gnm_head_mesh", "mesh": 0, "skin": 0}]
    for j in range(4):
        p = parents[j]
        rel_t = (
            rest_joints_centered[j]
            if p < 0
            else (rest_joints_centered[j] - rest_joints_centered[p])
        )
        node_dict: dict[str, Any] = {
            "name": joint_names[j],
            "translation": [float(v) for v in rel_t],
        }
        children = [joint_nodes_start + c for c, cp in enumerate(parents) if cp == j]
        if children:
            node_dict["children"] = children
        nodes.append(node_dict)

    ibm_mats = []
    for j in range(4):
        M = np.eye(4, dtype=np.float64)
        M[:3, 3] = rest_joints_centered[j]
        ibm_mats.append(M)
    ibm_acc = ibm_accessor_from_matrices(ibm_mats)

    # Per-keyframe joint animations (upright glTF space: C @ R_cam @ R_neck for root joint 0)
    # Apply zero-phase temporal smoothing so single-frame GMR predictions have ZERO jitter
    # while keeping blinks & speech crisp. Keep neck translation anchored at origin so the
    # head rotates cleanly in place without noisy monocular Z-depth jumping.
    def _zero_phase_quat_ema(quats_xyzw: np.ndarray, alpha: float) -> np.ndarray:
        if len(quats_xyzw) < 3 or alpha >= 0.999:
            return quats_xyzw

        def _pass(seq):
            out = np.empty_like(seq)
            prev = seq[0].copy()
            out[0] = prev
            for idx in range(1, len(seq)):
                q = seq[idx].copy()
                if float(np.dot(q, prev)) < 0.0:
                    q = -q
                mix = prev + alpha * (q - prev)
                nrm = float(np.linalg.norm(mix))
                prev = mix / max(nrm, 1e-12)
                out[idx] = prev
            return out

        fwd = _pass(quats_xyzw)
        return _pass(fwd[::-1])[::-1]

    def _savgol_7_1d(arr: np.ndarray) -> np.ndarray:
        if arr.shape[0] < 7:
            return arr.copy()
        ker = np.array([-2.0, 3.0, 6.0, 7.0, 6.0, 3.0, -2.0], dtype=np.float64) / 21.0
        pad = np.pad(arr, [(3, 3)] + [(0, 0)] * (arr.ndim - 1), mode="edge")
        return np.tensordot(
            ker,
            np.lib.stride_tricks.sliding_window_view(pad, 7, axis=0),
            axes=([0], [-1]),
        )

    def _gauss_1d(arr: np.ndarray, sigma: float) -> np.ndarray:
        if arr.shape[0] < 3 or sigma <= 1e-4:
            return arr.copy()
        r = max(1, int(math.ceil(3.0 * sigma)))
        x = np.arange(-r, r + 1, dtype=np.float64)
        ker = np.exp(-0.5 * (x / sigma) ** 2)
        ker /= ker.sum()
        pad = np.pad(arr, [(r, r)] + [(0, 0)] * (arr.ndim - 1), mode="edge")
        return np.tensordot(
            ker,
            np.lib.stride_tricks.sliding_window_view(pad, len(ker), axis=0),
            axes=([0], [-1]),
        )

    neck_trans = np.zeros((K_frames, 3), dtype=np.float64)
    joint_quats = [np.empty((K_frames, 4), dtype=np.float64) for _ in range(4)]
    for k, s in enumerate(sampled):
        R_neck = Rotation.from_rotvec(fit.rotations[s, 0].astype(np.float64)).as_matrix()
        cam_R_s = fit.camera_R[s].astype(np.float64) if fit.camera_R is not None else np.eye(3)
        R_neck_gl = _GNM_TO_CV_DIAG @ cam_R_s @ R_neck
        joint_quats[0][k] = Rotation.from_matrix(R_neck_gl).as_quat()
        for j in range(1, 4):
            joint_quats[j][k] = Rotation.from_rotvec(
                fit.rotations[s, j].astype(np.float64)
            ).as_quat()

    # Smooth head/neck strongly (zero-phase) and eyes lightly so saccades stay crisp
    if K_frames >= 3:
        joint_quats[0] = _zero_phase_quat_ema(joint_quats[0], alpha=0.45)
        joint_quats[1] = _zero_phase_quat_ema(joint_quats[1], alpha=0.50)
        joint_quats[2] = _zero_phase_quat_ema(joint_quats[2], alpha=0.72)
        joint_quats[3] = _zero_phase_quat_ema(joint_quats[3], alpha=0.72)

    if morph_weights is not None and len(target_names) > 0 and K_frames >= 3:
        mw = np.asarray(morph_weights, dtype=np.float64).copy()
        for col_i, tname in enumerate(target_names):
            tl = tname.lower()
            if "eyes_closed" in tl:
                mw[:, col_i] = _gauss_1d(mw[:, col_i], 0.25)
            elif "upper_lid" in tl or "lid_tightener" in tl:
                mw[:, col_i] = _gauss_1d(mw[:, col_i], 0.45)
            elif "eyes_look" in tl:
                mw[:, col_i] = _gauss_1d(mw[:, col_i], 0.75)
            elif any(tok in tl for tok in ("lip", "jaw", "mouth", "tongue", "chin")):
                mw[:, col_i] = _savgol_7_1d(mw[:, col_i])
            else:
                mw[:, col_i] = _gauss_1d(mw[:, col_i], 1.0)
        morph_weights = np.clip(mw, 0.0, 1.0).astype(np.float32) if mode == "gnm_head_openxr" else mw.astype(np.float32)

    add_channel(joint_nodes_start + 0, "translation", neck_trans, "VEC3")
    for j in range(4):
        add_channel(joint_nodes_start + j, "rotation", joint_quats[j], "VEC4")

    if morph_weights is not None and len(target_names) > 0:
        # glTF morph weights channel stores flat [K * num_targets] SCALARs
        add_channel(0, "weights", morph_weights.reshape(-1), "SCALAR")

    mesh_obj: dict[str, Any] = {
        "name": "gnm_v4_head",
        "primitives": [primitive],
    }
    if target_names:
        mesh_obj["weights"] = [0.0] * len(target_names)
        mesh_obj["extras"] = {"targetNames": target_names}

    skin = {
        "name": "gnm_head_skin",
        "joints": [joint_nodes_start + j for j in range(4)],
        "inverseBindMatrices": ibm_acc,
        "skeleton": joint_nodes_start,
    }

    # Compute exact GNM v4 surface partitions & rest anatomical anchors (in centered glTF space)
    # so downstream Blender surface transfer can map all 68 morph targets cleanly onto any rig!
    surface_meta: dict[str, Any] = {}
    try:
        vg_names = set(getattr(gnm_shape, "vertex_group_names", ()))
        vg_payload: dict[str, list[int]] = {}
        for g_key in ("skin_exterior", "upper_lip", "lower_lip", "upper_lip_region", "lower_lip_region", "ears", "left_eye", "right_eye"):
            if g_key in vg_names:
                vg_payload[g_key] = [int(x) for x in gnm_shape.vertex_group_indices(g_key).tolist()]
        rv = rest_verts_centered.astype(np.float64)
        anchors_gl: dict[str, list[float]] = {
            "eye_l_center": [round(float(v), 5) for v in rest_joints_centered[2]],
            "eye_r_center": [round(float(v), 5) for v in rest_joints_centered[3]],
            "head_joint": [round(float(v), 5) for v in rest_joints_centered[1]],
        }
        if "skin_exterior" in vg_payload:
            sk_pts = rv[vg_payload["skin_exterior"]]
            nose_p = sk_pts[int(np.argmax(sk_pts[:, 2]))]
            anchors_gl["nose_tip"] = [round(float(v), 5) for v in nose_p]
        if "upper_lip" in vg_payload and "lower_lip" in vg_payload:
            ul_pts = rv[vg_payload["upper_lip"]]
            ll_pts = rv[vg_payload["lower_lip"]]
            lip_all = np.concatenate([ul_pts, ll_pts], axis=0)
            anchors_gl["mouth_l"] = [round(float(v), 5) for v in lip_all[int(np.argmax(lip_all[:, 0]))]]
            anchors_gl["mouth_r"] = [round(float(v), 5) for v in lip_all[int(np.argmin(lip_all[:, 0]))]]
            ul_mid_mask = np.abs(ul_pts[:, 0]) < 0.004
            ll_mid_mask = np.abs(ll_pts[:, 0]) < 0.004
            ul_mid = ul_pts[ul_mid_mask] if np.any(ul_mid_mask) else ul_pts
            ll_mid = ll_pts[ll_mid_mask] if np.any(ll_mid_mask) else ll_pts
            anchors_gl["upper_lip_mid"] = [round(float(v), 5) for v in ul_mid[int(np.argmax(ul_mid[:, 2]))]]
            anchors_gl["lower_lip_mid"] = [round(float(v), 5) for v in ll_mid[int(np.argmax(ll_mid[:, 2]))]]
        if "chin_region" in vg_names:
            ch_pts = rv[gnm_shape.vertex_group_indices("chin_region")]
            ch_mid = ch_pts[np.abs(ch_pts[:, 0]) < 0.006]
            if len(ch_mid) == 0:
                ch_mid = ch_pts
            anchors_gl["chin"] = [round(float(v), 5) for v in ch_mid[int(np.argmin(ch_mid[:, 1]))]]
        if "forehead_region" in vg_names:
            fh_pts = rv[gnm_shape.vertex_group_indices("forehead_region")]
            fh_mid = fh_pts[np.abs(fh_pts[:, 0]) < 0.008]
            if len(fh_mid) == 0:
                fh_mid = fh_pts
            anchors_gl["forehead"] = [round(float(v), 5) for v in fh_mid.mean(axis=0)]
        surface_meta = {
            "vertex_groups": vg_payload,
            "anchors_gl": anchors_gl,
        }
    except Exception as exc:
        print(f"[{TAG}] Could not compute gnm_surface_meta: {exc}")

    extras: dict[str, Any] = {
        "gnm_meta": {
            "stage": fit.stage,
            "glb_mode": mode,
            "fps": float(lm_data.fps or fps_fallback or 24.0),
            "morph_target_count": len(target_names),
        }
    }
    if surface_meta:
        extras["gnm_surface_meta"] = surface_meta
    if fit.openxr_blendshapes is not None and fit.openxr_names is not None:
        extras["gnm_openxr"] = {
            "blendshape_names": list(fit.openxr_names),
            "postprocessed": bool(fit.openxr_postprocessed),
            "glr_blink_calibrated": bool((fit.extra_meta or {}).get("glr_blink_calibrated", False)),
        }

    gltf = {
        "asset": {"version": "2.0", "generator": f"CRT-Nodes GNM ({fit.stage})"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": [0, joint_nodes_start]}],
        "nodes": nodes,
        "meshes": [mesh_obj],
        "skins": [skin],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(blob)}],
        "animations": [{"name": "GNMHeadMocap", "samplers": samplers, "channels": channels}],
        "extras": extras,
    }
    return _pack_glb(gltf, blob, save_path)
