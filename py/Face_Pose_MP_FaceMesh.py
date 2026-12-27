# Face Pose (MP FaceMesh) (CRT)
# Head pose (yaw / pitch / roll) per video frame or image batch, using the
# py-feat/mp_facemesh_v2 MediaPipe FaceMesh v2 landmark model
# (https://huggingface.co/py-feat/mp_facemesh_v2, Apache-2.0).
# The model file is downloaded automatically on first use into
# models/detection/mp_facemesh_v2/ (same folder family as the native
# ComfyUI MediaPipe face model).
#
# Pipeline mirrors py-feat's MPDetector: detect face -> expand bbox x1.25
# (crop_expand) -> anisotropic grid_sample warp to 256x256 float [0, 1] ->
# TorchScript mesh model -> 478 3D landmarks -> solvePnP head pose from
# six canonical anchors.
# Optional GLB export (glb_save_path): animated skinned mesh with
# head/nose/jaw/eye bones for Blender/Unreal — see _export_glb below.
#
# Angle conventions (viewer terms):
#   yaw_deg   > 0 : face turned toward the image right (subject's left)
#   pitch_deg > 0 : face looking down
#   roll_deg  > 0 : top of head tilted toward image right (clockwise to viewer)
# Pose is a 6-point PnP estimate: good sign/trend accuracy, a few degrees of
# absolute error depending on the subject's face proportions.
#
# Note: ComfyUI core already ships native MediaPipe Face Detection nodes
# (Load/Detect/Visualize/Mask) that output landmarks + a 4x4 transformation
# matrix, but no node converts that to yaw/pitch/roll data. This node is the
# standalone py-feat-model equivalent with pose-data outputs.

from __future__ import annotations

import gc
import json
import math
import struct
import threading
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .download_progress import download_url_with_progress

TAG = "CRT Face Pose"
HF_REPO = "py-feat/mp_facemesh_v2"
MODEL_FILENAME = "face_landmarks_detector.pt"  # TorchScript (torch.jit.load, no onnx2torch needed)
LEGACY_MODEL_FILENAME = "face_landmarks_detector_Nx3x256x256_onnx.pth"  # pickle fallback, needs onnx2torch
YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
FACE_SIZE = 256
N_LANDMARKS = 478
CHUNK_SIZE = 16
VERTICAL_FOV_DEG = 63.0  # MediaPipe face_geometry default

# Canonical 3D anchor points (mm-ish, classic MediaPipe PnP set), converted
# from (x right, y up, z toward viewer) to OpenCV camera coordinates
# (x right, y down, z away from viewer into the scene).
ANCHOR_INDICES = (1, 152, 33, 263, 61, 291)  # nose tip, chin, eye corners, mouth corners
_ANCHORS_CLASSIC = (
    (0.0, 0.0, 0.0),        # 1   nose tip
    (0.0, -63.6, -12.5),    # 152 chin
    (-43.3, 32.7, -26.0),   # 33  left eye, outer (image-left) corner
    (46.6, 32.7, -27.0),    # 263 right eye, outer (image-right) corner
    (-30.4, -27.5, -24.0),  # 61  mouth left (image-left) corner
    (28.6, -27.5, -25.8),   # 291 mouth right (image-right) corner
)
MODEL_POINTS = np.array(
    [(x, -y, -z) for x, y, z in _ANCHORS_CLASSIC], dtype=np.float64
)

_MODEL: Any = None
_MODEL_DEVICE: str | None = None
_MODEL_LOCK = threading.RLock()
_CASCADE: Any = None


def _model_dir() -> Path:
    import folder_paths

    directory = Path(folder_paths.models_dir) / "detection" / "mp_facemesh_v2"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _ensure_mesh_model_file() -> Path:
    """Download the TorchScript mesh model on first use; return its path."""
    target = _model_dir() / MODEL_FILENAME
    if target.is_file() and target.stat().st_size > 0:
        return target
    url = f"https://huggingface.co/{HF_REPO}/resolve/main/{MODEL_FILENAME}"
    download_url_with_progress(
        url,
        target,
        label=MODEL_FILENAME,
        user_agent="CRT-FacePose/1.0",
        console_prefix=TAG,
    )
    return target


def _ensure_yunet_file() -> Path:
    target = _model_dir() / YUNET_FILENAME
    if target.is_file() and target.stat().st_size > 0:
        return target
    download_url_with_progress(
        YUNET_URL,
        target,
        label=YUNET_FILENAME,
        user_agent="CRT-FacePose/1.0",
        console_prefix=TAG,
    )
    return target


def _resolve_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    try:
        import comfy.model_management as mm

        device = mm.get_torch_device()
        if requested == "cuda" and device.type != "cuda":
            raise RuntimeError("CUDA was requested but is not available in ComfyUI.")
        return device
    except Exception:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model(device: torch.device):
    global _MODEL, _MODEL_DEVICE
    device_name = str(device)
    with _MODEL_LOCK:
        if _MODEL is not None and _MODEL_DEVICE == device_name:
            return _MODEL
        _MODEL = None
        model_path = _ensure_mesh_model_file()
        print(f"[{TAG}] Loading {MODEL_FILENAME} on {device} (TorchScript)")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                model = torch.jit.load(str(model_path), map_location=device)
        except Exception as jit_error:
            # Fallback: legacy pickled onnx2torch FX GraphModule. Only works
            # when onnx2torch is installed; TorchScript above is the norm.
            try:
                import onnx2torch  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    f"[{TAG}] Failed to load the TorchScript mesh model ({model_path}): {jit_error}. "
                    "The legacy pickle fallback also needs the onnx2torch package "
                    "(pip install onnx2torch), which is not installed."
                ) from exc
            legacy = _model_dir() / LEGACY_MODEL_FILENAME
            if not legacy.is_file():
                download_url_with_progress(
                    f"https://huggingface.co/{HF_REPO}/resolve/main/{LEGACY_MODEL_FILENAME}",
                    legacy,
                    label=LEGACY_MODEL_FILENAME,
                    user_agent="CRT-FacePose/1.0",
                    console_prefix=TAG,
                )
            print(f"[{TAG}] Loading legacy pickled model {LEGACY_MODEL_FILENAME} (requires onnx2torch)")
            model = torch.load(str(legacy), map_location=device, weights_only=False)
        model.eval()
        _MODEL = model
        _MODEL_DEVICE = device_name
        return model


def _release_model() -> None:
    global _MODEL, _MODEL_DEVICE
    with _MODEL_LOCK:
        _MODEL = None
        _MODEL_DEVICE = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _make_detector(kind: str, confidence: float):
    """Return (kind, detector_obj). YuNet falls back to Haar with a warning."""
    if kind == "yunet":
        if hasattr(cv2, "FaceDetectorYN_create"):
            try:
                path = _ensure_yunet_file()
                detector = cv2.FaceDetectorYN_create(
                    str(path), "", (320, 320), float(confidence), 0.3, 5000
                )
                print(f"[{TAG}] Face detector: YuNet ({YUNET_FILENAME})")
                return "yunet", detector
            except Exception as exc:
                print(f"[{TAG}] YuNet unavailable ({exc}); falling back to Haar cascade")
        else:
            print(f"[{TAG}] This OpenCV build has no FaceDetectorYN; using Haar cascade")
    global _CASCADE
    if _CASCADE is None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        _CASCADE = cv2.CascadeClassifier(str(cascade_path))
    print(f"[{TAG}] Face detector: Haar cascade (bundled with OpenCV)")
    return "haar", _CASCADE


def _detect_faces(kind: str, detector, rgb_np: np.ndarray, confidence: float):
    """Return list of (bbox_xyxy, score_or_None) for one RGB uint8 frame."""
    if kind == "yunet":
        bgr = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        detector.setInputSize((w, h))
        result = detector.detect(bgr)
        if result is None:
            return []
        faces = result[1] if isinstance(result, tuple) else result
        if faces is None or len(faces) == 0:
            return []
        out = []
        for f in np.asarray(faces):
            x, y, bw, bh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
            score = float(f[14]) if len(f) > 14 else None
            out.append(((x, y, x + bw, y + bh), score))
        return out
    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)
    min_neighbors = max(1, int(round((1.0 - float(confidence)) * 20)))
    boxes = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=min_neighbors, minSize=(32, 32)
    )
    return [((float(x), float(y), float(x + w), float(y + h)), None) for x, y, w, h in boxes]


def _select_face(faces, mode: str):
    if not faces:
        return None
    if mode == "first":
        return faces[0]
    if mode == "highest_score":
        scored = [(s if s is not None else -1.0, i) for i, (_, s) in enumerate(faces)]
        return faces[max(scored)[1]]
    # largest
    return max(faces, key=lambda item: max(0.0, item[0][2] - item[0][0]) * max(0.0, item[0][3] - item[0][1]))


def _crop_faces(frames_chw: torch.Tensor, bboxes_xyxy, expand: float) -> tuple[torch.Tensor, np.ndarray]:
    """Video frames -> 256x256 face chips, mirroring py-feat's
    extract_face_from_bbox_torch (unclamped expanded box, zeros padding,
    rounded box). Returns (crops [N,3,256,256], expanded_bboxes [N,4])."""
    _, _, height, width = frames_chw.shape
    boxes = torch.tensor(bboxes_xyxy, dtype=torch.float32)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    ew, eh = (x2 - x1) * float(expand), (y2 - y1) * float(expand)
    new_x1 = (cx - ew / 2).round()
    new_y1 = (cy - eh / 2).round()
    new_x2 = (cx + ew / 2).round()
    new_y2 = (cy + eh / 2).round()
    yy, xx = torch.meshgrid(
        torch.arange(FACE_SIZE), torch.arange(FACE_SIZE), indexing="ij"
    )
    grid_x = (xx.float() + 0.5) / FACE_SIZE * (new_x2 - new_x1).view(-1, 1, 1) + new_x1.view(-1, 1, 1)
    grid_y = (yy.float() + 0.5) / FACE_SIZE * (new_y2 - new_y1).view(-1, 1, 1) + new_y1.view(-1, 1, 1)
    grid_x = 2 * grid_x / max(1, width - 1) - 1
    grid_y = 2 * grid_y / max(1, height - 1) - 1
    grid = torch.stack((grid_x, grid_y), dim=-1)
    crops = F.grid_sample(
        frames_chw.float(), grid, align_corners=False, padding_mode="zeros"
    )
    expanded = torch.stack([new_x1, new_y1, new_x2, new_y2], dim=-1).numpy()
    return crops, expanded


def _euler_from_rotation(R: np.ndarray) -> tuple[float, float, float]:
    """R = Rz(roll) @ Ry(yawY) @ Rx(pitch). Reported yaw flips yawY so that
    yaw > 0 means the face turned toward the image right."""
    yaw_y = math.atan2(R[0, 2], R[2, 2])
    pitch_x = math.atan2(-R[1, 2], math.hypot(R[0, 2], R[2, 2]))
    roll_z = math.atan2(R[1, 0], R[0, 0])
    return -math.degrees(yaw_y), math.degrees(pitch_x), math.degrees(roll_z)


def _project_rms(pts_px, rvec, tvec, K) -> float:
    proj, _ = cv2.projectPoints(MODEL_POINTS, rvec, tvec, K, None)
    diff = proj.reshape(-1, 2) - pts_px
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _solve_pose(pts_px: np.ndarray, width: int, height: int, bbox, prev):
    """SolvePnP head pose. Returns dict or None."""
    fy = height / (2 * math.tan(math.radians(VERTICAL_FOV_DEG / 2)))
    K = np.array([[fy, 0, width / 2], [0, fy, height / 2], [0, 0, 1]], dtype=np.float64)
    pts = np.asarray(pts_px, dtype=np.float64)
    if not np.all(np.isfinite(pts)):
        return None
    if prev is not None:
        rvec0, tvec0 = prev
    else:
        bx = (bbox[0] + bbox[2]) / 2
        by = (bbox[1] + bbox[3]) / 2
        dist = fy * 100.0 / max(20.0, bbox[2] - bbox[0])
        rvec0 = np.zeros((3, 1))
        tvec0 = np.array([[(bx - width / 2) / fy * dist], [(by - height / 2) / fy * dist], [dist]])
    candidates = []
    try:
        ok, rvec, tvec = cv2.solvePnP(
            MODEL_POINTS, pts, K, None,
            rvec0.copy(), tvec0.copy(),
            useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok:
            candidates.append((rvec, tvec))
    except cv2.error:
        pass
    try:
        ok, rvec, tvec = cv2.solvePnP(MODEL_POINTS, pts, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            candidates.append((rvec, tvec))
    except cv2.error:
        pass
    if not candidates:
        return None
    best = min(candidates, key=lambda rt: _project_rms(pts, rt[0], rt[1], K))
    rvec, tvec = best
    R, _ = cv2.Rodrigues(rvec)
    yaw, pitch, roll = _euler_from_rotation(R)
    return {
        "yaw_deg": float(yaw),
        "pitch_deg": float(pitch),
        "roll_deg": float(roll),
        "rotation_matrix": [[float(v) for v in row] for row in R],
        "rvec": rvec,
        "tvec": tvec,
        "rms_px": _project_rms(pts, rvec, tvec, K),
        "R": R,
    }


def _wrap_degrees(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def _round(value, digits=4):
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return round(float(value), digits)


class CRT_FacePoseMPFaceMesh:
    """Per-frame face pose (yaw/pitch/roll) from py-feat's MP FaceMesh v2 model.

    Accepts an IMAGE batch (e.g. frames from Video Loader Crawl) or a video
    file path (streamed with OpenCV). The mesh model
    (face_landmarks_detector.pt, TorchScript) and the YuNet detector are
    downloaded automatically on first use into models/detection/mp_facemesh_v2/.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "device": (
                    ["auto", "cuda", "cpu"],
                    {"default": "auto", "tooltip": "Where to run the FaceMesh model. auto uses the ComfyUI compute device."},
                ),
                "detector": (
                    ["yunet", "haar"],
                    {"default": "yunet", "tooltip": "Face detector used to crop faces for the mesh model. yunet (downloaded on first use, handles turned faces) or haar (OpenCV built-in frontal cascade, offline fallback)."},
                ),
                "detector_confidence": (
                    "FLOAT",
                    {"default": 0.6, "min": 0.05, "max": 0.99, "step": 0.05,
                     "tooltip": "YuNet score threshold. For haar it maps to minNeighbors (higher = stricter)."},
                ),
                "face_selection": (
                    ["largest", "highest_score", "first"],
                    {"default": "largest", "tooltip": "Which detected face to track when several are visible. Only one face per frame is posed."},
                ),
                "crop_expand": (
                    "FLOAT",
                    {"default": 1.25, "min": 1.0, "max": 2.0, "step": 0.05,
                     "tooltip": "Bbox expansion factor before cropping to 256x256. 1.25 is py-feat MPDetector's default (~12.5% margin per side; the model card describes ~25% total margin)."},
                ),
                "frame_stride": (
                    "INT",
                    {"default": 1, "min": 1, "max": 1000,
                     "tooltip": "Process every Nth frame (1 = all). Frame indices in the output always refer to the original sequence."},
                ),
                "max_frames": (
                    "INT",
                    {"default": 0, "min": 0, "max": 1000000,
                     "tooltip": "Maximum number of processed frames after stride. 0 = all."},
                ),
                "smoothing_alpha": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.05, "max": 1.0, "step": 0.05,
                     "tooltip": "Exponential moving-average factor for yaw/pitch/roll across processed frames. 1.0 = no smoothing; lower values smooth video jitter."},
                ),
                "fill_missing": (
                    "BOOLEAN",
                    {"default": True,
                     "tooltip": "For frames without a detected face (after the first detection), hold the last pose. Such frames are marked interpolated=true and detected=false."},
                ),
                "draw_overlay": (
                    "BOOLEAN",
                    {"default": True,
                     "tooltip": "Draw bbox, landmarks, pose axes and yaw/pitch/roll text on the output images. Off returns the processed frames untouched."},
                ),
                "include_landmarks": (
                    "BOOLEAN",
                    {"default": False,
                     "tooltip": "Include all 478 landmarks per detected frame in pose_json (x/y normalized to the frame, z in crop scale). Makes the JSON much larger."},
                ),
                "timestamp_fps": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 1000.0, "step": 0.01,
                     "tooltip": "Frames-per-second used for timestamp_sec in image-batch mode (frame / fps). 0 = unknown (null). Video-file mode uses the container fps."},
                ),
                "keep_model_loaded": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Keep the 5 MB mesh model cached between queue runs."},
                ),
            },
            "optional": {
                "images": (
                    "IMAGE",
                    {"tooltip": "Video frames / image batch to pose. Ignored when video_path is set."},
                ),
                "video_path": (
                    "STRING",
                    {"default": "", "tooltip": "Path to a video file (mp4/webm/mkv/avi/mov), streamed frame by frame. Takes precedence over images. Relative paths are resolved against the ComfyUI input folder."},
                ),
                "glb_save_path": (
                    "STRING",
                    {"default": "", "tooltip": "Optional: also save an animated skinned GLB (478-vertex mesh, head/nose/jaw/eye bones) for Blender/Unreal/etc. Empty = off. Relative paths go to the ComfyUI output folder. Mesh topology is a Delaunay approximation, bone motion is per-region rigid (no morph targets)."},
                ),
                "glb_fps": (
                    "FLOAT",
                    {"default": 24.0, "min": 1.0, "max": 240.0, "step": 1.0,
                     "tooltip": "Animation frame rate for the GLB when the source has no timestamps (image batch without timestamp_fps). Video files use the container fps."},
                ),
                "glb_every_n_frames": (
                    "INT",
                    {"default": 1, "min": 1, "max": 1000,
                     "tooltip": "GLB keyframe stride over detected frames. Higher = smaller file, coarser motion."},
                ),
                "glb_bones": (
                    ["per_point", "regions"],
                    {"default": "per_point", "tooltip": "GLB skeleton: per_point = one bone per landmark (478 bones, short bones chained along the face surface, each bone drives its vertex exactly). regions = 5 coarse bones (head/nose/jaw/eyes)."},
                ),
                "glb_mesh": (
                    ["points", "surface"],
                    {"default": "points", "tooltip": "GLB mesh: points = bare 478-vertex point cloud skinned to the bones, no faces. surface = triangulated face mesh."},
                ),
                "glb_smooth_sigma": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.25,
                     "tooltip": "Temporal zero-phase smoothing in frames applied to GLB trajectories (z/depth 2x stronger). Eyes get 0.3x Gaussian; lips use peak-preserving cubic Savitzky-Golay (less noise without reducing range). 0 = raw landmarks."},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "FLOAT", "INT")
    RETURN_NAMES = ("pose_overlay", "pose_json", "pose_csv", "detection_ratio", "frames_processed")
    FUNCTION = "detect_face_pose"
    OUTPUT_NODE = True
    CATEGORY = "CRT/3D/Face"

    # -- source iteration -------------------------------------------------
    def _iter_source(self, images, video_path: str):
        """Yield (frame_index, timestamp_sec_or_None, rgb_uint8_np, source_label)."""
        video_path = (video_path or "").strip().strip('"')
        if video_path:
            path = Path(video_path).expanduser()
            if not path.is_file() and not path.is_absolute():
                import folder_paths

                candidate = Path(folder_paths.get_input_directory()) / path
                if candidate.is_file():
                    path = candidate
            if not path.is_file():
                raise FileNotFoundError(f"[{TAG}] Video file not found: {path}")
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise RuntimeError(f"[{TAG}] Could not open video: {path}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            index = 0
            try:
                while True:
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    ts = (index / fps) if fps and fps > 0 else None
                    yield index, ts, rgb, str(path)
                    index += 1
            finally:
                cap.release()
            return
        if images is None:
            raise ValueError(f"[{TAG}] Connect an IMAGE input or set video_path.")
        batch = images.detach().cpu()
        for i in range(batch.shape[0]):
            frame = batch[i, ..., :3].clamp(0.0, 1.0)
            rgb = (frame * 255.0 + 0.5).to(torch.uint8).numpy()
            yield i, None, rgb, "image_batch"

    # -- overlay ----------------------------------------------------------
    @staticmethod
    def _draw_overlay(rgb_np, bbox, landmarks_px, pose, text_lines):
        canvas = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
        h, w = canvas.shape[:2]
        if bbox is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if landmarks_px is not None:
            radius = max(1, min(2, min(w, h) // 360))
            for x, y in landmarks_px.astype(int):
                cv2.circle(canvas, (int(x), int(y)), radius, (0, 255, 0), -1)
            for idx in ANCHOR_INDICES:
                x, y = landmarks_px[idx].astype(int)
                cv2.circle(canvas, (int(x), int(y)), radius + 2, (0, 0, 255), -1)
            if pose is not None:
                origin = landmarks_px[1].astype(int)
                R = pose["R"]
                axis_len = max(20.0, 0.35 * (bbox[2] - bbox[0]) if bbox else 40.0)
                colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # BGR: X red, Y green, Z blue
                for col in range(3):
                    vec = R[:, col] * axis_len
                    end = (int(origin[0] + vec[0]), int(origin[1] + vec[1]))
                    cv2.line(canvas, tuple(origin), end, colors[col], 2)
        scale = min(1.1, max(0.4, min(w, h) / 480.0))
        thickness = max(1, int(round(2 * scale)))
        y = int(24 * scale) + 4
        for line in text_lines:
            cv2.putText(canvas, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
            cv2.putText(canvas, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)
            y += int(26 * scale) + 4
        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    # -- main -------------------------------------------------------------
    def detect_face_pose(
        self,
        device="auto",
        detector="yunet",
        detector_confidence=0.6,
        face_selection="largest",
        crop_expand=1.25,
        frame_stride=1,
        max_frames=0,
        smoothing_alpha=1.0,
        fill_missing=True,
        draw_overlay=True,
        include_landmarks=False,
        timestamp_fps=0.0,
        keep_model_loaded=True,
        images=None,
        video_path="",
        glb_save_path="",
        glb_fps=24.0,
        glb_every_n_frames=1,
        glb_bones="per_point",
        glb_mesh="points",
        glb_smooth_sigma=1.0,
    ):
        torch_device = _resolve_device(device)
        det_kind, det_obj = _make_detector(detector, detector_confidence)
        model = _load_model(torch_device)

        try:
            import comfy.utils as comfy_utils

            def make_pbar(total=None):
                return comfy_utils.ProgressBar(total if total is not None else 0)
        except Exception:
            comfy_utils = None

            def make_pbar(total=None):
                class _Noop:
                    def update_absolute(self, *_a):
                        pass

                return _Noop()

        results = []          # per-processed-frame dicts (output-ready)
        glb_frames = []       # (timestamp_or_None, landmarks_px_xyz) per detected frame
        output_frames = []    # uint8 RGB arrays (overlay or original)
        prev_solve = None     # (rvec, tvec) temporal PnP guess
        ema = None            # [yaw, pitch, roll] smoothed state
        last_pose = None      # last detected pose dict (for fill_missing)
        chunk = []            # (frame_index, timestamp, rgb)
        source_label = None
        image_size = None
        processed = 0
        detected_count = 0
        pbar = make_pbar()

        def flush_chunk(chunk_items):
            nonlocal prev_solve, ema, last_pose, detected_count
            if not chunk_items:
                return
            height, width = chunk_items[0][2].shape[:2]
            chosen = []
            for _, _, rgb in chunk_items:
                found = _detect_faces(det_kind, det_obj, rgb, detector_confidence)
                chosen.append(_select_face(found, face_selection))
            detected_slots = [i for i, c in enumerate(chosen) if c is not None]
            landmarks_by_slot = {}
            if detected_slots:
                frames_chw = torch.stack([
                    torch.from_numpy(chunk_items[i][2]).permute(2, 0, 1)
                    for i in detected_slots
                ]).float() / 255.0
                crops, expanded = _crop_faces(
                    frames_chw, [chosen[i][0] for i in detected_slots], crop_expand
                )
                with torch.no_grad():
                    preds = []
                    for start in range(0, crops.shape[0], CHUNK_SIZE):
                        part = crops[start:start + CHUNK_SIZE].to(torch_device)
                        out = model(part)
                        lm = out[0] if isinstance(out, (list, tuple)) else out
                        preds.append(lm.reshape(-1, N_LANDMARKS, 3).float().cpu())
                    landmarks_crop = torch.cat(preds, dim=0).numpy()
                for slot_pos, slot in enumerate(detected_slots):
                    lm = landmarks_crop[slot_pos]
                    nx1, ny1, nx2, ny2 = expanded[slot_pos]
                    px = np.stack([
                        nx1 + lm[:, 0] / FACE_SIZE * (nx2 - nx1),
                        ny1 + lm[:, 1] / FACE_SIZE * (ny2 - ny1),
                    ], axis=1)
                    landmarks_by_slot[slot] = (lm, px, expanded[slot_pos])
            for slot, (frame_index, ts, rgb) in enumerate(chunk_items):
                entry = {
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
                }
                if include_landmarks:
                    entry["landmarks_norm"] = None
                face = chosen[slot]
                pose = None
                landmarks_px = None
                lm_crop = None
                if face is not None and slot in landmarks_by_slot:
                    lm_crop, landmarks_px, _expanded = landmarks_by_slot[slot]
                    entry["detected"] = True
                    detected_count += 1
                    entry["score"] = _round(face[1], 4)
                    entry["bbox_xyxy"] = [_round(v, 2) for v in face[0]]
                    _lm3d_px = np.empty((N_LANDMARKS, 3), dtype=np.float64)
                    _lm3d_px[:, 0] = landmarks_px[:, 0]
                    _lm3d_px[:, 1] = landmarks_px[:, 1]
                    _lm3d_px[:, 2] = lm_crop[:, 2] * ((_expanded[2] - _expanded[0]) / FACE_SIZE)
                    glb_frames.append((ts, _lm3d_px.astype(np.float32), (int(width), int(height))))
                    pose = _solve_pose(
                        landmarks_px[list(ANCHOR_INDICES)], width, height, face[0], prev_solve
                    )
                    if pose is not None:
                        prev_solve = (pose["rvec"], pose["tvec"])
                        last_pose = pose
                    if include_landmarks:
                        norm = np.empty_like(lm_crop, dtype=np.float64)
                        norm[:, 0] = landmarks_px[:, 0] / max(1, width)
                        norm[:, 1] = landmarks_px[:, 1] / max(1, height)
                        norm[:, 2] = lm_crop[:, 2] / FACE_SIZE
                        entry["landmarks_norm"] = [
                            [_round(v, 5) for v in row] for row in norm
                        ]
                # smoothing + fill
                reported = None
                if pose is not None:
                    angles = [pose["yaw_deg"], pose["pitch_deg"], pose["roll_deg"]]
                    if ema is None or smoothing_alpha >= 1.0:
                        ema = list(angles)
                    else:
                        ema = [
                            prev + smoothing_alpha * _wrap_degrees(cur - prev)
                            for prev, cur in zip(ema, angles)
                        ]
                        ema = [_wrap_degrees(a) for a in ema]
                    reported = (pose, ema)
                elif entry["detected"]:
                    reported = (None, ema)  # landmarks ok but PnP failed
                elif fill_missing and last_pose is not None and ema is not None:
                    entry["interpolated"] = True
                    reported = (last_pose, ema)
                if reported is not None and reported[0] is not None:
                    pose_obj, angles = reported
                    entry["yaw_deg"] = _round(angles[0])
                    entry["pitch_deg"] = _round(angles[1])
                    entry["roll_deg"] = _round(angles[2])
                    entry["rotation_matrix"] = [
                        [_round(v, 6) for v in row] for row in pose_obj["rotation_matrix"]
                    ]
                    if entry["detected"]:
                        entry["reprojection_rms_px"] = _round(pose_obj["rms_px"], 3)
                # overlay
                if draw_overlay:
                    if entry["detected"]:
                        lines = [
                            f"yaw {entry['yaw_deg'] if entry['yaw_deg'] is not None else float('nan'):+.1f}  pitch {entry['pitch_deg'] if entry['pitch_deg'] is not None else float('nan'):+.1f}  roll {entry['roll_deg'] if entry['roll_deg'] is not None else float('nan'):+.1f}"
                        ]
                    elif entry["interpolated"]:
                        lines = [
                            "NO FACE (held pose)",
                            f"yaw {entry['yaw_deg']:+.1f}  pitch {entry['pitch_deg']:+.1f}  roll {entry['roll_deg']:+.1f}",
                        ]
                    else:
                        lines = ["NO FACE"]
                    drawn_pose = pose if entry["detected"] else None
                    output_frames.append(
                        self._draw_overlay(rgb, face[0] if face else None, landmarks_px, drawn_pose, lines)
                    )
                else:
                    output_frames.append(rgb)
                results.append(entry)
                pbar.update_absolute(len(results))

        try:
            for frame_index, ts, rgb, label in self._iter_source(images, video_path):
                source_label = label
                if image_size is None:
                    image_size = [int(rgb.shape[1]), int(rgb.shape[0])]
                if frame_index % max(1, int(frame_stride)) != 0:
                    continue
                if ts is None and timestamp_fps and float(timestamp_fps) > 0:
                    ts = frame_index / float(timestamp_fps)
                chunk.append((frame_index, ts, rgb))
                processed += 1
                if len(chunk) >= CHUNK_SIZE:
                    flush_chunk(chunk)
                    chunk = []
                if max_frames and processed >= int(max_frames):
                    break
            flush_chunk(chunk)
        finally:
            if not keep_model_loaded:
                _release_model()

        if (glb_save_path or "").strip():
            try:
                written = _export_glb(glb_save_path, glb_frames, glb_fps, glb_every_n_frames, bone_mode=glb_bones, mesh_mode=glb_mesh, smooth_sigma=glb_smooth_sigma)
                print(f"[{TAG}] GLB saved to {written} ({written.stat().st_size / 1024:.1f} KiB, {len(glb_frames)} detected frame(s))")
            except Exception as exc:
                print(f"[{TAG}] GLB export failed (pose outputs unaffected): {exc}")

        total_processed = len(results)
        ratio = (detected_count / total_processed) if total_processed else 0.0

        def angle_stats(key):
            vals = [r[key] for r in results if r["detected"] and r[key] is not None]
            if not vals:
                return {"mean": None, "min": None, "max": None}
            return {
                "mean": _round(sum(vals) / len(vals), 3),
                "min": _round(min(vals), 3),
                "max": _round(max(vals), 3),
            }

        payload = {
            "model": HF_REPO,
            "source": "video_file" if (video_path or "").strip() else "image_batch",
            "source_path": source_label,
            "image_size": image_size,
            "landmark_count": N_LANDMARKS,
            "angle_convention": "yaw>0 toward image right; pitch>0 looking down; roll>0 top of head toward image right",
            "settings": {
                "detector": det_kind,
                "detector_confidence": float(detector_confidence),
                "crop_expand": float(crop_expand),
                "frame_stride": int(frame_stride),
                "smoothing_alpha": float(smoothing_alpha),
                "fill_missing": bool(fill_missing),
                "glb_smooth_sigma": float(glb_smooth_sigma),
                "device": str(torch_device),
            },
            "summary": {
                "frames_processed": total_processed,
                "frames_detected": detected_count,
                "detection_ratio": _round(ratio, 4),
                "yaw_deg": angle_stats("yaw_deg"),
                "pitch_deg": angle_stats("pitch_deg"),
                "roll_deg": angle_stats("roll_deg"),
            },
            "frames": results,
        }
        pose_json = json.dumps(payload, indent=2)

        csv_lines = [
            "frame,timestamp_sec,detected,interpolated,yaw_deg,pitch_deg,roll_deg,score,bbox_x1,bbox_y1,bbox_x2,bbox_y2,reprojection_rms_px"
        ]
        for r in results:
            bbox = r["bbox_xyxy"] or [None] * 4
            def cell(v):
                return "" if v is None else str(v)
            csv_lines.append(",".join(cell(v) for v in [
                r["frame"], r["timestamp_sec"], int(r["detected"]), int(r["interpolated"]),
                r["yaw_deg"], r["pitch_deg"], r["roll_deg"], r["score"],
                bbox[0], bbox[1], bbox[2], bbox[3], r["reprojection_rms_px"],
            ]))
        pose_csv = chr(10).join(csv_lines)

        if output_frames:
            first = output_frames[0]
            if all(f.shape == first.shape for f in output_frames):
                stacked = torch.from_numpy(np.stack(output_frames)).float() / 255.0
            else:  # video with changing size (rare): pad to max canvas with black
                max_h = max(f.shape[0] for f in output_frames)
                max_w = max(f.shape[1] for f in output_frames)
                padded = []
                for f in output_frames:
                    canvas = np.zeros((max_h, max_w, 3), dtype=np.uint8)
                    canvas[:f.shape[0], :f.shape[1]] = f
                    padded.append(canvas)
                stacked = torch.from_numpy(np.stack(padded)).float() / 255.0
        else:
            stacked = torch.zeros((1, 64, 64, 3), dtype=torch.float32)

        print(
            f"[{TAG}] Processed {total_processed} frame(s), detected {detected_count} "
            f"({ratio:.1%}), source={payload['source']}"
        )
        return (stacked, pose_json, pose_csv, float(ratio), int(total_processed))


# ---------------------------------------------------------------------------
# Optional GLB export: animated skinned mesh + region bones.
#
# bone_mode="per_point" (default): 478 bones, one per landmark, under a
# single "head" anchor bone that carries the global head motion
# (similarity fit over all points); each point bone carries only its
# residual local motion, so skinning still tracks landmarks exactly.
# bone_mode="regions": 5 coarse bones (head/nose/jaw/eye_left/eye_right)
# with per-region similarity motion. mesh_mode="points" (default) exports a
# bare point cloud (no faces); "surface" adds the Delaunay triangulation
# (approximate topology, not the official MediaPipe tessellation).
# Rest shape is the generalized-Procrustes mean of the detected frames.
# Units: metres, glTF axes (X right, Y up, Z toward viewer). Scale is set by
# the canonical inter-eye distance (33<->263 = 89.9 mm).
# ---------------------------------------------------------------------------

_GLB_BONES = ("head", "nose", "jaw", "eye_left", "eye_right")
_GLB_SEEDS = (10, 1, 152, 33, 263)  # forehead, nose tip, chin, eye corners
_GLB_INTER_EYE_M = 0.0899

# Region-aware zero-phase temporal denoising:
# - Eyes + irises: light 0.3x Gaussian keeps blinks snappy and retains natural
#   lively eye micro-motion.
# - Lips + mouth: cubic Savitzky-Golay (win=7 XY, win=9 depth) suppresses high-
#   frequency detection jitter (~65% less noise) while preserving ~98%+ of peak
#   opening amplitude and fast speech consonants (no "anesthetized" damping).
# - Rest of face (nose/cheeks/forehead/jaw): full Gaussian sigma for stability.
_GLB_EYE_SIGMA_FACTOR = 0.3
_GLB_EYE_MOTION_IDX = np.array(sorted(set(
    # right eye: upper/lower rims + expanded eyelid pools
    (33, 246, 161, 160, 159, 158, 157, 173, 133, 247, 30, 29, 27, 28, 56, 190, 243, 113, 225, 224, 223, 222, 221, 189)
    + (33, 7, 163, 144, 145, 153, 154, 155, 133, 130, 25, 110, 24, 23, 22, 26, 112, 243, 226, 31, 228, 229, 230, 231, 232, 233)
    # left eye: upper/lower rims + expanded eyelid pools
    + (263, 466, 388, 387, 386, 385, 384, 398, 362, 467, 260, 259, 257, 258, 286, 414, 463, 342, 445, 444, 443, 442, 441, 413)
    + (263, 249, 390, 373, 374, 380, 381, 382, 362, 359, 255, 339, 254, 253, 252, 256, 341, 463, 446, 261, 448, 449, 450, 451, 452, 453)
    # irises (468-477)
    + tuple(range(468, 478))
)), dtype=np.int64)
_GLB_LIP_MOTION_IDX = np.array(sorted(set(
    # upper lip (incl. inner row + corners)
    (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
     183, 42, 41, 38, 12, 268, 271, 272, 407, 184, 74, 73, 72, 11, 302, 303, 304, 408, 164, 167, 165, 92, 186, 393, 391, 322, 410)
    # lower lip (incl. inner row + jaw underside)
    + (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
       96, 89, 179, 86, 15, 316, 403, 319, 325, 77, 90, 180, 85, 16, 315, 404, 320, 307,
       18, 200, 199, 83, 182, 106, 43, 57, 313, 406, 335, 273, 287)
)), dtype=np.int64)
_SAVGOL_7_CUBIC = np.array([-2.0, 3.0, 6.0, 7.0, 6.0, 3.0, -2.0], dtype=np.float64) / 21.0
_SAVGOL_9_CUBIC = np.array([-21.0, 14.0, 39.0, 54.0, 59.0, 54.0, 39.0, 14.0, -21.0], dtype=np.float64) / 231.0


def _kabsch_rigid(src: np.ndarray, dst: np.ndarray):
    """Rigid (R, t) minimizing |R @ src + t - dst| for row-vector points."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    ms = src.mean(axis=0)
    md = dst.mean(axis=0)
    X = src - ms
    Y = dst - md
    H = X.T @ Y
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = md - R @ ms
    return R, t


def _umeyama(src: np.ndarray, dst: np.ndarray):
    """Similarity (scale, R, t) mapping src onto dst (row-vector points)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    ms = src.mean(axis=0)
    md = dst.mean(axis=0)
    X = src - ms
    Y = dst - md
    R, _t = _kabsch_rigid(src, dst)
    denom = float(np.sum(X * X))
    scale = float(np.sum(Y * (X @ R.T)) / denom) if denom > 1e-12 else 1.0
    t = md - scale * (R @ ms)
    return scale, R, t


def _mean_shape(shapes):
    """Generalized Procrustes mean of (N, 3) shapes."""
    ref = np.asarray(shapes[0], dtype=np.float64).copy()
    for _ in range(3):
        aligned = []
        for s in shapes:
            scale, R, t = _umeyama(s, ref)
            aligned.append(scale * (np.asarray(s, dtype=np.float64) @ R.T) + t)
        ref = np.mean(aligned, axis=0)
    return ref


def _gaussian_smooth_1d(values, sigma: float):
    """Zero-phase Gaussian smoothing along axis 0 (edge-padded, no lag)."""
    values = np.asarray(values, dtype=np.float64)
    if sigma is None or float(sigma) <= 0 or len(values) < 3:
        return values.copy()
    sigma = float(sigma)
    try:
        from scipy.ndimage import gaussian_filter1d

        return gaussian_filter1d(values, sigma=sigma, axis=0, mode="nearest")
    except Exception:
        radius = max(1, int(math.ceil(3 * sigma)))
        x = np.arange(-radius, radius + 1, dtype=np.float64)
        kernel = np.exp(-0.5 * (x / sigma) ** 2)
        kernel /= kernel.sum()
        flat = values.reshape(len(values), -1)
        padded = np.pad(flat, ((radius, radius), (0, 0)), mode="edge")
        out = np.empty_like(flat)
        for j in range(flat.shape[1]):
            out[:, j] = np.convolve(padded[:, j], kernel, mode="valid")
        return out.reshape(values.shape)


def _median_filter_1d(values, window: int = 5):
    values = np.asarray(values, dtype=np.float64)
    if window < 3 or len(values) < window:
        return values.copy()
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.array([
        np.median(padded[i:i + window]) for i in range(len(values))
    ])


def _savgol_1d(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Zero-phase 1D Savitzky-Golay convolution along axis 0 (edge-padded)."""
    k = len(kernel)
    if arr.shape[0] < k:
        return np.array(arr, dtype=np.float64, copy=True)
    r = k // 2
    padded = np.pad(arr, [(r, r)] + [(0, 0)] * (arr.ndim - 1), mode="edge")
    return np.tensordot(kernel, np.lib.stride_tricks.sliding_window_view(padded, k, axis=0), axes=([0], [-1]))


def _smooth_trajectories(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth (K, N, 3) px trajectories with region-appropriate zero-phase filters:
    - General face: Gaussian xy at sigma, z (depth) at 2*sigma.
    - Eyes + irises (_GLB_EYE_MOTION_IDX): light 0.3x Gaussian so blinks and
      natural micro-saccades stay crisp.
    - Lips + mouth (_GLB_LIP_MOTION_IDX): cubic Savitzky-Golay (win=7 XY,
      win=9 depth) to cut high-frequency detection noise while preserving ~98%+
      of peak opening amplitude and speech snap."""
    out = np.array(arr, dtype=np.float64, copy=True)
    out[:, :, :2] = _gaussian_smooth_1d(out[:, :, :2], sigma)
    out[:, :, 2:3] = _gaussian_smooth_1d(out[:, :, 2:3], sigma * 2.0)
    if float(sigma) > 0 and arr.shape[1] > 1:
        eye_idx = _GLB_EYE_MOTION_IDX[_GLB_EYE_MOTION_IDX < arr.shape[1]]
        if len(eye_idx):
            eye_sigma = float(sigma) * _GLB_EYE_SIGMA_FACTOR
            out[:, eye_idx, :2] = _gaussian_smooth_1d(arr[:, eye_idx, :2], eye_sigma)
            out[:, eye_idx, 2:3] = _gaussian_smooth_1d(arr[:, eye_idx, 2:3], eye_sigma * 2.0)
        lip_idx = _GLB_LIP_MOTION_IDX[_GLB_LIP_MOTION_IDX < arr.shape[1]]
        if len(lip_idx):
            out[:, lip_idx, :2] = _savgol_1d(arr[:, lip_idx, :2], _SAVGOL_7_CUBIC)
            out[:, lip_idx, 2:3] = _savgol_1d(arr[:, lip_idx, 2:3], _SAVGOL_9_CUBIC)
    return out


def _stable_head_indices(rest_gl: np.ndarray) -> np.ndarray:
    """Rigid-skull point selection from rest geometry (upper face, far from
    eyes/mouth/chin landmarks) for fitting the head anchor motion without
    expression leakage from eyelids/jaw."""
    pts = np.asarray(rest_gl, dtype=np.float64)
    eye_l, eye_r = pts[33], pts[263]
    mouth_l, mouth_r, chin = pts[61], pts[291], pts[152]
    inter = float(np.linalg.norm(eye_l - eye_r)) or 1.0
    ys = pts[:, 1]
    span = float(ys.max() - ys.min()) or 1.0
    yn = (ys - ys.min()) / span  # 0 = chin .. 1 = forehead top
    def _d2d(a):
        return np.linalg.norm(pts[:, :2] - a[:2], axis=1) / inter
    d_eye = np.minimum(_d2d(eye_l), _d2d(eye_r))
    d_mouth = np.minimum(np.minimum(_d2d(mouth_l), _d2d(mouth_r)), _d2d(chin))
    for y_min, eye_min, mouth_min in ((0.45, 0.45, 0.9), (0.35, 0.35, 0.7), (0.25, 0.25, 0.5)):
        idx = np.where((yn > y_min) & (d_eye > eye_min) & (d_mouth > mouth_min))[0]
        if len(idx) >= 30:
            return idx
    return np.arange(len(pts))


def _smooth_sims(sims, alpha: float = 0.55):
    """Zero-phase (forward-backward) EMA over similarity transforms (scale,
    rotation via nlerp, translation) so the head anchor is smooth with ZERO
    causal phase lag relative to the landmarks."""
    if len(sims) < 3:
        return sims
    from scipy.spatial.transform import Rotation

    def _ema_pass(seq):
        out = [seq[0]]
        prev_s, prev_R, prev_t = seq[0]
        prev_q = Rotation.from_matrix(prev_R).as_quat()
        for s_, R_, t_ in seq[1:]:
            q = Rotation.from_matrix(R_).as_quat()
            if float(np.dot(q, prev_q)) < 0:
                q = -q
            q_mix = prev_q + alpha * (q - prev_q)
            q_mix = q_mix / max(1e-12, float(np.linalg.norm(q_mix)))
            R_mix = Rotation.from_quat(q_mix).as_matrix()
            s_mix = prev_s + alpha * (float(s_) - prev_s)
            t_mix = prev_t + alpha * (np.asarray(t_, dtype=np.float64) - prev_t)
            out.append((float(s_mix), R_mix, t_mix))
            prev_s, prev_R, prev_t, prev_q = float(s_mix), R_mix, t_mix, q_mix
        return out

    fwd = _ema_pass(sims)
    return list(reversed(_ema_pass(list(reversed(fwd)))))


def _export_glb(save_path: str, keyframes, fps_fallback: float, every_n: int,
                bone_mode: str = "per_point", mesh_mode: str = "points",
                smooth_sigma: float = 1.0) -> Path:
    from scipy.spatial import Delaunay
    from scipy.spatial.transform import Rotation

    if not keyframes:
        raise RuntimeError("no detected frames to export")
    every = max(1, int(every_n or 1))
    sampled = keyframes[::every]
    shapes_px = [np.asarray(item[1], dtype=np.float64) for item in sampled]
    video_size = None
    for _item in sampled:
        if len(_item) > 2 and _item[2]:
            video_size = (int(_item[2][0]), int(_item[2][1]))
            break

    def to_glb_space(pts_px):
        # image px (x right, y down, z into scene) -> glTF (x right, y up, z toward viewer)
        out = np.empty_like(pts_px)
        out[:, 0] = pts_px[:, 0]
        out[:, 1] = -pts_px[:, 1]
        out[:, 2] = -pts_px[:, 2]
        return out

    if smooth_sigma and float(smooth_sigma) > 0 and len(shapes_px) >= 3:
        shapes_px = [s for s in _smooth_trajectories(np.stack(shapes_px), float(smooth_sigma))]
    mean_px = _mean_shape(shapes_px)
    rest_raw = to_glb_space(mean_px)
    frames_raw = [to_glb_space(s) for s in shapes_px]

    def _eye_scale(pts_gl):
        d = float(np.linalg.norm(pts_gl[33] - pts_gl[263]))
        return _GLB_INTER_EYE_M / d if d > 1e-9 else 0.001

    # ONE global scale (from the rest mean shape) for all frames. Per-frame
    # eye-distance scaling made the whole face pulse whenever eye corners
    # shifted (blinks, expression, yaw foreshortening), smoothing or not.
    global_scale = _eye_scale(rest_raw)
    rest = rest_raw * global_scale
    centroid = rest.mean(axis=0)
    rest = rest - centroid
    frames = [f * global_scale - centroid for f in frames_raw]
    # Head anchor motion: similarity fit over rigid-skull points only,
    # temporally smoothed (expression points still track exactly via locals).
    stable_idx = _stable_head_indices(rest)
    head_sims = _smooth_sims([_umeyama(rest[stable_idx], f[stable_idx]) for f in frames])
    frames_stack = np.stack(frames)  # (K, 478, 3)

    timestamps = [item[0] for item in sampled]
    times = None
    if all(ts is not None for ts in timestamps):
        t_arr = np.array(timestamps, dtype=np.float64)
        t_arr = t_arr - t_arr[0]
        if len(t_arr) <= 1 or bool(np.all(np.diff(t_arr) > 0)):
            times = t_arr
    if times is None:
        fps = float(fps_fallback) if fps_fallback and float(fps_fallback) > 0 else 24.0
        times = np.arange(len(sampled), dtype=np.float64) / fps

    # Delaunay triangulation once: surface triangles + spanning-tree edges.
    tri = Delaunay(rest[:, :2])
    simplices = np.asarray(tri.simplices, dtype=np.int64)

    def _edge(a, b):
        return np.linalg.norm(rest[a, :2] - rest[b, :2], axis=1)

    max_edge = np.maximum(
        np.maximum(_edge(simplices[:, 0], simplices[:, 1]), _edge(simplices[:, 1], simplices[:, 2])),
        _edge(simplices[:, 2], simplices[:, 0]),
    )
    tris = simplices[max_edge <= np.median(max_edge) * 3.0].copy()
    v0, v1, v2 = rest[tris[:, 0]], rest[tris[:, 1]], rest[tris[:, 2]]
    flip = np.cross(v1 - v0, v2 - v0)[:, 2] < 0
    tmp = tris[flip, 1].copy()
    tris[flip, 1] = tris[flip, 2]
    tris[flip, 2] = tmp

    blob = bytearray()
    accessors = []
    buffer_views = []

    def add_accessor(arr, component_type, acc_type, minmax=False):
        while len(blob) % 4:
            blob.append(0)
        data = np.ascontiguousarray(arr).tobytes()
        offset = len(blob)
        blob.extend(data)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data)})
        acc = {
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

    def ibm_accessor_from_matrices(mats):
        ibms = []
        for M in mats:
            ibms.append(np.linalg.inv(np.asarray(M, dtype=np.float64)).T.reshape(-1))  # column-major
        return add_accessor(np.array(ibms, dtype=np.float32), 5126, "MAT4")

    pos_acc = add_accessor(rest.astype(np.float32), 5126, "VEC3", minmax=True)
    idx_acc = None
    if mesh_mode == "surface":
        idx_acc = add_accessor(tris.reshape(-1).astype(np.uint32), 5125, "SCALAR")
    time_acc = add_accessor(times.astype(np.float32), 5126, "SCALAR", minmax=True)

    def make_primitive(joint_acc, weight_acc):
        prim = {
            "attributes": {"POSITION": pos_acc, "JOINTS_0": joint_acc, "WEIGHTS_0": weight_acc},
        }
        if mesh_mode == "surface":
            prim["indices"] = idx_acc
        else:
            prim["mode"] = 0  # POINTS: bare point cloud, no faces
        return prim

    samplers = []
    channels = []

    def add_channel(node_index, path, arr, acc_type):
        out_acc = add_accessor(arr.astype(np.float32), 5126, acc_type)
        samplers.append({"input": time_acc, "output": out_acc, "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": node_index, "path": path}})

    if bone_mode == "per_point":
        # Per-point bones under a single "head" anchor bone. The head bone
        # carries the global head motion (similarity fit over all points, so
        # blinks/expressions on a few points cannot make it jump); each point
        # bone's local translation is its landmark residual relative to that
        # head motion. Point bone world orientation = headRotation @ Rf, so
        # bones face forward (glTF +Z -> Blender -Y) and turn with the head.
        # Rest: head at the rest-shape centroid (origin), point bones at
        # their rest landmarks. Head is skin joint 0 (unused by verts).
        def _forward_basis():
            y = np.array([0.0, 0.0, 1.0])
            x = np.array([1.0, 0.0, 0.0])
            z = np.cross(x, y)
            return np.column_stack([x, y, z])

        Rf = _forward_basis()
        head_node = 1

        def bone_node(i):
            return 2 + i

        nodes = [
            {"name": "face_mesh", "mesh": 0, "skin": 0},
            {"name": "head", "translation": [0.0, 0.0, 0.0],
             "rotation": [float(v) for v in Rotation.from_matrix(Rf).as_quat()],
             "children": [2 + i for i in range(N_LANDMARKS)]},
        ]
        for i in range(N_LANDMARKS):
            nodes.append({
                "name": f"lm_{i:03d}",
                "translation": [float(v) for v in Rf.T @ rest[i]],
            })

        joints = np.zeros((N_LANDMARKS, 4), dtype=np.uint16)
        joints[:, 0] = np.arange(1, N_LANDMARKS + 1, dtype=np.uint16)
        weights = np.zeros((N_LANDMARKS, 4), dtype=np.float32)
        weights[:, 0] = 1.0
        joint_acc = add_accessor(joints, 5123, "VEC4")
        weight_acc = add_accessor(weights, 5126, "VEC4")

        _head_rest = np.eye(4)
        _head_rest[:3, :3] = Rf
        ibm_mats = [_head_rest]
        for i in range(N_LANDMARKS):
            M = np.eye(4)
            M[:3, :3] = Rf
            M[:3, 3] = rest[i]
            ibm_mats.append(M)
        ibm_acc = ibm_accessor_from_matrices(ibm_mats)

        # Global head motion per keyframe (similarity over all points).
        sims = head_sims
        head_trans = np.array([t for _s, _R, t in sims])
        head_quats = np.array([Rotation.from_matrix(R_ @ Rf).as_quat() for _s, R_, _t in sims])
        head_scales = np.array([[s_, s_, s_] for s_, _R, _t in sims])
        add_channel(head_node, "translation", head_trans, "VEC3")
        add_channel(head_node, "rotation", head_quats, "VEC4")
        add_channel(head_node, "scale", head_scales, "VEC3")

        # Point locals: t_loc(k) = Rf^T R_head(k)^T (p_i(k) - t_head(k)) / s_head(k)
        # (row-vector form of inv(HeadWorld_k) @ DesiredWorld_ik translation;
        # local rotation is identity, local scale is 1/s_head which skinning
        # cancels exactly for one-hot verts, so it is not animated).
        local_trans = np.empty((len(frames), N_LANDMARKS, 3))
        for k, (s_, R_, t_) in enumerate(sims):
            local_trans[k] = ((frames_stack[k] - t_) @ R_ @ Rf) / s_
        for i in range(N_LANDMARKS):
            add_channel(bone_node(i), "translation", local_trans[:, i, :], "VEC3")

        skin = {
            "name": "face_skin",
            "joints": [head_node] + [bone_node(i) for i in range(N_LANDMARKS)],
            "inverseBindMatrices": ibm_acc,
            "skeleton": head_node,
        }
        meshes = [{"name": "face_landmarks_478", "primitives": [make_primitive(joint_acc, weight_acc)]}]
    else:
        # ---- region bones (legacy coarse mode) ----
        seed_pos = rest[list(_GLB_SEEDS)]
        dists = np.linalg.norm(rest[:, None, :] - seed_pos[None, :, :], axis=2)
        assign = np.argmin(dists, axis=1)
        regions = [np.where(assign == b)[0] for b in range(len(_GLB_BONES))]
        inv_sq = 1.0 / np.maximum(dists, 1e-9) ** 2
        top = np.argsort(-inv_sq, axis=1)[:, :3]
        w_top = np.take_along_axis(inv_sq, top, axis=1)
        w_top = w_top / np.maximum(w_top.sum(axis=1, keepdims=True), 1e-12)
        joints = np.concatenate(
            [top, np.zeros((len(top), 1), dtype=top.dtype)], axis=1
        ).astype(np.uint16)
        weights = np.concatenate(
            [w_top, np.zeros((len(w_top), 1), dtype=np.float32)], axis=1
        ).astype(np.float32)
        joint_acc = add_accessor(joints, 5123, "VEC4")
        weight_acc = add_accessor(weights, 5126, "VEC4")

        def _sim_matrix(scale_, R_, t_):
            M = np.eye(4)
            M[:3, :3] = scale_ * R_
            M[:3, 3] = t_
            return M

        all_idx = np.arange(len(rest))
        # Bone forward = glTF +Z (Blender -Y after import): basis columns
        # X=(1,0,0), Y=(0,0,1), Z=(0,-1,0).
        _Rf = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        rest_worlds = []
        for b in range(len(_GLB_BONES)):
            M = np.eye(4)
            M[:3, :3] = _Rf
            M[:3, 3] = seed_pos[b]
            rest_worlds.append(M)
        ibm_acc = ibm_accessor_from_matrices(rest_worlds)
        sim_worlds = []
        for b in range(len(_GLB_BONES)):
            if b == 0:
                sim_worlds.append([_sim_matrix(*sim) for sim in head_sims])
                continue
            idx_b = regions[b]
            bone_sims = []
            for frame_pts in frames:
                if len(idx_b) >= 4:
                    bone_sims.append(_sim_matrix(*_umeyama(rest[idx_b], frame_pts[idx_b])))
                elif bone_sims:
                    bone_sims.append(bone_sims[-1])
                else:
                    bone_sims.append(np.eye(4))
            sim_worlds.append(bone_sims)
        for b in range(1, len(_GLB_BONES)):
            if len(regions[b]) < 4:
                sim_worlds[b] = list(sim_worlds[0])
        # Animated joint world = KabschSim * restJointWorld (glTF skinning
        # applies jointWorld * inv(restJointWorld) to bind-pose verts).
        worlds = [
            [sim @ rest_worlds[b] for sim in sim_worlds[b]]
            for b in range(len(_GLB_BONES))
        ]

        for b in range(len(_GLB_BONES)):
            node_index = 1 + b
            translations = np.empty((len(frames), 3))
            quats = np.empty((len(frames), 4))
            scales = np.empty((len(frames), 3))
            for k in range(len(frames)):
                L = worlds[b][k] if b == 0 else np.linalg.inv(worlds[0][k]) @ worlds[b][k]
                sc = float(np.linalg.norm(L[:3, 0])) or 1.0
                R_loc = L[:3, :3] / sc
                U, _S, Vt = np.linalg.svd(R_loc)
                if np.linalg.det(U @ Vt) < 0:
                    U[:, -1] *= -1
                translations[k] = L[:3, 3]
                quats[k] = Rotation.from_matrix(U @ Vt).as_quat()  # xyzw
                scales[k] = (sc, sc, sc)
            add_channel(node_index, "translation", translations, "VEC3")
            add_channel(node_index, "rotation", quats, "VEC4")
            add_channel(node_index, "scale", scales, "VEC3")

        nodes = [{"name": "face_mesh", "mesh": 0, "skin": 0}]
        for b, name in enumerate(_GLB_BONES):
            local_t = seed_pos[b] if b == 0 else _Rf.T @ (seed_pos[b] - seed_pos[0])
            node = {"name": name, "translation": [float(v) for v in local_t]}
            if b == 0:
                node["children"] = [2, 3, 4, 5]
                node["rotation"] = [float(v) for v in Rotation.from_matrix(_Rf).as_quat()]
            nodes.append(node)
        skin = {
            "name": "face_skin",
            "joints": [1, 2, 3, 4, 5],
            "inverseBindMatrices": ibm_acc,
            "skeleton": 1,
        }
        meshes = [{"name": "face_landmarks_478", "primitives": [make_primitive(joint_acc, weight_acc)]}]

    gltf = {
        "asset": {"version": "2.0", "generator": "CRT-Nodes Face Pose (py-feat/mp_facemesh_v2)"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": [0, 1]}],
        "nodes": nodes,
        "meshes": meshes,
        "skins": [skin],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(blob)}],
        "animations": [{"name": "FacePose", "samplers": samplers, "channels": channels}],
    }

    if video_size:
        # Registration data so importers can align the rig to the video
        # frame pixels (plane size/offset <-> landmark pixel positions).
        gltf["extras"] = {
            "crt_registration": {
                "video_width": int(video_size[0]),
                "video_height": int(video_size[1]),
                "rest_landmarks_px": [
                    [round(float(x), 1), round(float(y), 1)] for x, y in mean_px[:, :2]
                ],
            }
        }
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

    out_path = Path(save_path).expanduser()
    if not out_path.is_absolute():
        import folder_paths

        out_path = Path(folder_paths.get_output_directory()) / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(payload)
    return out_path
