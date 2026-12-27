# Google GNM (Generative aNthropometric Model) v4 ComfyUI Wrapper Nodes (CRT)
# Category: CRT/3D/GNM
#
# Modular 4-stage + All-in-One face mocap wrappers built around Google's GNM v4
# Prediction & OpenXR Conversion stack (https://github.com/google/GNM, Apache-2.0),
# designed to run alongside CRT/3D/Face (CRT_FacePoseMPFaceMesh) for direct A/B
# benchmarking of tracking coverage, pose stability, expression fidelity, and
# Blender rig/mesh export quality.
#
# Nodes in CRT/3D/GNM:
#   1. CRT_GNMModelLoader       - GNM Model Loader (CRT)
#   2. CRT_GNMLandmarks         - GNM Landmarks (GLR) (CRT)
#   3. CRT_GNMMeshPredict       - GNM 3D Mesh Predict (GMR) (CRT)
#   4. CRT_GNMVideoFitter       - GNM 3D Fitter (JAX) (CRT)
#   5. CRT_GNMOpenXRBlendshapes - GNM OpenXR Blendshapes (CRT)
#   6. CRT_GNMExportAndPose     - GNM Export & Pose (CRT)
#   7. CRT_GNMFaceMocap         - GNM Face Mocap (All-in-One) (CRT)

from __future__ import annotations

import dataclasses
import json
import time
from typing import Any

import numpy as np

from . import _gnm_runtime as rt

CATEGORY = "CRT/3D/GNM"


def _make_comfy_progress_cb():
    try:
        import comfy.utils as comfy_utils

        pbar_holder: list[Any] = [None]

        def _cb(done: int, total: int):
            total_i = max(1, int(total))
            if pbar_holder[0] is None:
                pbar_holder[0] = comfy_utils.ProgressBar(total_i)
            pbar_holder[0].update_absolute(min(int(done), total_i), total_i)

        return _cb
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 1. GNM Model Loader (CRT)
# ---------------------------------------------------------------------------

class CRT_GNMModelLoader:
    """Loads & caches Google GNM v4 models (GLR, GMR, GNM HEAD shape, OpenXR mapper)
    into ComfyUI/models/gnm/. Models are loaded lazily if unchecked so lightweight
    GLR-only benchmarks do not download multi-GB checkpoints."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "glr_preset": (
                    ["vit_large", "edge_xxs"],
                    {
                        "default": "vit_large",
                        "tooltip": (
                            "GLR dense 729-landmark model preset. "
                            "vit_large (~1.59 GB, highest accuracy) or edge_xxs (~33 MB, fast smoke test)."
                        ),
                    },
                ),
                "load_gmr": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Load GMR vit_large (~1.87 GB) for 3D GNM v4 Head regression (identity/expression/pose).",
                    },
                ),
                "gmr_signature": (
                    ["inference_with_camera_to_image", "inference"],
                    {
                        "default": "inference_with_camera_to_image",
                        "tooltip": "GMR TFLite signature. inference_with_camera_to_image conditions 3D prediction on camera pinhole intrinsics.",
                    },
                ),
                "load_shape_model": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Load GNM v4 HEAD parametric shape model (gnm_head.npz + fitter vertex groups).",
                    },
                ),
                "load_openxr_mapper": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Load GNM v4 PCA (383-d) -> 68 OpenXR blendshapes TFLite mapper (~2.58 MiB, runs via LiteRT).",
                    },
                ),
                "accelerator": (
                    ["auto", "cpu", "gpu"],
                    {
                        "default": "auto",
                        "tooltip": "LiteRT delegate for GLR/GMR. auto tries GPU delegate and transparently falls back to XNNPACK CPU on Windows.",
                    },
                ),
                "cpu_threads": (
                    "INT",
                    {
                        "default": 4,
                        "min": 0,
                        "max": 64,
                        "tooltip": "CPU thread count for LiteRT XNNPACK / OpenXR mapper (0 = LiteRT default).",
                    },
                ),
                "source": (
                    ["HTTP", "HUGGING_FACE", "KAGGLE"],
                    {
                        "default": "HTTP",
                        "tooltip": "Remote checkpoint host for automatic first-use downloads (HTTP = direct Hugging Face CDN).",
                    },
                ),
                "keep_models_loaded": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Keep loaded GNM models cached in memory across queue runs.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("GNM_MODELS",)
    RETURN_NAMES = ("gnm_models",)
    FUNCTION = "load_models"
    CATEGORY = CATEGORY

    def load_models(
        self,
        glr_preset="vit_large",
        load_gmr=True,
        gmr_signature="inference_with_camera_to_image",
        load_shape_model=True,
        load_openxr_mapper=True,
        accelerator="auto",
        cpu_threads=4,
        source="HTTP",
        keep_models_loaded=True,
    ):
        rt.require_gnm()
        cache_root = rt.get_gnm_cache_root()
        lm_model, resolved_acc = rt.load_landmark_model(
            glr_preset,
            accelerator=accelerator,
            cpu_threads=cpu_threads,
            source=source,
            cache_root=cache_root,
        )
        gmr_model = None
        if load_gmr:
            gmr_model, resolved_acc = rt.load_gmr_model(
                "vit_large",
                signature=gmr_signature,
                accelerator=accelerator,
                cpu_threads=cpu_threads,
                source=source,
                cache_root=cache_root,
            )
        gnm_shape = (
            rt.load_gnm_shape_model("HEAD", source=source, cache_root=cache_root)
            if load_shape_model
            else None
        )
        mapper = (
            rt.load_openxr_mapper(
                cpu_threads=max(1, int(cpu_threads or 4)),
                source=source,
                cache_root=cache_root,
            )
            if load_openxr_mapper
            else None
        )

        bundle = rt.GNMModelBundle(
            glr_preset=glr_preset,
            gmr_preset="vit_large",
            gmr_signature=gmr_signature,
            accelerator_requested=accelerator,
            accelerator_resolved=resolved_acc,
            cpu_threads=int(cpu_threads),
            source=source,
            cache_root=cache_root,
            keep_models_loaded=bool(keep_models_loaded),
            landmark_model=lm_model,
            gmr_model=gmr_model,
            gnm_shape=gnm_shape,
            openxr_mapper=mapper,
        )
        return (bundle,)


# ---------------------------------------------------------------------------
# 2. GNM Landmarks (GLR) (CRT)
# ---------------------------------------------------------------------------

class CRT_GNMLandmarks:
    """Stage 1: Face detection / uncertainty-guided video tracking and dense
    729-point 2D facial + intraoral landmark regression with per-point sigmas."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gnm_models": ("GNM_MODELS",),
                "detector_mode": (
                    [
                        "tracker_iterative",
                        "tracker_sliding_window",
                        "per_frame_iterative",
                        "per_frame_sliding_window",
                    ],
                    {
                        "default": "tracker_iterative",
                        "tooltip": (
                            "tracker_* uses GNM's uncertainty-guided LandmarkTracker across video frames "
                            "(fast & temporally coherent). sliding_window is slower but catches tiny/hard faces."
                        ),
                    },
                ),
                "refinement_steps": (
                    "INT",
                    {
                        "default": 1,
                        "min": 0,
                        "max": 3,
                        "tooltip": "Iterative ROI re-centering passes for GLR landmarks (1 = GNM video example default).",
                    },
                ),
                "frame_stride": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 1000,
                        "tooltip": "Process every Nth frame (1 = all frames).",
                    },
                ),
                "max_frames": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 1000000,
                        "tooltip": "Maximum number of processed frames after stride (0 = all).",
                    },
                ),
                "timestamp_fps": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1000.0,
                        "step": 0.01,
                        "tooltip": "FPS for timestamps in IMAGE batch mode (0 = unknown). Video files use container FPS.",
                    },
                ),
                "draw_overlay": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Draw 729 landmarks (colored by uncertainty sigma), bbox, and optional wireframe.",
                    },
                ),
                "draw_connectivity": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Draw GNM landmark connectivity edges on the overlay.",
                    },
                ),
            },
            "optional": {
                "images": (
                    "IMAGE",
                    {"tooltip": "Input frames / image batch. Ignored when video_path is set."},
                ),
                "video_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Path to a video file (takes precedence over images). Relative paths resolve against ComfyUI/input.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("GNM_LANDMARKS", "IMAGE", "STRING", "FLOAT", "INT")
    RETURN_NAMES = (
        "gnm_landmarks",
        "landmarks_overlay",
        "landmarks_json",
        "detection_ratio",
        "frames_processed",
    )
    FUNCTION = "predict_landmarks"
    CATEGORY = CATEGORY

    def predict_landmarks(
        self,
        gnm_models: rt.GNMModelBundle,
        detector_mode="tracker_iterative",
        refinement_steps=1,
        frame_stride=1,
        max_frames=0,
        timestamp_fps=0.0,
        draw_overlay=True,
        draw_connectivity=True,
        images=None,
        video_path="",
    ):
        frames_rgb, frame_indices, timestamps, src_kind, src_path, img_size, fps = (
            rt.load_source_frames(
                images,
                video_path,
                frame_stride=frame_stride,
                max_frames=max_frames,
                timestamp_fps=timestamp_fps,
            )
        )
        lm_data = rt.run_glr_landmarks(
            gnm_models,
            frames_rgb,
            frame_indices,
            timestamps,
            source_kind=src_kind,
            source_path=src_path,
            image_size=img_size,
            fps=fps,
            detector_mode=detector_mode,
            refinement_steps=refinement_steps,
            progress_cb=_make_comfy_progress_cb(),
        )

        num_frames = len(lm_data.frames_rgb)
        det_count = int(lm_data.detected.sum())
        ratio = (det_count / num_frames) if num_frames else 0.0

        overlay_frames = []
        json_frames = []
        for i in range(num_frames):
            det = bool(lm_data.detected[i])
            mean_sig = (
                float(np.nanmean(lm_data.sigmas_2d[i]))
                if (det and np.any(np.isfinite(lm_data.sigmas_2d[i])))
                else None
            )
            if draw_overlay:
                lines = (
                    [
                        f"GNM GLR ({lm_data.glr_preset})  729 pts  mean_sigma={mean_sig:.2f}px"
                        if mean_sig is not None
                        else f"GNM GLR ({lm_data.glr_preset})  729 pts"
                    ]
                    if det
                    else [f"GNM GLR ({lm_data.glr_preset})  NO FACE"]
                )
                overlay_frames.append(
                    rt.draw_landmarks_overlay(
                        lm_data.frames_rgb[i],
                        bbox=lm_data.boxes_xyxy[i] if det else None,
                        coords_2d=lm_data.landmarks_2d[i] if det else None,
                        sigmas_2d=lm_data.sigmas_2d[i] if det else None,
                        connectivity=lm_data.connectivity,
                        draw_connectivity=draw_connectivity,
                        text_lines=lines,
                    )
                )
            else:
                overlay_frames.append(lm_data.frames_rgb[i])

            json_frames.append(
                {
                    "frame": int(lm_data.frame_indices[i]),
                    "timestamp_sec": rt._round(lm_data.timestamps[i], 4),
                    "detected": det,
                    "confidence": rt._round(float(lm_data.box_confidences[i]), 4) if det else None,
                    "bbox_xyxy": [rt._round(float(v), 2) for v in lm_data.boxes_xyxy[i]]
                    if det
                    else None,
                    "mean_sigma_px": rt._round(mean_sig, 3),
                }
            )

        summary_json = json.dumps(
            {
                "model": f"google/glr-v4 ({lm_data.glr_preset})",
                "detector_mode": lm_data.detector_mode,
                "landmark_count": len(lm_data.landmark_indices),
                "image_size": list(lm_data.image_size),
                "frames_processed": num_frames,
                "frames_detected": det_count,
                "detection_ratio": rt._round(ratio, 4),
                "elapsed_sec": rt._round(lm_data.elapsed_sec, 3),
                "frames": json_frames,
            },
            indent=2,
        )

        return (
            lm_data,
            rt.frames_to_comfy_tensor(overlay_frames),
            summary_json,
            float(ratio),
            int(num_frames),
        )


# ---------------------------------------------------------------------------
# 3. GNM 3D Mesh Predict (GMR) (CRT)
# ---------------------------------------------------------------------------

class CRT_GNMMeshPredict:
    """Stage 2: Fast feed-forward 3D GNM v4 Head regression (GMRModel) producing
    per-frame identity (253), expression (383), 4-joint rotations, and 3D translation."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gnm_models": ("GNM_MODELS",),
                "gnm_landmarks": ("GNM_LANDMARKS",),
                "use_camera_intrinsics": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Pass pinhole camera intrinsics to GMR (requires inference_with_camera_to_image signature).",
                    },
                ),
                "fov_deg": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 120.0,
                        "step": 0.5,
                        "tooltip": "Camera field-of-view in degrees (0 = GNM default focal length from image size).",
                    },
                ),
                "draw_overlay": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Render projected 3D GNM landmarks + head pose axes overlay.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("GNM_FIT", "IMAGE")
    RETURN_NAMES = ("gnm_fit", "mesh_overlay")
    FUNCTION = "predict_mesh"
    CATEGORY = CATEGORY

    def predict_mesh(
        self,
        gnm_models: rt.GNMModelBundle,
        gnm_landmarks: rt.GNMLandmarksData,
        use_camera_intrinsics=True,
        fov_deg=0.0,
        draw_overlay=True,
    ):
        fit = rt.run_gmr_predict(
            gnm_models,
            gnm_landmarks,
            use_camera_intrinsics=use_camera_intrinsics,
            fov_deg=fov_deg,
            progress_cb=_make_comfy_progress_cb(),
        )
        overlay, _, _, _, _, _ = rt.build_pose_and_comparison_outputs(
            fit,
            draw_overlay=draw_overlay,
            draw_blendshape_bars=False,
        )
        return (fit, overlay)


# ---------------------------------------------------------------------------
# 4. GNM 3D Fitter (JAX) (CRT)
# ---------------------------------------------------------------------------

class CRT_GNMVideoFitter:
    """Stage 3: JAX FirstOrderFitter refining 3D GNM v4 Head parameters against
    GLR's 729 landmarks with shared identity, anatomical collision constraints,
    PnP warm-start, and temporal smoothness."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gnm_models": ("GNM_MODELS",),
                "gnm_landmarks": ("GNM_LANDMARKS",),
                "scenario": (
                    ["video", "single_image", "same_person_images", "independent_images"],
                    {
                        "default": "video",
                        "tooltip": (
                            "Fitting scenario preset. video shares one identity + focal length with "
                            "chunked temporal smoothing across frames."
                        ),
                    },
                ),
                "calibration_steps": (
                    "INT",
                    {
                        "default": 500,
                        "min": 20,
                        "max": 4000,
                        "step": 50,
                        "tooltip": (
                            "Optimization steps for Stage 1 identity/camera calibration "
                            "(GNM default is 2000; 300-600 is much faster on Windows CPU JAX for A/B tests)."
                        ),
                    },
                ),
                "temporal_steps": (
                    "INT",
                    {
                        "default": 500,
                        "min": 20,
                        "max": 4000,
                        "step": 50,
                        "tooltip": "Optimization steps per chunk for Stage 2 temporal video fitting.",
                    },
                ),
                "chunk_size": (
                    "INT",
                    {
                        "default": 65,
                        "min": 8,
                        "max": 256,
                        "tooltip": "Number of frames per overlapping chunk in video temporal fitting.",
                    },
                ),
                "max_calibration_frames": (
                    "INT",
                    {
                        "default": 60,
                        "min": 1,
                        "max": 200,
                        "tooltip": "Max uniformly sampled keyframes used during Stage 1 identity/camera calibration.",
                    },
                ),
                "use_pnp_init": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Run GNMPnPInitializer rigid warm-start before JAX optimization.",
                    },
                ),
                "fov_deg": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 120.0,
                        "step": 0.5,
                        "tooltip": "Initial camera FOV in degrees (0 = GNM default focal=max(W,H)).",
                    },
                ),
                "draw_overlay": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Render fitted 3D GNM landmarks + head pose axes overlay.",
                    },
                ),
            },
            "optional": {
                "initial_fit": (
                    "GNM_FIT",
                    {
                        "tooltip": "Optional GMR fit from GNM 3D Mesh Predict to reuse instead of re-running GMR.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("GNM_FIT", "IMAGE")
    RETURN_NAMES = ("gnm_fit", "fit_overlay")
    FUNCTION = "run_fitter"
    CATEGORY = CATEGORY

    def run_fitter(
        self,
        gnm_models: rt.GNMModelBundle,
        gnm_landmarks: rt.GNMLandmarksData,
        scenario="video",
        calibration_steps=500,
        temporal_steps=500,
        chunk_size=65,
        max_calibration_frames=60,
        use_pnp_init=True,
        fov_deg=0.0,
        draw_overlay=True,
        initial_fit: rt.GNMFitData | None = None,
    ):
        fit = rt.run_jax_fitter(
            gnm_models,
            gnm_landmarks,
            initial_fit=initial_fit,
            scenario_name=scenario,
            calibration_steps=calibration_steps,
            temporal_steps=temporal_steps,
            chunk_size=chunk_size,
            max_calibration_frames=max_calibration_frames,
            use_pnp_init=use_pnp_init,
            fov_deg=fov_deg,
        )
        overlay, _, _, _, _, _ = rt.build_pose_and_comparison_outputs(
            fit,
            draw_overlay=draw_overlay,
            draw_blendshape_bars=False,
        )
        return (fit, overlay)


# ---------------------------------------------------------------------------
# 5. GNM OpenXR Blendshapes (CRT)
# ---------------------------------------------------------------------------

class CRT_GNMOpenXRBlendshapes:
    """Stage 4: Maps GNM v4 383-d PCA expression coefficients + eye joint rotations
    into 68 OpenXR XR_ANDROID_face_tracking blendshapes [0, 1] with optional
    stateful temporal postprocessing (selective smoothing, tongue, eye-wink)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gnm_models": ("GNM_MODELS",),
                "gnm_fit": ("GNM_FIT",),
                "include_eye_look": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Fill the 8 eyes_look_* blendshapes from GNM left_eye / right_eye joint rotations via EyeLookConverter.",
                    },
                ),
                "selective_smoothing": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Apply GNM's stateful SelectiveSmoothingPostprocessor across frames.",
                    },
                ),
                "tongue_postprocessor": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Apply GNM's stateful TonguePostprocessor across frames.",
                    },
                ),
                "eye_wink_postprocessor": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Apply GNM's EyeWinkPostprocessor to keep blinks and winks crisp.",
                    },
                ),
                "eye_close_threshold": (
                    "FLOAT",
                    {
                        "default": 0.8,
                        "min": 0.1,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "EyeWinkPostprocessor eye_close_threshold.",
                    },
                ),
                "eye_start_closing_threshold": (
                    "FLOAT",
                    {
                        "default": 0.7,
                        "min": 0.1,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "EyeWinkPostprocessor eye_start_closing_threshold.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("GNM_FIT", "STRING", "STRING")
    RETURN_NAMES = ("gnm_fit", "blendshapes_json", "blendshapes_csv")
    FUNCTION = "convert_openxr"
    CATEGORY = CATEGORY

    def convert_openxr(
        self,
        gnm_models: rt.GNMModelBundle,
        gnm_fit: rt.GNMFitData,
        include_eye_look=True,
        selective_smoothing=True,
        tongue_postprocessor=True,
        eye_wink_postprocessor=True,
        eye_close_threshold=0.8,
        eye_start_closing_threshold=0.7,
    ):
        mapper = gnm_models.ensure_openxr_mapper()
        left_eye = gnm_fit.rotations[:, 2, :] if include_eye_look else None
        right_eye = gnm_fit.rotations[:, 3, :] if include_eye_look else None

        raw_oxr = mapper.map_expression(
            gnm_fit.expression,
            left_eye_rotation=left_eye,
            right_eye_rotation=right_eye,
        )
        raw_oxr, blink_cal = rt.enhance_openxr_blinks_from_glr(
            raw_oxr, list(mapper.output_names), gnm_fit, gnm_models
        )
        post_on = bool(selective_smoothing or tongue_postprocessor or eye_wink_postprocessor)
        final_oxr = (
            rt.apply_openxr_postprocessors(
                raw_oxr,
                valid_mask=gnm_fit.detected,
                selective_smoothing=selective_smoothing,
                tongue_postprocessor=tongue_postprocessor,
                eye_wink_postprocessor=eye_wink_postprocessor,
                eye_close_threshold=eye_close_threshold,
                eye_start_closing_threshold=eye_start_closing_threshold,
            )
            if post_on
            else raw_oxr
        )
        new_meta = dict(gnm_fit.extra_meta or {})
        new_meta["glr_blink_calibrated"] = bool(blink_cal)
        enriched = dataclasses.replace(
            gnm_fit,
            openxr_blendshapes=final_oxr,
            openxr_names=mapper.output_names,
            openxr_postprocessed=post_on,
            extra_meta=new_meta,
        )
        return (
            enriched,
            rt.format_openxr_json(enriched),
            rt.format_openxr_csv(enriched),
        )


# ---------------------------------------------------------------------------
# 6. GNM Export & Pose (CRT)
# ---------------------------------------------------------------------------

class CRT_GNMExportAndPose:
    """Converts a GNM_FIT into A/B comparison outputs matching CRT_FacePoseMPFaceMesh
    (pose_overlay, pose_json with stability/jitter metrics, pose_csv, blendshapes_csv)
    and optionally exports an animated Blender-ready GLB."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gnm_fit": ("GNM_FIT",),
                "smoothing_alpha": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.05,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Optional EMA smoothing on reported yaw/pitch/roll angles (1.0 = raw, no lag).",
                    },
                ),
                "fill_missing": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Hold last detected head pose on undetected frames (marked interpolated=true).",
                    },
                ),
                "draw_overlay": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Draw projected 3D GNM landmarks, pose axes, yaw/pitch/roll, and reprojection RMS.",
                    },
                ),
                "draw_blendshape_bars": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Draw top-10 active OpenXR blendshape bars on the right side of the overlay (when available).",
                    },
                ),
                "include_landmarks": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Include all 729 normalized landmarks + sigmas per frame in pose_json (large JSON).",
                    },
                ),
                "include_gnm_params": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Include raw GNM identity (253), expression (383), and joint rotations in pose_json.",
                    },
                ),
            },
            "optional": {
                "gnm_models": (
                    "GNM_MODELS",
                    {
                        "tooltip": "Optional model bundle (needed if exporting gnm_head_openxr morph targets without pre-loading OPENXR_HEAD).",
                    },
                ),
                "glb_save_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": (
                            "Optional: save an animated Blender-ready GLB. Empty = off. "
                            "Relative paths save under ComfyUI/output."
                        ),
                    },
                ),
                "glb_mode": (
                    ["gnm_head_openxr", "gnm_head_pca", "gnm_landmarks_rig"],
                    {
                        "default": "gnm_head_openxr",
                        "tooltip": (
                            "gnm_head_openxr = Full 3D GNM Head + 4-bone skeleton + 68 named OpenXR morph targets. "
                            "gnm_head_pca = Full 3D GNM Head + exact clip PCA morph targets. "
                            "gnm_landmarks_rig = 729-bone per-landmark rig (apples-to-apples with MP FaceMesh GLB)."
                        ),
                    },
                ),
                "glb_fps": (
                    "FLOAT",
                    {
                        "default": 24.0,
                        "min": 1.0,
                        "max": 240.0,
                        "step": 1.0,
                        "tooltip": "Fallback GLB animation FPS when source has no timestamps.",
                    },
                ),
                "glb_every_n_frames": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 1000,
                        "tooltip": "GLB keyframe stride over detected frames (1 = every frame).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING", "FLOAT", "INT", "STRING")
    RETURN_NAMES = (
        "pose_overlay",
        "pose_json",
        "pose_csv",
        "blendshapes_csv",
        "detection_ratio",
        "frames_processed",
        "glb_path",
    )
    FUNCTION = "export_and_pose"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def export_and_pose(
        self,
        gnm_fit: rt.GNMFitData,
        smoothing_alpha=1.0,
        fill_missing=True,
        draw_overlay=True,
        draw_blendshape_bars=True,
        include_landmarks=False,
        include_gnm_params=False,
        gnm_models: rt.GNMModelBundle | None = None,
        glb_save_path="",
        glb_mode="gnm_head_openxr",
        glb_fps=24.0,
        glb_every_n_frames=1,
    ):
        overlay, pose_json, pose_csv, bs_csv, ratio, total = (
            rt.build_pose_and_comparison_outputs(
                gnm_fit,
                smoothing_alpha=smoothing_alpha,
                fill_missing=fill_missing,
                draw_overlay=draw_overlay,
                draw_blendshape_bars=draw_blendshape_bars,
                include_landmarks=include_landmarks,
                include_gnm_params=include_gnm_params,
            )
        )

        written_str = ""
        if (glb_save_path or "").strip():
            try:
                written = rt.export_gnm_glb(
                    gnm_fit,
                    glb_save_path,
                    glb_mode=glb_mode,
                    fps_fallback=glb_fps,
                    every_n_frames=glb_every_n_frames,
                    bundle=gnm_models,
                )
                written_str = str(written)
                print(
                    f"[{rt.TAG}] GLB ({glb_mode}) saved to {written} "
                    f"({written.stat().st_size / 1024:.1f} KiB)"
                )
            except Exception as exc:
                print(f"[{rt.TAG}] GLB export failed (pose outputs unaffected): {exc}")

        return (overlay, pose_json, pose_csv, bs_csv, ratio, total, written_str)


# ---------------------------------------------------------------------------
# 7. GNM Face Mocap (All-in-One) (CRT)
# ---------------------------------------------------------------------------

class CRT_GNMFaceMocap:
    """All-in-one A/B drop-in comparison node mirroring CRT_FacePoseMPFaceMesh.
    Runs GLR -> (optional GMR) -> (optional JAX Fitter) -> OpenXR 68 Blendshapes ->
    Pose Overlay / JSON / CSV / Blender GLB in a single node."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline_mode": (
                    ["glr_gmr", "glr_gmr_fitter", "glr_only"],
                    {
                        "default": "glr_gmr",
                        "tooltip": (
                            "glr_gmr = Fast feed-forward 729 landmarks + 3D GMR + 68 OpenXR blendshapes (no JAX wait). "
                            "glr_gmr_fitter = Highest accuracy & temporal smoothness via JAX FirstOrderFitter. "
                            "glr_only = Lightweight 729 landmarks + PnP head pose (no GMR download)."
                        ),
                    },
                ),
                "glr_preset": (
                    ["vit_large", "edge_xxs"],
                    {
                        "default": "vit_large",
                        "tooltip": "GLR landmark preset: vit_large (~1.59 GB, best accuracy) or edge_xxs (~33 MB, fast).",
                    },
                ),
                "detector_mode": (
                    [
                        "tracker_iterative",
                        "tracker_sliding_window",
                        "per_frame_iterative",
                        "per_frame_sliding_window",
                    ],
                    {
                        "default": "tracker_iterative",
                        "tooltip": "Face detection & video tracking mode.",
                    },
                ),
                "accelerator": (
                    ["auto", "cpu", "gpu"],
                    {
                        "default": "auto",
                        "tooltip": "LiteRT accelerator for GLR/GMR (auto tries GPU then falls back to CPU XNNPACK).",
                    },
                ),
                "cpu_threads": (
                    "INT",
                    {
                        "default": 4,
                        "min": 0,
                        "max": 64,
                        "tooltip": "CPU threads for LiteRT models.",
                    },
                ),
                "frame_stride": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 1000,
                        "tooltip": "Process every Nth frame (1 = all).",
                    },
                ),
                "max_frames": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 1000000,
                        "tooltip": "Maximum processed frames after stride (0 = all).",
                    },
                ),
                "fitter_steps": (
                    "INT",
                    {
                        "default": 500,
                        "min": 20,
                        "max": 4000,
                        "step": 50,
                        "tooltip": "Calibration & temporal chunk optimization steps (used only when pipeline_mode=glr_gmr_fitter).",
                    },
                ),
                "openxr_postprocess": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Apply GNM's stateful SelectiveSmoothing, Tongue, and EyeWink OpenXR postprocessors.",
                    },
                ),
                "smoothing_alpha": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.05,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Optional EMA smoothing on reported yaw/pitch/roll (1.0 = raw).",
                    },
                ),
                "fill_missing": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Hold last detected pose on undetected frames.",
                    },
                ),
                "draw_overlay": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Draw 3D landmarks, pose axes, yaw/pitch/roll, and OpenXR blendshape bars.",
                    },
                ),
                "include_landmarks": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Include all 729 normalized landmarks in pose_json.",
                    },
                ),
                "timestamp_fps": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1000.0,
                        "step": 0.01,
                        "tooltip": "FPS for timestamps in IMAGE batch mode (0 = unknown).",
                    },
                ),
                "keep_models_loaded": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Keep GNM models cached in RAM between queue runs.",
                    },
                ),
            },
            "optional": {
                "images": (
                    "IMAGE",
                    {"tooltip": "Video frames / image batch. Ignored when video_path is set."},
                ),
                "video_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Path to video file (takes precedence over images).",
                    },
                ),
                "glb_save_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional: save an animated Blender-ready GLB. Empty = off.",
                    },
                ),
                "glb_mode": (
                    ["gnm_head_openxr", "gnm_head_pca", "gnm_landmarks_rig"],
                    {
                        "default": "gnm_head_openxr",
                        "tooltip": "Exported GLB rig/mesh representation.",
                    },
                ),
                "glb_fps": (
                    "FLOAT",
                    {
                        "default": 24.0,
                        "min": 1.0,
                        "max": 240.0,
                        "step": 1.0,
                        "tooltip": "Fallback animation FPS for GLB export.",
                    },
                ),
                "glb_every_n_frames": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 1000,
                        "tooltip": "GLB keyframe stride over detected frames.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING", "FLOAT", "INT", "GNM_FIT")
    RETURN_NAMES = (
        "pose_overlay",
        "pose_json",
        "pose_csv",
        "blendshapes_csv",
        "detection_ratio",
        "frames_processed",
        "gnm_fit",
    )
    FUNCTION = "run_mocap"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def run_mocap(
        self,
        pipeline_mode="glr_gmr",
        glr_preset="vit_large",
        detector_mode="tracker_iterative",
        accelerator="auto",
        cpu_threads=4,
        frame_stride=1,
        max_frames=0,
        fitter_steps=500,
        openxr_postprocess=True,
        smoothing_alpha=1.0,
        fill_missing=True,
        draw_overlay=True,
        include_landmarks=False,
        timestamp_fps=0.0,
        keep_models_loaded=True,
        images=None,
        video_path="",
        glb_save_path="",
        glb_mode="gnm_head_openxr",
        glb_fps=24.0,
        glb_every_n_frames=1,
    ):
        t_start = time.perf_counter()
        rt.require_gnm()
        need_gmr = pipeline_mode in ("glr_gmr", "glr_gmr_fitter")

        loader = CRT_GNMModelLoader()
        (bundle,) = loader.load_models(
            glr_preset=glr_preset,
            load_gmr=need_gmr,
            gmr_signature="inference_with_camera_to_image",
            load_shape_model=True,
            load_openxr_mapper=need_gmr,
            accelerator=accelerator,
            cpu_threads=cpu_threads,
            source="HTTP",
            keep_models_loaded=keep_models_loaded,
        )

        try:
            frames_rgb, frame_indices, timestamps, src_kind, src_path, img_size, fps = (
                rt.load_source_frames(
                    images,
                    video_path,
                    frame_stride=frame_stride,
                    max_frames=max_frames,
                    timestamp_fps=timestamp_fps,
                )
            )
            lm_data = rt.run_glr_landmarks(
                bundle,
                frames_rgb,
                frame_indices,
                timestamps,
                source_kind=src_kind,
                source_path=src_path,
                image_size=img_size,
                fps=fps,
                detector_mode=detector_mode,
                refinement_steps=1,
                progress_cb=_make_comfy_progress_cb(),
            )

            if pipeline_mode == "glr_only":
                fit = rt.build_glr_only_fit(bundle, lm_data)
            else:
                gmr_fit = rt.run_gmr_predict(
                    bundle,
                    lm_data,
                    use_camera_intrinsics=True,
                    fov_deg=0.0,
                )
                if pipeline_mode == "glr_gmr_fitter":
                    fit = rt.run_jax_fitter(
                        bundle,
                        lm_data,
                        initial_fit=gmr_fit,
                        scenario_name="video" if len(frames_rgb) > 1 else "single_image",
                        calibration_steps=fitter_steps,
                        temporal_steps=fitter_steps,
                    )
                else:
                    fit = gmr_fit

                # Map 383-d PCA expression + eye rotations -> 68 OpenXR blendshapes
                mapper = bundle.ensure_openxr_mapper()
                oxr = mapper.map_expression(
                    fit.expression,
                    left_eye_rotation=fit.rotations[:, 2, :],
                    right_eye_rotation=fit.rotations[:, 3, :],
                )
                oxr, blink_cal = rt.enhance_openxr_blinks_from_glr(
                    oxr, list(mapper.output_names), fit, bundle
                )
                if openxr_postprocess:
                    oxr = rt.apply_openxr_postprocessors(oxr, valid_mask=fit.detected)
                new_meta = dict(fit.extra_meta or {})
                new_meta["glr_blink_calibrated"] = bool(blink_cal)
                fit = dataclasses.replace(
                    fit,
                    openxr_blendshapes=oxr,
                    openxr_names=mapper.output_names,
                    openxr_postprocessed=bool(openxr_postprocess),
                    extra_meta=new_meta,
                )

            overlay, pose_json, pose_csv, bs_csv, ratio, total = (
                rt.build_pose_and_comparison_outputs(
                    fit,
                    smoothing_alpha=smoothing_alpha,
                    fill_missing=fill_missing,
                    draw_overlay=draw_overlay,
                    draw_blendshape_bars=(pipeline_mode != "glr_only"),
                    include_landmarks=include_landmarks,
                )
            )

            if (glb_save_path or "").strip():
                try:
                    eff_mode = (
                        "gnm_landmarks_rig"
                        if (pipeline_mode == "glr_only" and glb_mode == "gnm_head_openxr")
                        else glb_mode
                    )
                    written = rt.export_gnm_glb(
                        fit,
                        glb_save_path,
                        glb_mode=eff_mode,
                        fps_fallback=glb_fps,
                        every_n_frames=glb_every_n_frames,
                        bundle=bundle,
                    )
                    print(
                        f"[{rt.TAG}] GLB ({eff_mode}) saved to {written} "
                        f"({written.stat().st_size / 1024:.1f} KiB)"
                    )
                except Exception as exc:
                    print(f"[{rt.TAG}] GLB export failed (pose outputs unaffected): {exc}")

            total_elapsed = time.perf_counter() - t_start
            print(
                f"[{rt.TAG}] All-in-one ({pipeline_mode}/{glr_preset}) done: "
                f"{total} frames, detected={ratio:.1%}, total={total_elapsed:.2f}s"
            )
            return (overlay, pose_json, pose_csv, bs_csv, ratio, total, fit)
        finally:
            if not keep_models_loaded:
                rt.release_gnm_cache()


NODE_CLASS_MAPPINGS = {
    "CRT_GNMModelLoader": CRT_GNMModelLoader,
    "CRT_GNMLandmarks": CRT_GNMLandmarks,
    "CRT_GNMMeshPredict": CRT_GNMMeshPredict,
    "CRT_GNMVideoFitter": CRT_GNMVideoFitter,
    "CRT_GNMOpenXRBlendshapes": CRT_GNMOpenXRBlendshapes,
    "CRT_GNMExportAndPose": CRT_GNMExportAndPose,
    "CRT_GNMFaceMocap": CRT_GNMFaceMocap,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CRT_GNMModelLoader": "GNM Model Loader (CRT)",
    "CRT_GNMLandmarks": "GNM Landmarks (GLR) (CRT)",
    "CRT_GNMMeshPredict": "GNM 3D Mesh Predict (GMR) (CRT)",
    "CRT_GNMVideoFitter": "GNM 3D Fitter (JAX) (CRT)",
    "CRT_GNMOpenXRBlendshapes": "GNM OpenXR Blendshapes (CRT)",
    "CRT_GNMExportAndPose": "GNM Export & Pose (CRT)",
    "CRT_GNMFaceMocap": "GNM Face Mocap (All-in-One) (CRT)",
}
