import threading
import weakref

import comfy.model_management


class CRTCLIPTextEncode:
    # Single-entry cache: only the most recent encode result is kept.
    _cache_lock = threading.Lock()
    _cached_clip_ref = None
    _cached_patcher_ref = None
    _cached_text = None
    _cached_conditioning = None

    @classmethod
    def _clear_cache(cls):
        cls._cached_clip_ref = None
        cls._cached_patcher_ref = None
        cls._cached_text = None
        cls._cached_conditioning = None

    @classmethod
    def _get_cached(cls, clip, text):
        with cls._cache_lock:
            if cls._cached_conditioning is None or cls._cached_text != text:
                return None
            cached_clip = cls._cached_clip_ref() if cls._cached_clip_ref is not None else None
            cached_patcher = (
                cls._cached_patcher_ref() if cls._cached_patcher_ref is not None else None
            )
            if cached_clip is not clip or cached_patcher is not getattr(clip, "patcher", None):
                return None
            return cls._cached_conditioning

    @classmethod
    def _set_cached(cls, clip, text, conditioning):
        with cls._cache_lock:
            cls._cached_clip_ref = weakref.ref(clip)
            patcher = getattr(clip, "patcher", None)
            cls._cached_patcher_ref = weakref.ref(patcher) if patcher is not None else None
            cls._cached_text = text
            cls._cached_conditioning = conditioning

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": (
                    "STRING",
                    {
                        "multiline": True,
                        "dynamicPrompts": True,
                        "tooltip": "The text to be encoded.",
                    },
                ),
                "clip": (
                    "CLIP",
                    {"tooltip": "The CLIP model used for encoding the text."},
                ),
                "keep_clip_loaded": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Keep CLIP in VRAM after encoding. Disable to offload "
                            "CLIP before main model inference."
                        ),
                    },
                ),
                "use_cache": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "label": "Reuse previous run if text is identical",
                        "tooltip": (
                            "Reuse the conditioning computed on the previous run when "
                            "the text (and CLIP) are identical, skipping the encode. "
                            "Only the previous run is cached."
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    OUTPUT_TOOLTIPS = (
        "Conditioning containing the embedded text used to guide the diffusion model.",
    )
    FUNCTION = "encode"
    CATEGORY = "CRT/Conditioning"
    DESCRIPTION = (
        "Encodes a text prompt like the native CLIP Text Encode node, with an "
        "option to offload CLIP after conditioning is generated and an option "
        "to reuse the previous run's conditioning when the text is unchanged."
    )

    def encode(self, clip, text, keep_clip_loaded, use_cache=True):
        if clip is None:
            raise RuntimeError(
                "ERROR: clip input is invalid: None\n\n"
                "If the clip is from a checkpoint loader node, your checkpoint "
                "does not contain a valid clip or text encoder model."
            )

        conditioning = None
        if use_cache:
            conditioning = self._get_cached(clip, text)
        else:
            # Caching disabled: forget the previous run so stale text can never be reused.
            self.__class__._clear_cache()

        if conditioning is None:
            tokens = clip.tokenize(text)
            conditioning = clip.encode_from_tokens_scheduled(tokens)
            if use_cache:
                self.__class__._set_cached(clip, text, conditioning)

        if not keep_clip_loaded:
            comfy.model_management.unload_model_and_clones(clip.patcher)

        return (conditioning,)


NODE_CLASS_MAPPINGS = {"CRTCLIPTextEncode": CRTCLIPTextEncode}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CRTCLIPTextEncode": "CLIP Text Encode + Unload (CRT)"
}
