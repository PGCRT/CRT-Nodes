import logging
import math
import threading
import weakref

import comfy.utils
import node_helpers
from comfy_api.latest import io
from nodes import EmptyLatentImage


# Module-level single-entry cache. Kept outside the node class because the V3
# node API wraps/locks node classes and forbids writing class attributes.
_CACHE_LOCK = threading.Lock()
_CACHE = {
    "vae_ref": None,
    "resolution_key": None,
    "images": None,
    "ref_latents": None,
}


def _clear_cache():
    with _CACHE_LOCK:
        _CACHE["vae_ref"] = None
        _CACHE["resolution_key"] = None
        _CACHE["images"] = None
        _CACHE["ref_latents"] = None


def _sorted_image_names(images):
    return sorted(images or {}, key=lambda name: int(name.removeprefix("image")))


def _make_ref(obj):
    try:
        return weakref.ref(obj)
    except TypeError:
        return None


def _image_snapshot(images):
    snapshot = []
    for name in _sorted_image_names(images):
        image = images[name]
        if image is None:
            continue
        try:
            version = image._version
        except Exception:
            version = None
        snapshot.append((
            name,
            _make_ref(image),
            id(image),
            tuple(image.shape),
            str(image.dtype),
            version,
        ))
    return tuple(snapshot)


def _resolution_key(resolution):
    return (resolution.get("resolution"), resolution.get("megapixels"))


def _cache_matches(vae, images, resolution):
    vae_ref = _CACHE["vae_ref"]
    if vae_ref is None or vae_ref() is not vae:
        return False
    if _CACHE["resolution_key"] != _resolution_key(resolution):
        return False
    cached = _CACHE["images"]
    if cached is None:
        return False
    current = _image_snapshot(images)
    if len(current) != len(cached):
        return False
    for cur, old in zip(current, cached):
        (c_name, c_ref, c_id, c_shape, c_dtype, c_ver) = cur
        (o_name, o_ref, o_id, o_shape, o_dtype, o_ver) = old
        if c_name != o_name or c_shape != o_shape or c_dtype != o_dtype or c_ver != o_ver:
            return False
        if c_ref is not None and o_ref is not None:
            if c_ref() is not o_ref():
                return False
        elif c_id != o_id:
            return False
    return True


def _get_cached(vae, images, resolution):
    with _CACHE_LOCK:
        if _CACHE["ref_latents"] is None:
            return None
        if not _cache_matches(vae, images, resolution):
            return None
        return list(_CACHE["ref_latents"])


def _set_cached(vae, images, resolution, ref_latents):
    with _CACHE_LOCK:
        _CACHE["vae_ref"] = _make_ref(vae)
        _CACHE["resolution_key"] = _resolution_key(resolution)
        _CACHE["images"] = _image_snapshot(images)
        _CACHE["ref_latents"] = list(ref_latents)


class CRTReferenceMultiLatentCached(io.ComfyNode):
    """Set Reference Multi Latent with single-entry caching of the VAE encode.

    Identical to comfy-core's ReferenceMultiLatent, but the expensive VAE encoding
    of the reference images is cached from the previous run. When the VAE, images
    and resolution are identical to the previous run, the cached reference latents
    are reused directly and only the (cheap) conditioning attachment is redone, so
    changing the prompt text does not re-encode the reference image.
    Only the most recent run is cached.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CRTReferenceMultiLatentCached",
            display_name="Set Reference Multi Latent Cached (CRT)",
            category="CRT/Conditioning",
            description=(
                "Drop-in replacement for Set Reference Multi Latent with caching: "
                "reuses the VAE-encoded reference latents from the previous run when "
                "the VAE, reference images and resolution are identical, even if the "
                "conditioning/prompt changed. Only the previous run is cached."
            ),
            inputs=[
                io.Conditioning.Input("positive"),
                io.Conditioning.Input("negative", optional=True),
                io.Vae.Input("vae", optional=True, tooltip="Reference images are ignored when no VAE is connected."),
                io.DynamicCombo.Input("resolution", options=[
                    io.DynamicCombo.Option("keep resolution", []),
                    io.DynamicCombo.Option("resize", [
                        io.Float.Input("megapixels", default=1.0, min=0.01, max=16.0, step=0.01,
                                       tooltip="Target size of each reference image, preserving aspect ratio. 1.0 is about 1024 x 1024 pixels."),
                    ]),
                ]),
                io.Autogrow.Input("images", template=io.Autogrow.TemplatePrefix(
                    io.Image.Input("image", optional=True), prefix="image", min=1, max=100,
                ), optional=True),
                io.Boolean.Input(
                    "use_cache",
                    default=True,
                    label_on="Reuse previous run",
                    label_off="Disabled",
                    tooltip=(
                        "Reuse the reference image latents encoded on the previous run when "
                        "the VAE, reference images and resolution are identical. Only the "
                        "previous run is cached."
                    ),
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Conditioning.Output(display_name="negative", tooltip="Returns the positive output when negative conditioning is not connected."),
                io.Latent.Output(display_name="empty_latent", tooltip="First reference latent multiplied by 0.0, or a square empty latent at the selected resolution."),
            ],
        )

    @classmethod
    def execute(cls, positive, resolution: io.DynamicCombo.Type, negative=None, vae=None, images: io.Autogrow.Type = None, use_cache=True) -> io.NodeOutput:
        ref_latents = None

        if use_cache and vae is not None:
            ref_latents = _get_cached(vae, images, resolution)
            if ref_latents is not None:
                logging.info("[CRT] ReferenceMultiLatentCached: cache HIT (reusing previous reference latents)")
            else:
                logging.info("[CRT] ReferenceMultiLatentCached: cache MISS (encoding reference images)")
        elif not use_cache:
            _clear_cache()

        if ref_latents is None:
            ref_latents = []
            if vae is not None:
                for name in _sorted_image_names(images):
                    image = images[name]
                    if image is None:
                        continue
                    if resolution["resolution"] == "resize":
                        height, width = image.shape[1:3]
                        scale = math.sqrt(resolution["megapixels"] * 1024 * 1024 / (width * height))
                        width = max(1, round(width * scale))
                        height = max(1, round(height * scale))
                        image = comfy.utils.common_upscale(image.movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1)
                    ref_latents.append(vae.encode(image))

            if use_cache and vae is not None:
                _set_cached(vae, images, resolution, ref_latents)
            else:
                _clear_cache()

        if vae is None:
            # A run without a VAE encodes nothing; do not leave an older run cached.
            _clear_cache()

        if ref_latents:
            positive = node_helpers.conditioning_set_values(positive, {"reference_latents": list(ref_latents)}, append=True)
            if negative is not None:
                negative = node_helpers.conditioning_set_values(negative, {"reference_latents": list(ref_latents)}, append=True)
            empty_latent = {"samples": ref_latents[0] * 0.0}
        else:
            size = 1024
            if resolution["resolution"] == "resize":
                size = round(math.sqrt(resolution["megapixels"] * 1024 * 1024))
            empty_latent = EmptyLatentImage().generate(size, size)[0]
        return io.NodeOutput(positive, negative if negative is not None else positive, empty_latent)
