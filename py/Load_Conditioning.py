"""Load Conditioning (CRT): loads a conditioning .safetensors saved by Save Conditioning Batch (CRT)."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from comfy.nested_tensor import NestedTensor

METADATA_KEY = "conditioning"


def file_has_conditioning(path):
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
            if not metadata or METADATA_KEY not in metadata:
                return False
            meta = json.loads(metadata[METADATA_KEY])
            return meta.get("format") == "conditioning" and isinstance(meta.get("entries"), list)
    except Exception:
        return False


def _decode_value(encoded, get_tensor):
    if not isinstance(encoded, dict):
        raise ValueError("invalid encoded conditioning value")
    kind = encoded.get("t")
    if kind == "tensor":
        return get_tensor(encoded["k"]).contiguous().clone()
    if kind == "nested_tensor":
        return NestedTensor([_decode_value(item, get_tensor) for item in encoded["items"]])
    if kind == "list":
        return [_decode_value(item, get_tensor) for item in encoded["items"]]
    if kind == "tuple":
        return tuple(_decode_value(item, get_tensor) for item in encoded["items"])
    if kind == "dict":
        return {key: _decode_value(value, get_tensor) for key, value in encoded["items"].items()}
    if kind == "none":
        return None
    return encoded.get("v")


def decode_conditioning(file_handle):
    metadata = file_handle.metadata()
    if not metadata or METADATA_KEY not in metadata:
        raise ValueError("missing 'conditioning' metadata")
    meta = json.loads(metadata[METADATA_KEY])
    entries = []
    for entry in meta.get("entries", []):
        cond = _decode_value(entry["cond"], file_handle.get_tensor)
        cond_dict = _decode_value(entry.get("dict", {"t": "none"}), file_handle.get_tensor)
        if not isinstance(cond_dict, dict):
            cond_dict = {}
        entries.append([cond, cond_dict])
    return entries


class LoadConditioning:
    def __init__(self):
        self.cache = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder_path": ("STRING", {"default": "", "tooltip": "Folder with conditioning .safetensors files saved by 'Save Conditioning Batch (CRT)'."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True, "tooltip": "Selects the file by seed % total_files."}),
                "crawl_subfolders": ("BOOLEAN", {"default": False, "tooltip": "Also scan subfolders for conditioning .safetensors files."}),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "STRING", "INT", "STRING")
    RETURN_NAMES = ("conditioning", "file_name", "total_files", "status")
    FUNCTION = "load_conditioning"
    CATEGORY = "CRT/Load"
    DESCRIPTION = (
        "Loads one single-caption conditioning .safetensors file saved by 'Save Conditioning Batch (CRT)', "
        "selected by seed % total_files. Unlike 'Load Latents Conditioning (CRT)', it reads conditioning-only "
        "files written with the 'conditioning' metadata key (no latent)."
    )

    def load_conditioning(self, folder_path, seed, crawl_subfolders):
        raw_folder = str(folder_path or "").strip().strip('"')
        if not raw_folder:
            return ([], "Error: Folder path is empty", 0, "Error: folder path is empty")
        folder = Path(raw_folder)
        if not folder.is_dir():
            print(f"[ERROR] Error: Folder '{folder}' not found.")
            return ([], "Error: Folder not found", 0, f"Error: folder not found: {folder}")

        cache_key = str(folder.resolve()) + ("_sub" if crawl_subfolders else "")
        current_mtime = folder.stat().st_mtime
        if cache_key not in self.cache or self.cache[cache_key]["mtime"] != current_mtime:
            print(f"[INFO] Folder changed or not cached. Scanning '{folder}'...")
            try:
                path_iterator = folder.rglob("*.safetensors") if crawl_subfolders else folder.glob("*.safetensors")
                files = sorted([p for p in path_iterator if p.is_file() and file_has_conditioning(p)], key=lambda p: p.name.lower())
                self.cache[cache_key] = {"files": files, "mtime": current_mtime}
                print(f"[OK] Cached {len(files)} conditioning files from '{folder}'")
            except Exception as exc:
                self.cache.pop(cache_key, None)
                print(f"[ERROR] Error accessing folder '{folder}': {exc}")
                return ([], "Error: Folder access failed", 0, "Error: folder access failed")

        files = self.cache[cache_key]["files"]
        num_files = len(files)
        if num_files == 0:
            print(f"[ERROR] Warning: No conditioning files (Save Conditioning Batch (CRT) format) found in '{folder}'.")
            return ([], "No files found", 0, "No conditioning files found")

        selected_index = int(seed) % num_files
        selected_file = files[selected_index]
        try:
            with safe_open(str(selected_file), framework="pt", device="cpu") as handle:
                conditioning = decode_conditioning(handle)
        except FileNotFoundError:
            self.cache.pop(cache_key, None)
            print(f"[ERROR] Cached file '{selected_file}' is missing; cache cleared.")
            return ([], "Error: File not found", num_files, "Error: cached file not found")
        except Exception as exc:
            print(f"[ERROR] Error loading conditioning file '{selected_file}': {exc}")
            return ([], "Error: Failed to load", num_files, f"Error: failed to load: {exc}")

        shapes = [tuple(entry[0].shape) if torch.is_tensor(entry[0]) else type(entry[0]).__name__ for entry in conditioning]
        print(f"[OK] Seed {seed} -> File {selected_index + 1}/{num_files}: '{selected_file.name}' | cond={shapes}")
        return (conditioning, selected_file.stem, num_files, f"{selected_file.name} ({selected_index + 1}/{num_files})")


NODE_CLASS_MAPPINGS = {"LoadConditioning": LoadConditioning}
NODE_DISPLAY_NAME_MAPPINGS = {"LoadConditioning": "Load Conditioning (CRT)"}
