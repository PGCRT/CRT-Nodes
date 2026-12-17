"""Save Conditioning Batch (CRT): saves one .safetensors per caption, splitting conditioning batches along the batch dimension."""

import json
import logging
import os
import secrets

import torch
from safetensors.torch import save_file

from comfy.nested_tensor import NestedTensor
from comfy_api.latest import io

_METADATA_KEY = "conditioning"
_METADATA_VERSION = 1


def _first(value, default=None):
    if isinstance(value, (list, tuple)):
        return value[0] if value else default
    return default if value is None else value


def _is_single_conditioning(value):
    return (
        isinstance(value, (list, tuple))
        and len(value) > 0
        and all(isinstance(entry, (list, tuple)) and len(entry) >= 2 and isinstance(entry[1], dict) for entry in value)
    )


def _conditioning_list(value):
    if value is None:
        return []
    if _is_single_conditioning(value):
        return [value]
    if isinstance(value, (list, tuple)):
        return [item for item in value if item is not None]
    raise ValueError(f"Save Conditioning Batch (CRT): unsupported conditioning input type {type(value).__name__}")


def _iter_caption_conditionings(conditioning):
    """Yield one single-caption conditioning per caption from the conditioning batches, in order."""
    for batch in _conditioning_list(conditioning):
        if not batch:
            continue
        first = batch[0]
        first_tensor = first[0] if isinstance(first, (list, tuple)) and len(first) > 0 else None
        batch_size = int(first_tensor.shape[0]) if torch.is_tensor(first_tensor) and first_tensor.ndim > 0 else 1
        if batch_size <= 1:
            yield batch
            continue
        for index in range(batch_size):
            sliced = []
            for entry in batch:
                if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                    continue
                cond_tensor, cond_dict = entry[0], entry[1]
                row = cond_tensor
                if torch.is_tensor(row) and row.ndim >= 1 and row.shape[0] == batch_size:
                    row = row[index:index + 1]
                mask = cond_dict.get("attention_mask") if isinstance(cond_dict, dict) else None
                row_mask = None
                trim_length = None
                if torch.is_tensor(mask) and mask.ndim == 2 and mask.shape[0] == batch_size:
                    row_mask = mask[index:index + 1]
                    nonzero = row_mask[0].nonzero()
                    if nonzero.numel() > 0:
                        trim_length = int(nonzero[-1].item()) + 1
                if trim_length is not None and torch.is_tensor(row) and row.ndim >= 2 and trim_length < row.shape[1]:
                    row = row[:, :trim_length]
                if torch.is_tensor(row) and (row is not cond_tensor or (torch.is_tensor(cond_tensor) and row.shape != cond_tensor.shape)):
                    row = row.contiguous().clone()
                new_dict = {}
                if isinstance(cond_dict, dict):
                    for key, value in cond_dict.items():
                        if key == "attention_mask" and row_mask is not None:
                            if trim_length is not None and trim_length < row_mask.shape[1]:
                                row_mask = row_mask[:, :trim_length]
                            new_dict[key] = row_mask.contiguous().clone()
                        elif torch.is_tensor(value) and value.ndim >= 1 and value.shape[0] == batch_size:
                            new_dict[key] = value[index:index + 1].contiguous().clone()
                        else:
                            new_dict[key] = value
                else:
                    new_dict = cond_dict
                sliced.append([row, new_dict])
            if sliced:
                yield sliced


def _encode_conditioning(conditioning):
    tensors = {}
    seen = {}

    def add_tensor(base_key, tensor):
        key = base_key
        suffix = 1
        while key in tensors:
            suffix += 1
            key = f"{base_key}_{suffix}"
        if id(tensor) in seen:
            tensors[key] = tensors[seen[id(tensor)]].clone()
        else:
            stored = tensor.detach().cpu()
            if not stored.is_contiguous():
                stored = stored.contiguous()
            tensors[key] = stored
            seen[id(tensor)] = key
        return key

    def encode(value, key):
        if isinstance(value, torch.Tensor):
            return {"t": "tensor", "k": add_tensor(key, value)}
        if isinstance(value, NestedTensor):
            return {"t": "nested_tensor", "items": [encode(t, f"{key}_n{i}") for i, t in enumerate(value.tensors)]}
        if isinstance(value, bool):
            return {"t": "bool", "v": value}
        if isinstance(value, int):
            return {"t": "int", "v": value}
        if isinstance(value, float):
            return {"t": "float", "v": value}
        if isinstance(value, str):
            return {"t": "str", "v": value}
        if value is None:
            return {"t": "none"}
        if isinstance(value, (list, tuple)):
            items = []
            for i, item in enumerate(value):
                encoded = encode(item, f"{key}_{i}")
                if encoded is None:
                    return None
                items.append(encoded)
            return {"t": "tuple" if isinstance(value, tuple) else "list", "items": items}
        if isinstance(value, dict):
            items = {}
            for k, v in value.items():
                if not isinstance(k, str):
                    continue
                encoded = encode(v, f"{key}_{k}")
                if encoded is not None:
                    items[k] = encoded
            return {"t": "dict", "items": items}
        logging.warning("[Save Conditioning Batch] Skipping non-serializable conditioning value %s (%s)", key, type(value).__name__)
        return None

    entries = []
    for index, entry in enumerate(conditioning):
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            raise ValueError(f"Save Conditioning Batch (CRT): invalid conditioning entry #{index} ({type(entry).__name__})")
        cond_meta = encode(entry[0], f"cond_{index}")
        if cond_meta is None:
            raise ValueError(f"Save Conditioning Batch (CRT): conditioning entry #{index} has an unsupported tensor type ({type(entry[0]).__name__})")
        dict_meta = encode(entry[1], f"cond_{index}_meta")
        entries.append({"cond": cond_meta, "dict": dict_meta if dict_meta is not None else {"t": "none"}})
    return tensors, {"format": "conditioning", "version": _METADATA_VERSION, "entries": entries}


def _save_conditioning_file(conditioning, folder_path, subfolder_name, filename, suffix, overwrite):
    subfolder_clean = subfolder_name.strip().lstrip("/\\")
    full_folder_path = os.path.join(folder_path, subfolder_clean) if subfolder_clean else folder_path
    if full_folder_path and not os.path.exists(full_folder_path):
        os.makedirs(full_folder_path, exist_ok=True)

    filename_clean = filename.strip()
    if filename_clean.lower().endswith(".safetensors"):
        filename_clean = filename_clean[:-len(".safetensors")]
    if not filename_clean:
        filename_clean = f"conditioning_{secrets.token_hex(16)}"
        logging.info("[Save Conditioning Batch] No filename given, using auto-generated name: %s", filename_clean)

    filename_stem = f"{filename_clean}{suffix.strip()}"
    full_path = os.path.join(full_folder_path, f"{filename_stem}.safetensors")
    if not overwrite and os.path.exists(full_path):
        counter = 1
        while os.path.exists(full_path):
            full_path = os.path.join(full_folder_path, f"{filename_stem}_{counter:03d}.safetensors")
            counter += 1

    try:
        tensors, meta = _encode_conditioning(conditioning)
        save_file(tensors, full_path, metadata={_METADATA_KEY: json.dumps(meta)})
        logging.info("[OK] Saved conditioning to: %s", full_path)
    except Exception as exc:
        logging.error("[Save Conditioning Batch] Error saving conditioning to %s: %s", full_path, exc)


class SaveConditioningBatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SaveConditioningBatch",
            display_name="Save Conditioning Batch (CRT)",
            category="CRT/Save",
            description="Saves one .safetensors per caption, with the same folder, subfolder, filename, suffix and overwrite behavior as 'Save Text With Path (CRT)'. Conditioning batches (e.g. from CLIP Text Encode Batch (CRT)) are split along the batch dimension in caption order; padding marked by attention_mask is trimmed, so each file holds that caption's conditioning. Each caption is paired with folder_path and filename.",
            is_output_node=True,
            is_input_list=True,
            inputs=[
                io.Conditioning.Input("conditioning", tooltip="Conditioning to save. Batches are split into one conditioning per caption (batch items in order); each caption is written to its own .safetensors file paired with folder_path and filename."),
                io.String.Input("folder_path", default="", tooltip="Base folder path to save the .safetensors files"),
                io.String.Input("subfolder_name", default="", tooltip="Subfolder name within the base folder"),
                io.String.Input("filename", default="output", tooltip="File name for the .safetensors file (without extension). Pairs with the caption at the same index when a list is connected."),
                io.String.Input("suffix", default="", tooltip="Optional suffix appended to filename."),
                io.Boolean.Input("overwrite", default=True, tooltip="If enabled, existing files will be overwritten. If disabled, a numbered suffix like _001 is added."),
            ],
            outputs=[],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("NaN")

    @classmethod
    def execute(cls, conditioning, folder_path="", subfolder_name="", filename="output", suffix="", overwrite=True):
        filenames = filename if isinstance(filename, list) else [filename]
        folders = folder_path if isinstance(folder_path, list) else [folder_path]
        subfolder_value = str(_first(subfolder_name, "") or "")
        suffix_value = str(_first(suffix, "") or "")
        overwrite_value = bool(_first(overwrite, True))
        saved = 0
        for index, item in enumerate(_iter_caption_conditionings(conditioning)):
            if index < len(filenames):
                name = filenames[index]
            elif filenames:
                name = f"{str(filenames[-1]).strip()}_{index:03d}"
            else:
                name = ""
            folder_value = folders[index] if index < len(folders) else (folders[-1] if folders else "")
            _save_conditioning_file(item, str(folder_value or ""), subfolder_value, str(name or ""), suffix_value, overwrite_value)
            saved += 1
        if saved:
            logging.info("[Save Conditioning Batch] Saved %d caption conditioning file(s)", saved)
        return io.NodeOutput()


NODE_CLASS_MAPPINGS = {"SaveConditioningBatch": SaveConditioningBatch}
NODE_DISPLAY_NAME_MAPPINGS = {"SaveConditioningBatch": "Save Conditioning Batch (CRT)"}
