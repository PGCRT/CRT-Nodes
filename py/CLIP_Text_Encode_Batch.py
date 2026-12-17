"""CLIP Text Encode Batch (CRT): encodes a batch of captions into batches of conditioning."""

import logging
import time

import torch

import comfy.model_management
import comfy.utils
from comfy_api.latest import io


def _first(value, default=None):
    if isinstance(value, (list, tuple)):
        return value[0] if value else default
    return default if value is None else value


def _normalize_captions(value):
    texts = []
    if value is None:
        return texts
    items = value if isinstance(value, (list, tuple)) else [value]
    for item in items:
        if isinstance(item, (list, tuple)):
            texts.extend(_normalize_captions(item))
        elif isinstance(item, str):
            texts.extend(line.strip() for line in item.splitlines() if line.strip())
        elif item is not None:
            text = str(item).strip()
            if text:
                texts.append(text)
    return texts


def _pad_token_id(clip, key):
    tokenizer = clip.tokenizer
    inner = getattr(tokenizer, getattr(tokenizer, "clip", key), None) or getattr(tokenizer, key, None)
    pad = getattr(inner, "pad_token", None)
    return int(pad) if pad is not None else 0


def _encode_batch(clip, texts):
    token_key = None
    sequences = []
    for text in texts:
        tokens = clip.tokenize(text)
        key = next(iter(tokens))
        token_key = key
        seqs = tokens[key]
        if len(seqs) != 1:
            raise ValueError("CLIP Text Encode Batch (CRT) expected one token sequence per caption")
        sequences.append(list(seqs[0]))

    pad_id = _pad_token_id(clip, token_key)
    length = max(len(seq) for seq in sequences)
    padded_pairs = [seq + [(pad_id, 1.0)] * (length - len(seq)) for seq in sequences]
    padded_ids = [[int(token) for token, _ in seq] for seq in padded_pairs]
    tokens = {token_key: padded_pairs}

    # ClipTokenWeightEncoder.encode_token_weights joins its sections along the sequence
    # dimension, so run the text model directly to get a real [batch, seq, dim] tensor.
    cond_stage = clip.cond_stage_model
    cond_stage.reset_clip_options()
    if clip.layer_idx is not None:
        cond_stage.set_clip_options({"layer": clip.layer_idx})
    clip.load_model(tokens)
    device = clip.patcher.load_device
    cond_stage.set_clip_options({"execution_device": device})
    with comfy.model_management.cuda_device_context(device):
        output = getattr(cond_stage, cond_stage.clip)(padded_ids)

    cond, pooled = output[0], output[1]
    extra = output[2] if len(output) > 2 else {}
    if cond.ndim == 4:
        # Ideogram 4 stacks its 13 hidden-state taps as [batch, taps, seq, hidden].
        batch, taps, seq, hidden = cond.shape
        cond = cond.permute(0, 2, 3, 1).reshape(batch, seq, hidden * taps)
    intermediate = comfy.model_management.intermediate_device()
    cond = cond.to(device=intermediate)

    pooled_dict = {"pooled_output": pooled.to(device=intermediate) if torch.is_tensor(pooled) else pooled}
    for key, value in extra.items():
        if key == "attention_mask" and torch.is_tensor(value):
            pooled_dict[key] = value.to(device=intermediate)
        else:
            pooled_dict[key] = value
    if "attention_mask" not in pooled_dict and any(len(seq) < length for seq in sequences):
        mask = torch.zeros((len(texts), length), dtype=torch.long, device=intermediate)
        for index, seq in enumerate(sequences):
            mask[index, :len(seq)] = 1
        pooled_dict["attention_mask"] = mask
    return [[cond, pooled_dict]]


class BatchConditioning(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BatchConditioning",
            display_name="CLIP Text Encode Batch (CRT)",
            category="CRT/Conditioning",
            description="Encodes a batch of captions from 'Ideogram 4.6 Magic Prompt (Batch)' into batches of conditioning, in the same order. Each output batch is encoded in one padded forward pass; padding is masked with attention_mask so every caption keeps the conditioning it would get on its own.",
            is_input_list=True,
            inputs=[
                io.Clip.Input("clip", tooltip="Ideogram 4.6 text encoder (Qwen3-VL-8B, type ideogram4) without the magic prompt LoRA. Encode the captions with the base text encoder."),
                io.String.Input("captions", multiline=True, default="", tooltip="Captions from the 'caption' output of Ideogram 4.6 Magic Prompt (Batch). When connected, each linked value (or list item) is one caption. When typed here, one caption per line."),
                io.Int.Input("batch_size", default=16, min=1, max=4096, tooltip="Number of captions per conditioning batch (default 16). Each output item is one conditioning whose batch dimension is the number of captions in that batch (the last batch may be smaller). Captions keep their original order."),
            ],
            outputs=[
                io.Conditioning.Output(display_name="conditioning", is_output_list=True, tooltip="One conditioning per batch of up to batch_size captions, in caption order. Each entry is [batch, sequence, 53248]; padded tokens are marked with attention_mask."),
                io.String.Output(display_name="status", tooltip="Total encode time and processing time per caption, e.g. '3 captions in 0.77s | 0.257s per caption | 1 batch(es) of up to 3'."),
            ],
        )

    @classmethod
    def execute(cls, clip, captions, batch_size=16):
        clip_value = _first(clip)
        if clip_value is None:
            raise ValueError("CLIP Text Encode Batch (CRT): clip input is required")
        batch_value = max(1, int(_first(batch_size, 16)))
        texts = _normalize_captions(captions)
        if not texts:
            return io.NodeOutput([], "no captions")

        start_time = time.perf_counter()
        pbar = comfy.utils.ProgressBar(len(texts))
        batches = []
        chunks = (len(texts) + batch_value - 1) // batch_value
        for chunk_index, start in enumerate(range(0, len(texts), batch_value), start=1):
            chunk = texts[start:start + batch_value]
            chunk_start = time.perf_counter()
            batch = _encode_batch(clip_value, chunk)
            chunk_time = time.perf_counter() - chunk_start
            batches.append(batch)
            pbar.update(len(chunk))
            logging.info(
                "[CRT CLIP Text Encode Batch] batch %d/%d | %d caption(s) | seq=%d | %.3fs | %.3fs per caption",
                chunk_index, chunks, len(chunk), batch[0][0].shape[1], chunk_time, chunk_time / len(chunk),
            )
            comfy.model_management.throw_exception_if_processing_interrupted()
        elapsed = time.perf_counter() - start_time
        per_caption = elapsed / len(texts)
        status = f"{len(texts)} captions in {elapsed:.2f}s | {per_caption:.3f}s per caption | {len(batches)} batch(es) of up to {batch_value}"
        logging.info("[CRT CLIP Text Encode Batch] DONE | %s", status)
        return io.NodeOutput(batches, status)


NODE_CLASS_MAPPINGS = {"BatchConditioning": BatchConditioning}
NODE_DISPLAY_NAME_MAPPINGS = {"BatchConditioning": "CLIP Text Encode Batch (CRT)"}
