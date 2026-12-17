"""Batch Ideogram 4.6 magic prompt: expands batch texts into captions with parallel worker lanes."""

import json
import logging
import os
import re
import time
from pathlib import Path

import torch

import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.utils
from comfy.text_encoders.llama import FixedKV, generate_dtype, precompute_freqs_cis, rope_matrix
from comfy_api.latest import io
from comfy_extras.nodes_ideogram4 import (
    ELEMENT_KEYS,
    INSTRUCTION_KEYS,
    MAGIC_PROMPT_EDIT,
    MAGIC_PROMPT_T2I_BRIEF,
    MAGIC_PROMPT_T2I_CAPTION,
    magic_prompt_aspect_ratio,
    magic_prompt_reference,
)
from utils.json_util import extract_first_json_object

_STATS_INTERVAL = 2.0


def _first(value, default=None):
    if isinstance(value, (list, tuple)):
        return value[0] if value else default
    return default if value is None else value


def _natural_key(name):
    return [int(part) if part.isdigit() else part.lower() for part in str(name).replace("_", " ").split()]


def _flatten_texts(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        out = []
        for key in sorted(value.keys(), key=_natural_key):
            out.extend(_flatten_texts(value[key]))
        return out
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            out.extend(_flatten_texts(item))
        return out
    return [str(value)]


def _normalize_prompts(prompt_value, linked, extra_texts=None):
    texts = []
    prompt_items = _flatten_texts(prompt_value)
    if linked:
        for item in prompt_items:
            if item.strip():
                texts.append(item.strip())
    else:
        for item in prompt_items:
            texts.extend(line.strip() for line in item.splitlines() if line.strip())
    for item in _flatten_texts(extra_texts):
        if item.strip():
            texts.append(item.strip())
    return texts


def _normalize_images(images):
    if not isinstance(images, dict):
        return {}
    tensors = []

    def collect(value):
        if isinstance(value, torch.Tensor):
            tensors.append(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)

    for key in sorted(images.keys(), key=_natural_key):
        collect(images[key])
    return {f"image_{i}": tensor for i, tensor in enumerate(tensors)}


def _stats_log(message):
    logging.info("[MagicBatch] " + message)


def _fmt_gb(num_bytes):
    return f"{num_bytes / (1024 ** 3):.2f}"


def _fmt_dur(seconds):
    if seconds is None:
        return "?"
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m{seconds % 60:04.1f}s"
    return f"{int(seconds // 3600)}h{int((seconds % 3600) // 60):02d}m{seconds % 60:02.0f}s"


def _gpu_mem(device):
    try:
        free, total = torch.cuda.mem_get_info(device)
        return total - free, total, free
    except Exception:
        return None


def _gpu_desc(device):
    stats = _gpu_mem(device)
    if stats is None:
        return "GPU n/a"
    used, total, free = stats
    try:
        torch_alloc = torch.cuda.memory_allocated(device)
        torch_reserved = torch.cuda.memory_reserved(device)
        torch_part = f" | torch alloc {_fmt_gb(torch_alloc)}GB reserved {_fmt_gb(torch_reserved)}GB"
    except Exception:
        torch_part = ""
    return f"GPU {_fmt_gb(used)}/{_fmt_gb(total)}GB used, {_fmt_gb(free)}GB free{torch_part}"


def _update_peak_gpu(stats, device):
    stats_gpu = _gpu_mem(device)
    if stats_gpu is None:
        return
    used, total, _ = stats_gpu
    if used > stats.get("peak_gpu_used", 0):
        stats["peak_gpu_used"] = used
    stats["gpu_total"] = total


def _sample_tokens(net, logits, generators, do_sample, temperature, top_k, top_p):
    if not do_sample or temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    probs, top_indices = net.processed_probs(logits, temperature, top_k, top_p, 0.0)
    picks = [torch.multinomial(probs[i], num_samples=1, generator=generators[i]) for i in range(logits.shape[0])]
    picked = torch.stack(picks, dim=0)
    if top_indices is not None:
        picked = top_indices.gather(1, picked)
    return picked


def _batched_generate(clip, user_texts, system_prompt, seeds, max_length, temperature, top_k, top_p,
                      progress=None, stats=None, chunk_idx=1, chunks_total=1, pass_idx=1, pass_total=2,
                      pass_label="PASS", prompt_numbers=None, listener=None):
    """Run one generation pass over a batch of texts in parallel through the Qwen3-VL decoder."""
    pass_start = time.perf_counter()
    batch = len(user_texts)
    if prompt_numbers is None:
        prompt_numbers = list(range(1, batch + 1))
    tag = f"C{chunk_idx}/{chunks_total} P{pass_idx}/{pass_total} {pass_label}"
    is_caption = pass_label.upper().startswith("CAP")

    def emit(event, **payload):
        if listener is not None:
            payload.setdefault("pass_idx", pass_idx)
            payload.setdefault("pass_label", pass_label)
            payload.setdefault("chunk_idx", chunk_idx)
            payload.setdefault("chunks_total", chunks_total)
            listener(event, payload)

    cond = clip.cond_stage_model
    qwen = getattr(cond, cond.clip_name)
    net = qwen.transformer
    llama = net.model
    config = llama.config
    first_tokens = clip.tokenize(user_texts[0], images=[], system_prompt=system_prompt, min_length=1)
    t_load = time.perf_counter()
    cond.reset_clip_options()
    clip.load_model(first_tokens)
    device = clip.patcher.load_device
    cond.set_clip_options({"layer": None})
    cond.set_clip_options({"execution_device": device})
    load_s = time.perf_counter() - t_load
    if stats is not None:
        stats["load_time"] = stats.get("load_time", 0.0) + load_s
    execution_dtype = generate_dtype(device)

    do_sample = temperature > 0.0
    stop_tokens = config.stop_tokens

    with comfy.model_management.cuda_device_context(device), comfy.ops.use_quantized_matmul(cond, device):
        try:
            t_embed_start = time.perf_counter()
            embeds_list = []
            lens = []
            for text in user_texts:
                tokens = clip.tokenize(text, images=[], system_prompt=system_prompt, min_length=1)
                seq = next(iter(tokens.values()))[0]
                ids = [t[0] for t in seq]
                emb, _, _, embeds_info = qwen.process_tokens([ids], device)
                if len(embeds_info) > 0:
                    raise ValueError("Batched magic prompt path does not support reference images")
                embeds_list.append(emb[0])
                lens.append(int(emb.shape[1]))
            embed_s = time.perf_counter() - t_embed_start

            lens_t = torch.tensor(lens, device=device, dtype=torch.long)
            max_prompt_len = max(lens)
            hidden_size = int(embeds_list[0].shape[-1])

            embeds_batch = torch.zeros((batch, max_prompt_len, hidden_size), dtype=torch.float32, device=device)
            attention_mask = torch.zeros((batch, max_prompt_len), dtype=torch.long, device=device)
            for i, emb in enumerate(embeds_list):
                embeds_batch[i, :lens[i]] = emb
                attention_mask[i, :lens[i]] = 1
            embeds_batch = embeds_batch.to(execution_dtype)
            del embeds_list

            capacity = max_prompt_len + int(max_length)
            caches = net.init_kv_cache(batch, capacity, device, execution_dtype)
            emit("pass_start", lanes=batch, prompt_tokens=list(lens), capacity=capacity, max_prompt_len=max_prompt_len, max_length=int(max_length), seeds=[int(s) for s in seeds])
            prefill_positions = torch.arange(max_prompt_len, device=device).unsqueeze(0)
            prefill_freqs = llama.compute_freqs_cis(prefill_positions, device)
            t_prefill_start = time.perf_counter()
            x, _, caches = llama.forward(None, attention_mask=attention_mask, embeds=embeds_batch, past_key_values=caches, freqs_cis=prefill_freqs)
            prefill_s = time.perf_counter() - t_prefill_start
            del embeds_batch, attention_mask

            generators = [torch.Generator(device=device).manual_seed(int(s)) for s in seeds] if do_sample else None

            t_first_start = time.perf_counter()
            row_index = torch.arange(batch, device=device)
            last_hidden = x[row_index, lens_t - 1].unsqueeze(1)
            logits = net.logits(last_hidden)[:, -1]
            del x, last_hidden
            next_tok = _sample_tokens(net, logits, generators, do_sample, temperature, top_k, top_p)
            del logits
            first_s = time.perf_counter() - t_first_start
            emit("pass_ready", lanes=batch, prompt_tokens=list(lens), capacity=capacity, load_s=load_s, embed_s=embed_s, prefill_s=prefill_s, first_s=first_s, device=str(device))

            gpu_now = _gpu_mem(device)
            tight = ""
            if gpu_now is not None and gpu_now[2] < 4 * 1024 ** 3:
                tight = f" | WARNING low free VRAM ({_fmt_gb(gpu_now[2])}GB): dynamic VRAM weight paging will slow steps; reduce max_length or workers"
            _stats_log(
                f"  {tag} START | lanes={batch} | prompt_tokens min/avg/max={min(lens)}/{sum(lens) / batch:.1f}/{max(lens)}"
                f" | KV_cap={capacity} | load={load_s * 1000:.0f}ms embed={embed_s * 1000:.0f}ms prefill={prefill_s * 1000:.0f}ms first_tok={first_s * 1000:.0f}ms | {_gpu_desc(device)}{tight}"
            )

            generated = [[] for _ in range(batch)]
            finished = [False] * batch
            reason_by_lane = [""] * batch

            def log_lane_done(index, reason, now):
                tok_count = len(generated[index])
                elapsed_lane = max(now - pass_start, 1e-9)
                _stats_log(
                    f"    {tag} lane {index + 1:02d}/{batch} prompt#{prompt_numbers[index]:04d} DONE | tokens={tok_count} | {reason}"
                    f" | time={elapsed_lane:.2f}s | {tok_count / elapsed_lane:.1f} tok/s | lanes_done={sum(finished)}/{batch}"
                )
                emit("lane_done", lane=index, prompt_number=prompt_numbers[index], tokens=tok_count, reason=reason, lane_elapsed=elapsed_lane, tok_s=tok_count / elapsed_lane, lanes_done=sum(finished))

            now = time.perf_counter()
            newly_finished = 0
            for i, tid in enumerate(next_tok.squeeze(1).tolist()):
                generated[i].append(tid)
                if tid in stop_tokens or len(generated[i]) >= max_length:
                    finished[i] = True
                    reason_by_lane[i] = "EOS" if tid in stop_tokens else "MAX_LEN"
                    log_lane_done(i, reason_by_lane[i], now)
                    newly_finished += 1
            if newly_finished and progress is not None:
                progress(newly_finished)
            last_tokens = next_tok

            compile_allocations = llama.graph_dynamic_vbar_blocks and comfy.model_prefetch.malloc_graph_enabled(device)
            decode_buffers = None
            if compile_allocations and not comfy.model_management.args.disable_cuda_graphs:
                hidden_buffer = torch.empty((batch, 1, hidden_size), device=device, dtype=execution_dtype)
                zero_pos = torch.zeros((batch, 1), dtype=torch.long, device=device)
                rotary_buffer = rope_matrix(precompute_freqs_cis(config.head_dim, zero_pos, config.rope_theta, rope_dims=None, device=device))
                decode_buffers = (hidden_buffer, rotary_buffer)

            rope_table = rope_matrix(precompute_freqs_cis(config.head_dim, torch.arange(capacity, device=device).unsqueeze(0), config.rope_theta, rope_dims=None, device=device))[0, 0]
            decode_start = time.perf_counter()
            step = 1
            decode_steps = 0
            last_snapshot = {"time": decode_start, "tokens": sum(len(g) for g in generated)}
            last_stats_time = decode_start

            def emit_pass_stats(now_ts):
                decode_elapsed = max(now_ts - decode_start, 1e-9)
                total_tokens = sum(len(g) for g in generated)
                finished_count = sum(finished)
                active = batch - finished_count
                avg_step_ms = decode_elapsed * 1000.0 / decode_steps if decode_steps else 0.0
                step_rate = decode_steps / decode_elapsed if decode_elapsed else 0.0
                avg_tok_s = total_tokens / decode_elapsed
                inst_tok_s = (total_tokens - last_snapshot["tokens"]) / max(now_ts - last_snapshot["time"], 1e-6)
                finished_lens = [len(generated[i]) for i in range(batch) if finished[i]]
                eta_est_s = None
                eta_max_s = None
                if avg_step_ms > 0:
                    eta_max_s = max(0, max_length - step) * avg_step_ms / 1000.0
                    if finished_count == batch:
                        eta_est_s = 0.0
                    elif finished_lens:
                        avg_fin_len = sum(finished_lens) / len(finished_lens)
                        if avg_fin_len > step:
                            eta_est_s = (avg_fin_len - step) * avg_step_ms / 1000.0
                overall_elapsed = max(now_ts - stats["t0"], 1e-9)
                done_est = stats.get("captions_done", 0) + (finished_count if is_caption else 0)
                overall_speed = done_est / overall_elapsed if done_est > 0 else 0.0
                if overall_speed > 0:
                    overall_eta = max(0.0, stats["total_prompts"] - done_est) / overall_speed
                else:
                    overall_eta = None
                _stats_log(
                    f"  {tag} step {step}/{max_length} ({100.0 * step / max(1, max_length):.1f}%)"
                    f" | decode {decode_elapsed:.1f}s | {avg_step_ms:.1f} ms/step {step_rate:.1f} step/s"
                    f" | now {inst_tok_s:.0f} tok/s, avg {avg_tok_s:.0f} tok/s ({avg_tok_s / batch:.1f} tok/s/lane)"
                    f" | tokens {total_tokens} | lanes active {active}/{batch}, done {finished_count}/{batch}"
                    f" | pass eta~{_fmt_dur(eta_est_s)} eta_max {_fmt_dur(eta_max_s)}"
                    f" | total {done_est}/{stats['total_prompts']} cap ({100.0 * done_est / max(1, stats['total_prompts']):.1f}%) {overall_speed * 60:.1f} cap/min"
                    f" | elapsed {_fmt_dur(overall_elapsed)} overall ETA~{_fmt_dur(overall_eta)} | {_gpu_desc(device)}"
                )
                lane_parts = [f"{i + 1:02d}:{len(generated[i])}{'*' if finished[i] else ''}" for i in range(batch)]
                for pos in range(0, len(lane_parts), 16):
                    _stats_log("    lanes tok " + " ".join(lane_parts[pos:pos + 16]))
                _update_peak_gpu(stats, device)
                last_snapshot["time"] = now_ts
                last_snapshot["tokens"] = total_tokens

            if all(finished):
                emit_pass_stats(time.perf_counter())

            while step < max_length and not all(finished):
                comfy.model_management.throw_exception_if_processing_interrupted()
                if compile_allocations:
                    comfy.model_prefetch.malloc_graph_begin(device)
                embeds = llama.embed_tokens(last_tokens).to(execution_dtype)
                positions = lens_t + (step - 1)
                freqs_step = rope_table.index_select(0, positions).unsqueeze(1).unsqueeze(1)
                x, _, caches = llama.forward(None, embeds=embeds, attention_mask=None, past_key_values=caches, freqs_cis=freqs_step, decode_buffers=decode_buffers)
                logits = net.logits(x)[:, -1]
                next_tok = _sample_tokens(net, logits, generators, do_sample, temperature, top_k, top_p)
                del logits, x, embeds, freqs_step
                if compile_allocations:
                    comfy.model_prefetch.malloc_graph_end()

                step += 1
                decode_steps += 1
                now = time.perf_counter()
                newly_finished = 0
                for i, tid in enumerate(next_tok.squeeze(1).tolist()):
                    if not finished[i]:
                        generated[i].append(tid)
                        if tid in stop_tokens or len(generated[i]) >= max_length:
                            finished[i] = True
                            reason_by_lane[i] = "EOS" if tid in stop_tokens else "MAX_LEN"
                            log_lane_done(i, reason_by_lane[i], now)
                            newly_finished += 1
                if newly_finished and progress is not None:
                    progress(newly_finished)
                last_tokens = next_tok
                if now - last_stats_time >= _STATS_INTERVAL or all(finished):
                    emit_pass_stats(now)
                    last_stats_time = now
                emit("step", step=step, decode_steps=decode_steps, decode_elapsed=max(now - decode_start, 1e-9), generated=generated, finished=finished, reasons=reason_by_lane, finished_count=sum(finished), now=now)

            del caches, decode_buffers
            t_pass_end = time.perf_counter()
            pass_wall = t_pass_end - pass_start
            decode_wall = t_pass_end - decode_start
            out_lens = [len(g) for g in generated]
            tok_total = sum(out_lens)
            avg_ms = decode_wall * 1000.0 / decode_steps if decode_steps else 0.0
            step_per_s = decode_steps / decode_wall if decode_steps else 0.0
            tok_per_s_wall = tok_total / max(pass_wall, 1e-9)
            tok_per_s_decode = tok_total / max(decode_wall, 1e-9)
            if stats is not None:
                stats["passes_done"] = stats.get("passes_done", 0) + 1
                stats["lane_pass_count"] = stats.get("lane_pass_count", 0) + batch
                stats["steps_total"] = stats.get("steps_total", 0) + decode_steps
                stats["tokens_total"] = stats.get("tokens_total", 0) + tok_total
                stats["decode_time"] = stats.get("decode_time", 0.0) + decode_wall
                stats["prefill_time"] = stats.get("prefill_time", 0.0) + prefill_s
                stats["first_token_time"] = stats.get("first_token_time", 0.0) + first_s
                stats["embed_time"] = stats.get("embed_time", 0.0) + embed_s
                stats["pass_time"] = stats.get("pass_time", 0.0) + pass_wall
                if is_caption:
                    stats["caption_tokens_total"] = stats.get("caption_tokens_total", 0) + tok_total
                else:
                    stats["brief_tokens_total"] = stats.get("brief_tokens_total", 0) + tok_total
                _update_peak_gpu(stats, device)
            _stats_log(
                f"  PASS DONE {tag} | lanes={batch} | out_tokens min/avg/max={min(out_lens)}/{tok_total / batch:.1f}/{max(out_lens)} total={tok_total}"
                f" | steps={decode_steps} in {decode_wall:.2f}s ({avg_ms:.2f} ms/step, {step_per_s:.1f} step/s)"
                f" | throughput {tok_per_s_wall:.0f} tok/s wall ({tok_per_s_wall / batch:.1f} tok/s/lane), {tok_per_s_decode:.0f} tok/s decode"
                f" | load={load_s * 1000:.0f}ms embed={embed_s * 1000:.0f}ms prefill={prefill_s * 1000:.0f}ms first_tok={first_s * 1000:.0f}ms | pass_wall={pass_wall:.2f}s | {_gpu_desc(device)}"
            )
            emit("pass_end", lanes=batch, out_lens=list(out_lens), tokens_total=tok_total, steps=decode_steps, decode_wall=decode_wall, pass_wall=pass_wall, avg_ms=avg_ms, step_per_s=step_per_s, tok_per_s_wall=tok_per_s_wall, tok_per_s_decode=tok_per_s_decode, load_s=load_s, embed_s=embed_s, prefill_s=prefill_s, first_s=first_s)
        finally:
            comfy.model_prefetch.cleanup_prefetch_queues()
            comfy.model_management.soft_empty_cache()

    return [clip.decode(ids) for ids in generated]


def _generate_one(clip, prompt, seed, width, height, max_length, temperature, top_k, top_p, images):
    images = [batch[i:i + 1] for batch in (images or {}).values() if batch is not None for i in range(batch.shape[0])]

    def generate(system_prompt, text, references):
        tokens = clip.tokenize(text, images=references, system_prompt=system_prompt, min_length=1)
        out = clip.decode(clip.generate(tokens, do_sample=temperature > 0, max_length=max_length, temperature=temperature, top_k=top_k, top_p=top_p, seed=seed)).strip()
        data = extract_first_json_object(out)
        if data is None:
            raise ValueError("The magic prompt returned no valid JSON, try another seed or a higher max_length: {}".format(out[:500]))
        return data

    if len(images) > 0:
        ratios = "\n".join("  image {}: {}".format(i, magic_prompt_aspect_ratio(im.shape[2], im.shape[1])) for i, im in enumerate(images, start=1))
        out = generate(MAGIC_PROMPT_EDIT, "REFERENCE IMAGE ASPECT RATIOS:\n{}\n\nUSER PROMPT:\n{}".format(ratios, prompt), [magic_prompt_reference(im) for im in images])
        instruction = out["instruction_caption"]
        caption = {"instruction_caption": {k: [{e: entry[e] for e in ("type", "desc") if e in entry} for entry in instruction[k]] if isinstance(instruction[k], list) else instruction[k]
                                           for k in INSTRUCTION_KEYS if k in instruction}}
    else:
        ratio = "auto" if width is None or height is None else magic_prompt_aspect_ratio(width, height)
        brief = generate(MAGIC_PROMPT_T2I_BRIEF, "Aspect ratio: {}\nPrompt: {}".format(ratio, prompt), [])["prompt"]
        caption = generate(MAGIC_PROMPT_T2I_CAPTION, "Aspect ratio: {}\nPrompt: {}".format(ratio, brief), [])
        caption.pop("aspect_ratio", None)
        composition = caption.get("compositional_deconstruction", {})
        if "elements" in composition:
            composition["elements"] = [{k: e[k] for k in [*ELEMENT_KEYS, *e] if k in e and k != "bbox"} for e in composition["elements"]]
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))


def _generate_batch_text(clip, prompts, seeds, width, height, max_length, temperature, top_k, top_p,
                         progress=None, stats=None, chunk_idx=1, chunks_total=1, prompt_numbers=None, listener=None):
    if prompt_numbers is None:
        prompt_numbers = list(range(1, len(prompts) + 1))
    prefix = f"C{chunk_idx}/{chunks_total}"

    def emit(event, **payload):
        if listener is not None:
            payload.setdefault("chunk_idx", chunk_idx)
            payload.setdefault("chunks_total", chunks_total)
            listener(event, payload)
    ratio = "auto" if width is None or height is None else magic_prompt_aspect_ratio(width, height)
    texts = ["Aspect ratio: {}\nPrompt: {}".format(ratio, p) for p in prompts]
    raw = _batched_generate(
        clip, texts, MAGIC_PROMPT_T2I_BRIEF, seeds, max_length, temperature, top_k, top_p,
        progress=progress, stats=stats, chunk_idx=chunk_idx, chunks_total=chunks_total,
        pass_idx=1, pass_total=2, pass_label="BRIEF", prompt_numbers=prompt_numbers, listener=listener,
    )
    t_parse = time.perf_counter()
    briefs = []
    brief_chars = []
    for i, out in enumerate(raw):
        data = extract_first_json_object(out.strip())
        if data is None:
            raise ValueError("The magic prompt returned no valid JSON (brief pass, prompt #{}), try another seed or a higher max_length: {}".format(prompt_numbers[i], out[:500]))
        brief = data["prompt"]
        briefs.append(brief)
        brief_chars.append(len(brief))
    parse_s = time.perf_counter() - t_parse
    if stats is not None:
        stats["parse_time"] = stats.get("parse_time", 0.0) + parse_s
        stats["brief_chars_total"] = stats.get("brief_chars_total", 0) + sum(brief_chars)
        stats["brief_chars_min"] = min(stats.get("brief_chars_min", 10 ** 9), min(brief_chars))
        stats["brief_chars_max"] = max(stats.get("brief_chars_max", 0), max(brief_chars))
    _stats_log(
        f"  {prefix} BRIEF JSON parsed {len(briefs)}/{len(raw)} ok | chars min/avg/max={min(brief_chars)}/{sum(brief_chars) / len(brief_chars):.0f}/{max(brief_chars)}"
        f" | parse={parse_s * 1000:.1f}ms"
    )
    emit("briefs", briefs=list(briefs), brief_chars=list(brief_chars), parse_s=parse_s)

    texts = ["Aspect ratio: {}\nPrompt: {}".format(ratio, b) for b in briefs]
    raw = _batched_generate(
        clip, texts, MAGIC_PROMPT_T2I_CAPTION, seeds, max_length, temperature, top_k, top_p,
        progress=progress, stats=stats, chunk_idx=chunk_idx, chunks_total=chunks_total,
        pass_idx=2, pass_total=2, pass_label="CAPTION", prompt_numbers=prompt_numbers, listener=listener,
    )
    t_parse = time.perf_counter()
    captions = []
    caption_chars = []
    for i, out in enumerate(raw):
        caption = extract_first_json_object(out.strip())
        if caption is None:
            raise ValueError("The magic prompt returned no valid JSON (caption pass, prompt #{}), try another seed or a higher max_length: {}".format(prompt_numbers[i], out[:500]))
        caption.pop("aspect_ratio", None)
        composition = caption.get("compositional_deconstruction", {})
        if "elements" in composition:
            composition["elements"] = [{k: e[k] for k in [*ELEMENT_KEYS, *e] if k in e and k != "bbox"} for e in composition["elements"]]
        encoded = json.dumps(caption, ensure_ascii=False, separators=(",", ":"))
        captions.append(encoded)
        caption_chars.append(len(encoded))
    parse_s = time.perf_counter() - t_parse
    if stats is not None:
        stats["parse_time"] = stats.get("parse_time", 0.0) + parse_s
        stats["captions_done"] = stats.get("captions_done", 0) + len(captions)
        stats["caption_chars_total"] = stats.get("caption_chars_total", 0) + sum(caption_chars)
        stats["caption_chars_min"] = min(stats.get("caption_chars_min", 10 ** 9), min(caption_chars))
        stats["caption_chars_max"] = max(stats.get("caption_chars_max", 0), max(caption_chars))
    _stats_log(
        f"  {prefix} CAPTION JSON parsed {len(captions)}/{len(raw)} ok | chars min/avg/max={min(caption_chars)}/{sum(caption_chars) / len(caption_chars):.0f}/{max(caption_chars)}"
        f" | parse={parse_s * 1000:.1f}ms"
    )
    emit("captions", captions=list(captions), caption_chars=list(caption_chars), parse_s=parse_s)
    return captions


def _salvage_truncated_json(text):
    """Recover a JSON object that was cut off by max_length. Closes an open string/brackets,
    and if that is not valid JSON yet, trims back to the last structural comma and retries."""
    start = text.find("{")
    if start < 0:
        return None
    s = text[start:]

    def scan(segment):
        stack = []
        in_str = False
        esc = False
        commas = []
        for i, ch in enumerate(segment):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch in ("{", "["):
                stack.append(ch)
            elif ch in ("}", "]"):
                if stack:
                    stack.pop()
            elif ch == ",":
                commas.append(i)
        return stack, in_str, esc, commas

    def close_segment(segment):
        stack, in_str, esc, _ = scan(segment)
        out = segment.rstrip()
        if in_str:
            if esc:
                out = out[:-1]
            out += '"'
            stack, _, _, _ = scan(out)
        out = out.rstrip()
        while out.endswith(","):
            out = out[:-1].rstrip()
            stack, _, _, _ = scan(out)
        closers = "".join("}" if c == "{" else "]" for c in reversed(stack))
        return out + closers

    try:
        data = json.loads(close_segment(s), strict=False)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    _, _, _, commas = scan(s)
    for cut in reversed(commas[-96:]):
        try:
            data = json.loads(close_segment(s[:cut]), strict=False)
        except Exception:
            continue
        if isinstance(data, dict):
            return data
    return None


def _parse_brief_json(raw, prompt_number):
    text = raw.strip()
    data = extract_first_json_object(text)
    if not isinstance(data, dict) or not isinstance(data.get("prompt"), str) or not data["prompt"].strip():
        data = _salvage_truncated_json(text)
    if not isinstance(data, dict) or not isinstance(data.get("prompt"), str) or not data["prompt"].strip():
        raise ValueError("The magic prompt returned no valid JSON (brief pass, prompt #{}), try another seed or a higher max_length: {}".format(prompt_number, raw[:500]))
    return data["prompt"]


def _parse_caption_json(raw, prompt_number):
    text = raw.strip()
    caption = extract_first_json_object(text)
    if not isinstance(caption, dict) or not any(k in caption for k in ("compositional_deconstruction", "high_level_description")):
        caption = _salvage_truncated_json(text)
    if not isinstance(caption, dict) or not any(k in caption for k in ("compositional_deconstruction", "high_level_description")):
        raise ValueError("The magic prompt returned no valid JSON (caption pass, prompt #{}), try another seed or a higher max_length: {}".format(prompt_number, raw[:500]))
    caption.pop("aspect_ratio", None)
    composition = caption.get("compositional_deconstruction", {})
    if "elements" in composition:
        composition["elements"] = [{k: e[k] for k in [*ELEMENT_KEYS, *e] if k in e and k != "bbox"} for e in composition["elements"]]
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))


class _ContinuousSlot:
    __slots__ = (
        "row", "prompt_idx", "prompt_number", "seed", "stage", "generated", "pending_token",
        "generator", "active", "caption_text", "ids", "brief_len", "caption_len", "brief_text", "prompt_len", "attempts",
    )

    def __init__(self, row):
        self.row = row
        self.prompt_idx = -1
        self.prompt_number = 0
        self.seed = 0
        self.stage = 0
        self.generated = []
        self.pending_token = 0
        self.generator = None
        self.active = False
        self.caption_text = ""
        self.ids = None
        self.brief_len = 0
        self.caption_len = 0
        self.brief_text = ""
        self.prompt_len = 0
        self.attempts = 0


_PREFILL_GROUP = 8


def _generate_continuous(clip, prompts, seeds, width, height, max_length, temperature, top_k, top_p, slots,
                         progress=None, stats=None, prompt_numbers=None, listener=None, max_retries=3, _initial_gen_cap=None, _initial_prompt_cap=None):
    """Continuous batching over all prompts: a slot immediately starts the next stage or next prompt when it finishes.

    If a brief or caption pass ends without parseable JSON, the stage is retried with a fresh derived seed
    (up to max_retries); after that the brief falls back to the source prompt and the caption falls back to
    the brief, so one bad generation never aborts the whole batch.
    """
    total = len(prompts)
    if total == 0:
        return []
    if stats is None:
        stats = {}
    slots = max(1, min(int(slots), total))
    if prompt_numbers is None:
        prompt_numbers = list(range(1, total + 1))
    for key, default in (
        ("brief_chars_total", 0), ("brief_chars_min", 10 ** 9), ("brief_chars_max", 0),
        ("caption_chars_total", 0), ("caption_chars_min", 10 ** 9), ("caption_chars_max", 0),
        ("brief_tokens_total", 0), ("caption_tokens_total", 0), ("tokens_total", 0),
        ("passes_done", 0), ("captions_done", 0), ("parse_time", 0.0), ("prefill_time", 0.0),
        ("first_token_time", 0.0), ("embed_time", 0.0), ("steps_total", 0), ("decode_time", 0.0),
        ("pass_time", 0.0), ("load_time", 0.0),
    ):
        stats.setdefault(key, default)
    ratio = "auto" if width is None or height is None else magic_prompt_aspect_ratio(width, height)
    t_all_start = time.perf_counter()
    stats.setdefault("t0", t_all_start)
    stats.setdefault("total_prompts", total)

    def emit(event, **payload):
        if listener is not None:
            listener(event, payload)

    cond = clip.cond_stage_model
    qwen = getattr(cond, cond.clip_name)
    net = qwen.transformer
    llama = net.model
    config = llama.config
    first_text = "Aspect ratio: {}\nPrompt: {}".format(ratio, prompts[0])
    first_tokens = clip.tokenize(first_text, images=[], system_prompt=MAGIC_PROMPT_T2I_BRIEF, min_length=1)
    t_load = time.perf_counter()
    cond.reset_clip_options()
    clip.load_model(first_tokens)
    device = clip.patcher.load_device
    cond.set_clip_options({"layer": None})
    cond.set_clip_options({"execution_device": device})
    stats["load_time"] += time.perf_counter() - t_load
    execution_dtype = generate_dtype(device)
    do_sample = temperature > 0.0
    stop_tokens = config.stop_tokens

    def tokenize_text(text, system_prompt):
        tokens = clip.tokenize(text, images=[], system_prompt=system_prompt, min_length=1)
        seq = next(iter(tokens.values()))[0]
        return [t[0] for t in seq]

    with comfy.model_management.cuda_device_context(device), comfy.ops.use_quantized_matmul(cond, device):
        try:
            brief_texts = ["Aspect ratio: {}\nPrompt: {}".format(ratio, p) for p in prompts]
            brief_ids = [tokenize_text(text, MAGIC_PROMPT_T2I_BRIEF) for text in brief_texts]
            brief_max_len = max(len(ids) for ids in brief_ids)
            caption_base_len = len(tokenize_text("Aspect ratio: {}\nPrompt: ".format(ratio), MAGIC_PROMPT_T2I_CAPTION))
            prompt_cap = max(brief_max_len, caption_base_len + min(max_length, 512) + 32)
            if _initial_prompt_cap is not None:
                prompt_cap = max(1, int(_initial_prompt_cap))
            gen_cap = min(max_length, 768) if _initial_gen_cap is None else max(1, min(max_length, int(_initial_gen_cap)))
            capacity = prompt_cap + gen_cap + 16
            main_caches = net.init_kv_cache(slots, capacity, device, execution_dtype)
            if not main_caches or not isinstance(main_caches[0], FixedKV):
                return None

            def make_rope_table(cap):
                return rope_matrix(precompute_freqs_cis(config.head_dim, torch.arange(cap, device=device).unsqueeze(0), config.rope_theta, rope_dims=None, device=device))[0, 0]

            rope_table = make_rope_table(capacity)
            token_input = torch.zeros((slots, 1), dtype=torch.long, device=device)

            def resize_caches(new_capacity):
                nonlocal main_caches, capacity, rope_table
                if new_capacity <= capacity:
                    return
                # Captured decode graphs hold pointers to the old cache tensors; drop them so the
                # next decode step captures fresh graphs on the new tensors.
                for layer in llama.layers:
                    comfy.model_prefetch._drop_graph(layer)
                old_caches = main_caches
                old_pos = old_caches[0].position
                old_seq = old_caches[0].seqlen
                pos = torch.empty_like(old_pos)
                pos.copy_(old_pos)
                seqlen = torch.zeros_like(old_seq)
                seqlen.copy_(old_seq)
                new_caches = []
                for layer_idx in range(len(old_caches)):
                    old = old_caches[layer_idx]
                    old_cap = old.key.shape[1]
                    kv_heads = old.key.shape[2]
                    head_dim = old.key.shape[3]
                    key = torch.empty((slots, new_capacity, kv_heads, head_dim), device=device, dtype=old.key.dtype)
                    value = torch.empty_like(key)
                    key[:, :old_cap].copy_(old.key)
                    value[:, :old_cap].copy_(old.value)
                    new_caches.append(FixedKV(key, value, old.index, pos, seqlen))
                    old_caches[layer_idx] = None
                    old = None
                main_caches = new_caches
                capacity = new_capacity
                rope_table = make_rope_table(capacity)
                _stats_log(f"  KV cache resized | capacity={capacity} (prompt_cap={prompt_cap}, gen_cap={gen_cap}) | slots={slots} | {_gpu_desc(device)}")

            compile_allocations = llama.graph_dynamic_vbar_blocks and comfy.model_prefetch.malloc_graph_enabled(device)
            decode_buffers = None
            if compile_allocations and not comfy.model_management.args.disable_cuda_graphs:
                hidden_buffer = torch.empty((slots, 1, int(config.hidden_size)), device=device, dtype=execution_dtype)
                zero_pos = torch.zeros((slots, 1), dtype=torch.long, device=device)
                rotary_buffer = rope_matrix(precompute_freqs_cis(config.head_dim, zero_pos, config.rope_theta, rope_dims=None, device=device))
                decode_buffers = (hidden_buffer, rotary_buffer)

            results = [None] * total
            slot_list = []
            for row in range(slots):
                slot = _ContinuousSlot(row)
                slot.generator = torch.Generator(device=device) if do_sample else None
                slot_list.append(slot)
            next_prompt = 0
            completed = 0
            live_tokens = 0
            pending_prefill = []
            decode_steps = 0
            decode_wall = 0.0
            prefill_batches = 0

            def assign_prompt(slot, idx):
                slot.prompt_idx = idx
                slot.prompt_number = prompt_numbers[idx]
                slot.seed = int(seeds[idx]) & 0xffffffffffffffff
                slot.stage = 0
                slot.generated = []
                slot.pending_token = 0
                slot.active = False
                slot.caption_text = ""
                slot.ids = brief_ids[idx]
                slot.brief_len = 0
                slot.caption_len = 0
                slot.brief_text = ""
                slot.prompt_len = len(brief_ids[idx])
                slot.attempts = 0

            def retry_stage(slot, stage_label, err):
                if slot.attempts >= max_retries:
                    return False
                slot.attempts += 1
                slot.seed = (int(seeds[slot.prompt_idx]) + slot.attempts * 0x9E3779B97F4A7C15) & 0xffffffffffffffff
                slot.generated = []
                slot.pending_token = 0
                slot.active = False
                slot.ids = brief_ids[slot.prompt_idx] if slot.stage == 0 else None
                pending_prefill.append(slot.row)
                stats["stage_retries"] = stats.get("stage_retries", 0) + 1
                _stats_log(
                    f"  RETRY {stage_label} prompt#{slot.prompt_number:04d} | attempt {slot.attempts}/{max_retries}"
                    f" | new seed={slot.seed} | {str(err)[:180]}"
                )
                emit("stage_retry", prompt_index=slot.prompt_idx, prompt_number=slot.prompt_number, stage=stage_label.lower(), attempt=slot.attempts, seed=slot.seed)
                return True

            def finish_stage(slot, now):
                nonlocal completed, next_prompt
                raw = clip.decode(slot.generated)
                t_parse = time.perf_counter()
                if slot.stage == 0:
                    brief = None
                    err = None
                    try:
                        brief = _parse_brief_json(raw, slot.prompt_number)
                    except ValueError as exc:
                        err = exc
                    stats["parse_time"] += time.perf_counter() - t_parse
                    if brief is None:
                        if retry_stage(slot, "BRIEF", err):
                            return
                        brief = prompts[slot.prompt_idx]
                        stats["brief_fallbacks"] = stats.get("brief_fallbacks", 0) + 1
                        _stats_log(
                            f"  FALLBACK BRIEF prompt#{slot.prompt_number:04d} | retries exhausted, using source prompt as brief"
                            f" | tokens={len(slot.generated)} | {str(err)[:180]}"
                        )
                        emit("brief_fallback", prompt_index=slot.prompt_idx, prompt_number=slot.prompt_number, brief=brief)
                    slot.attempts = 0
                    slot.brief_len = len(slot.generated)
                    stats["brief_tokens_total"] += slot.brief_len
                    stats["tokens_total"] += slot.brief_len
                    stats["brief_chars_total"] += len(brief)
                    stats["brief_chars_min"] = min(stats["brief_chars_min"], len(brief))
                    stats["brief_chars_max"] = max(stats["brief_chars_max"], len(brief))
                    stats["passes_done"] += 1
                    if progress is not None:
                        progress(1)
                    slot.brief_text = brief
                    slot.stage = 1
                    slot.caption_text = "Aspect ratio: {}\nPrompt: {}".format(ratio, brief)
                    slot.ids = None
                    slot.generated = []
                    slot.active = False
                    pending_prefill.append(slot.row)
                    emit("brief_done", prompt_index=slot.prompt_idx, prompt_number=slot.prompt_number, brief=brief, brief_chars=len(brief), brief_tokens=slot.brief_len, now=time.perf_counter())
                    return
                encoded = None
                err = None
                try:
                    encoded = _parse_caption_json(raw, slot.prompt_number)
                except ValueError as exc:
                    err = exc
                parse_s = time.perf_counter() - t_parse
                stats["parse_time"] += parse_s
                if encoded is None:
                    if retry_stage(slot, "CAPTION", err):
                        return
                    fallback_brief = slot.brief_text or prompts[slot.prompt_idx]
                    encoded = json.dumps({"aspect_ratio": ratio, "prompt": fallback_brief}, ensure_ascii=False, separators=(",", ":"))
                    stats["caption_fallbacks"] = stats.get("caption_fallbacks", 0) + 1
                    _stats_log(
                        f"  FALLBACK CAPTION prompt#{slot.prompt_number:04d} | retries exhausted, saving brief as caption"
                        f" | tokens={len(slot.generated)} | {str(err)[:180]}"
                    )
                    emit("caption_fallback", prompt_index=slot.prompt_idx, prompt_number=slot.prompt_number, caption=encoded)
                slot.caption_len = len(slot.generated)
                stats["caption_tokens_total"] += slot.caption_len
                stats["tokens_total"] += slot.caption_len
                stats["captions_done"] += 1
                stats["passes_done"] += 1
                stats["caption_chars_total"] += len(encoded)
                stats["caption_chars_min"] = min(stats["caption_chars_min"], len(encoded))
                stats["caption_chars_max"] = max(stats["caption_chars_max"], len(encoded))
                results[slot.prompt_idx] = encoded
                completed += 1
                if progress is not None:
                    progress(1)
                _stats_log(
                    f"  DONE prompt#{slot.prompt_number:04d} | tokens brief={slot.brief_len} caption={slot.caption_len}"
                    f" | done {completed}/{total} | elapsed={_fmt_dur(now - t_all_start)}"
                )
                emit("caption_done", prompt_number=slot.prompt_number, prompt_index=slot.prompt_idx, caption=encoded, caption_chars=len(encoded), parse_s=parse_s, tokens=slot.caption_len, brief_tokens=slot.brief_len)
                slot.active = False
                if next_prompt < total:
                    assign_prompt(slot, next_prompt)
                    next_prompt += 1
                    pending_prefill.append(slot.row)

            def handle_token(row, tid, now):
                nonlocal live_tokens
                slot = slot_list[row]
                slot.generated.append(tid)
                live_tokens += 1
                if tid not in stop_tokens and len(slot.generated) < max_length:
                    slot.pending_token = tid
                    return
                finish_stage(slot, now)

            def embed_ids(ids):
                t0 = time.perf_counter()
                emb, _, _, embeds_info = qwen.process_tokens([ids], device)
                if len(embeds_info) > 0:
                    raise ValueError("Continuous magic prompt path does not support reference images")
                stats["embed_time"] += time.perf_counter() - t0
                return emb[0]

            def flush_prefills(rows, use_main=False):
                nonlocal prefill_batches
                if not rows:
                    return
                embs = []
                lens = []
                for row in rows:
                    ids = slot_list[row].ids
                    embs.append(embed_ids(ids))
                    lens.append(len(ids))
                max_len = max(lens)
                count = len(rows)
                hidden = int(embs[0].shape[-1])
                embeds_batch = torch.zeros((count, max_len, hidden), dtype=torch.float32, device=device)
                attention_mask = torch.zeros((count, max_len), dtype=torch.long, device=device)
                for i, emb in enumerate(embs):
                    embeds_batch[i, :lens[i]] = emb
                    attention_mask[i, :lens[i]] = 1
                embeds_batch = embeds_batch.to(execution_dtype)
                del embs
                lens_t = torch.tensor(lens, device=device, dtype=torch.long)
                prefill_positions = torch.arange(max_len, device=device).unsqueeze(0)
                prefill_freqs = llama.compute_freqs_cis(prefill_positions, device)
                if use_main:
                    prefill_caches = main_caches
                else:
                    prefill_caches = net.init_kv_cache(count, max_len, device, execution_dtype)
                t_prefill = time.perf_counter()
                x, _, _ = llama.forward(None, attention_mask=attention_mask, embeds=embeds_batch, past_key_values=prefill_caches, freqs_cis=prefill_freqs)
                prefill_s = time.perf_counter() - t_prefill
                stats["prefill_time"] += prefill_s
                stats["prefill_calls"] = stats.get("prefill_calls", 0) + 1
                stats["prefill_tokens"] = stats.get("prefill_tokens", 0) + sum(lens)
                stats["prefill_max"] = max(stats.get("prefill_max", 0.0), prefill_s)
                del embeds_batch, attention_mask, prefill_freqs
                if not use_main:
                    for layer_idx in range(len(main_caches)):
                        stage_cache = prefill_caches[layer_idx]
                        main_cache = main_caches[layer_idx]
                        for g, row in enumerate(rows):
                            L = lens[g]
                            main_cache.key[row, :L].copy_(stage_cache.key[g, :L])
                            main_cache.value[row, :L].copy_(stage_cache.value[g, :L])
                        seqlen = main_cache.seqlen
                        for g, row in enumerate(rows):
                            seqlen[row] = lens[g]
                    del prefill_caches
                t_first = time.perf_counter()
                row_index = torch.arange(count, device=device)
                last_hidden = x[row_index, lens_t - 1].unsqueeze(1)
                logits = net.logits(last_hidden)[:, -1]
                del x, last_hidden, lens_t
                if do_sample:
                    generators = []
                    for row in rows:
                        slot = slot_list[row]
                        slot.generator = torch.Generator(device=device).manual_seed(slot.seed)
                        generators.append(slot.generator)
                else:
                    generators = None
                next_tok = _sample_tokens(net, logits, generators, do_sample, temperature, top_k, top_p)
                stats["first_token_time"] += time.perf_counter() - t_first
                del logits
                tokens = next_tok.squeeze(1).tolist()
                now = time.perf_counter()
                for g, (row, tid) in enumerate(zip(rows, tokens)):
                    slot = slot_list[row]
                    slot.ids = None
                    slot.prompt_len = lens[g]
                    slot.active = True
                    handle_token(row, tid, now)
                prefill_batches += 1

            for row in range(slots):
                assign_prompt(slot_list[row], next_prompt)
                next_prompt += 1
            flush_prefills(list(range(slots)), use_main=True)
            _stats_log(
                f"  CONT START | slots={slots} | capacity={capacity} (prompt_cap={prompt_cap}, gen_cap={gen_cap}, max_length={max_length})"
                f" | continuous batching: slots refill immediately on stage/prompt completion"
            )

            last_log = time.perf_counter()
            last_log_tokens = 0
            prefill_target = min(slots, max(2, min(_PREFILL_GROUP, slots // 4)))
            while completed < total:
                if pending_prefill and (len(pending_prefill) >= prefill_target or not any(slot.active for slot in slot_list)):
                    batch = []
                    while pending_prefill and len(batch) < _PREFILL_GROUP:
                        row = pending_prefill.pop(0)
                        slot = slot_list[row]
                        if slot.stage == 1 and slot.ids is None:
                            ids = tokenize_text(slot.caption_text, MAGIC_PROMPT_T2I_CAPTION)
                            if len(ids) > prompt_cap:
                                prompt_cap = max(len(ids), prompt_cap + 128)
                                resize_caches(prompt_cap + gen_cap + 16)
                            slot.ids = ids
                        batch.append(row)
                    if batch:
                        flush_prefills(batch, use_main=False)
                    continue

                active_rows = [row for row in range(slots) if slot_list[row].active]
                if not active_rows:
                    if pending_prefill:
                        continue
                    break

                if gen_cap < max_length and any(slot_list[row].prompt_len + len(slot_list[row].generated) >= capacity - 1 for row in active_rows):
                    gen_cap = min(max_length, gen_cap + 512)
                    resize_caches(prompt_cap + gen_cap + 16)

                host_tokens = torch.zeros((slots, 1), dtype=torch.long)
                for row in range(slots):
                    slot = slot_list[row]
                    if slot.active:
                        host_tokens[row, 0] = int(slot.pending_token)
                token_input.copy_(host_tokens, non_blocking=False)
                del host_tokens
                generators = [slot.generator for slot in slot_list]
                t_step = time.perf_counter()
                comfy.model_management.throw_exception_if_processing_interrupted()
                if compile_allocations:
                    comfy.model_prefetch.malloc_graph_begin(device)
                embeds = llama.embed_tokens(token_input).to(execution_dtype)
                seqlen = main_caches[0].seqlen
                seqlen.clamp_(max=capacity - 1)
                positions = seqlen.to(torch.long)
                freqs_step = rope_table.index_select(0, positions).unsqueeze(1).unsqueeze(1)
                x, _, _ = llama.forward(None, embeds=embeds, attention_mask=None, past_key_values=main_caches, freqs_cis=freqs_step, decode_buffers=decode_buffers)
                logits = net.logits(x)[:, -1]
                next_tok = _sample_tokens(net, logits, generators, do_sample, temperature, top_k, top_p)
                del logits, x, embeds, freqs_step, positions
                if compile_allocations:
                    comfy.model_prefetch.malloc_graph_end()
                tokens = next_tok.squeeze(1).tolist()
                del next_tok, generators
                now = time.perf_counter()
                for row in active_rows:
                    handle_token(row, tokens[row], now)
                decode_steps += 1
                decode_wall += now - t_step
                stats["steps_total"] += 1
                emit("cont_step", now=now, slots=slot_list, decode_steps=decode_steps, decode_wall=decode_wall, live_tokens=live_tokens, completed=completed, next_prompt=next_prompt, total=total, pending=len(pending_prefill), max_length=max_length, capacity=capacity, step_time=decode_wall * 1000.0 / max(decode_steps, 1))

                if now - last_log >= _STATS_INTERVAL or completed >= total:
                    elapsed_now = max(now - t_all_start, 1e-9)
                    active_count = sum(1 for slot in slot_list if slot.active)
                    brief_active = sum(1 for slot in slot_list if slot.active and slot.stage == 0)
                    caption_active = active_count - brief_active
                    inst_tok_s = (live_tokens - last_log_tokens) / max(now - last_log, 1e-6)
                    avg_step_ms = decode_wall * 1000.0 / decode_steps if decode_steps else 0.0
                    avg_tok_s = live_tokens / max(decode_wall, 1e-9)
                    speed = completed / elapsed_now
                    eta = (total - completed) / speed if speed > 0 else None
                    _stats_log(
                        f"  CONT step {decode_steps} | decode {decode_wall:.1f}s | {avg_step_ms:.1f} ms/step"
                        f" | now {inst_tok_s:.0f} tok/s avg {avg_tok_s:.0f} tok/s"
                        f" | slots active {active_count}/{slots} (brief {brief_active}, caption {caption_active})"
                        f" | queue {total - next_prompt} + pending prefill {len(pending_prefill)}"
                        f" | captions {completed}/{total} ({100.0 * completed / max(total, 1):.1f}%)"
                        f" | elapsed {_fmt_dur(elapsed_now)} ETA~{_fmt_dur(eta)} | {_gpu_desc(device)}"
                    )
                    _update_peak_gpu(stats, device)
                    emit("continuous_step", step=decode_steps, decode_elapsed=decode_wall, live_tokens=live_tokens, active=active_count, brief_active=brief_active, caption_active=caption_active, completed=completed, total=total, pending_prefill=len(pending_prefill), last_log=now)
                    last_log = now
                    last_log_tokens = live_tokens

            stats["decode_time"] += decode_wall
            stats["pass_time"] += time.perf_counter() - t_all_start
            _update_peak_gpu(stats, device)
        finally:
            comfy.model_prefetch.cleanup_prefetch_queues()
            comfy.model_management.soft_empty_cache()

    missing = [index + 1 for index, result in enumerate(results) if result is None]
    if missing:
        raise RuntimeError(f"Continuous magic prompt did not finish prompts: {missing[:10]}")
    return results


class Ideogram46MagicPromptBatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Ideogram46MagicPromptBatch",
            display_name="Ideogram 4.6 Magic Prompt (Batch)",
            category="CRT/LLM",
            description="Expands batch texts into the JSON captions Ideogram 4.6 reads. Continuous batching: a fixed pool of worker slots decodes together on the GPU and a slot immediately starts its next pass or next prompt when it finishes, so the GPU does not wait for the slowest lane in a chunk. Uses exactly the requested workers (no automatic worker or VRAM limits). Streams live throughput, slot, queue and VRAM stats to the console.",
            is_input_list=True,
            inputs=[
                io.Clip.Input("clip", tooltip="Qwen3-VL-8B with the magic prompt LoRA applied. Encode the caption with the text encoder without the LoRA."),
                io.String.Input("prompt", multiline=True, default="", tooltip="One prompt per line when typed here. When connected, each linked value (or list item) is one prompt."),
                io.Int.Input("workers", default=4, min=1, max=64, tooltip="Number of parallel worker slots decoded together on the GPU. When a slot finishes a brief or a caption it immediately starts the next pass or next prompt (continuous batching). Uses exactly this many slots (no automatic reduction or VRAM limit)."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True, tooltip="Base seed; item i uses seed + i so every lane samples independently."),
                io.Int.Input("width", min=16, max=16384, step=16, optional=True, force_input=True,
                             tooltip="Output size, only its aspect ratio is used and only without reference images. Without width and height the magic prompt picks the framing itself."),
                io.Int.Input("height", min=16, max=16384, step=16, optional=True, force_input=True),
                io.Int.Input("max_length", default=2048, min=1, max=32768, advanced=True,
                             tooltip="Token cap per pass. 2048 is enough in practice; larger values reserve more KV cache memory per worker lane."),
                io.Float.Input("temperature", default=0.7, min=0.0, max=2.0, step=0.01, advanced=True, tooltip="0 is greedy decoding. The defaults are the LoRA's sampling settings."),
                io.Int.Input("top_k", default=20, min=0, max=1000, advanced=True),
                io.Float.Input("top_p", default=0.8, min=0.0, max=1.0, step=0.01, advanced=True),
                io.Autogrow.Input("texts", optional=True, display_name="Batch Texts", template=io.Autogrow.TemplatePrefix(io.String.Input("text", force_input=True), prefix="text_", min=0, max=64),
                                  tooltip="Optional extra text sockets (one prompt per socket), e.g. wire the batch outputs of Text Loader Crawl Batch here."),
                io.Autogrow.Input("images", optional=True, template=io.Autogrow.TemplateNames(io.Image.Input("image"), names=[f"image{i}" for i in range(1, 51)], min=0),
                                  tooltip="Reference images for edit captions, used with each prompt. Same order as the ReferenceLatent chain."),
            ],
            outputs=[
                io.String.Output(display_name="caption", is_output_list=True, tooltip="One JSON caption per input prompt, order preserved."),
                io.String.Output(display_name="captions", tooltip="All captions joined with newlines, for quick display."),
                io.String.Output(display_name="status"),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def execute(cls, clip, prompt, workers=4, seed=0, width=None, height=None, max_length=2048, temperature=0.7, top_k=20, top_p=0.8, images=None, texts=None):
        clip_value = _first(clip)
        workers_count = max(1, int(_first(workers, 4)))
        seed_value = int(_first(seed, 0))
        width_value = _first(width)
        height_value = _first(height)
        max_length_value = int(_first(max_length, 2048))
        temperature_value = float(_first(temperature, 0.7))
        top_k_value = int(_first(top_k, 20))
        top_p_value = float(_first(top_p, 0.8))
        images_value = _normalize_images(images)

        linked = False
        node_id = cls.hidden.unique_id if cls.hidden is not None else None
        original = cls.hidden.prompt if cls.hidden is not None else None
        if isinstance(original, dict) and node_id is not None:
            node_inputs = original.get(node_id, {}).get("inputs", {})
            linked = isinstance(node_inputs.get("prompt"), (list, tuple))

        prompts = _normalize_prompts(prompt, linked, texts)
        if not prompts:
            return io.NodeOutput([], "", "no prompts")

        start = time.perf_counter()
        total_prompts = len(prompts)
        results = [None] * total_prompts
        has_images = len(images_value) > 0
        pbar = comfy.utils.ProgressBar(total_prompts if has_images else total_prompts * 2)
        lanes_used = 1
        sep = "-" * 100

        if has_images:
            _stats_log(sep)
            _stats_log(f"START EDIT MODE | prompts={total_prompts} | reference_images={len(images_value)} | max_length={max_length_value} | temp={temperature_value} | top_k={top_k_value} | top_p={top_p_value} | seed={seed_value}")
            for index, text in enumerate(prompts):
                t0 = time.perf_counter()
                results[index] = _generate_one(clip_value, text, seed_value, width_value, height_value, max_length_value, temperature_value, top_k_value, top_p_value, images_value)
                elapsed_item = time.perf_counter() - t0
                pbar.update(1)
                _stats_log(f"  EDIT prompt #{index + 1:04d}/{total_prompts} done in {elapsed_item:.2f}s | chars={len(results[index])} | elapsed={_fmt_dur(time.perf_counter() - start)}")
            elapsed = time.perf_counter() - start
            status = f"{total_prompts} captions in {elapsed:.2f}s ({lanes_used} parallel lanes)"
            _stats_log(f"COMPLETE EDIT | {total_prompts} captions in {_fmt_dur(elapsed)} | {total_prompts / max(elapsed, 1e-9):.2f} cap/s")
            _stats_log(sep)
            return io.NodeOutput(results, "\n".join(results), status)

        lanes = min(workers_count, total_prompts)
        lanes_used = lanes
        chunks_total = (total_prompts + lanes - 1) // lanes
        stats = {
            "t0": start,
            "total_prompts": total_prompts,
            "workers": workers_count,
            "lanes": lanes,
            "chunks_total": chunks_total,
            "max_length": max_length_value,
            "chunks_done": 0,
            "captions_done": 0,
            "passes_done": 0,
            "lane_pass_count": 0,
            "steps_total": 0,
            "tokens_total": 0,
            "brief_tokens_total": 0,
            "caption_tokens_total": 0,
            "decode_time": 0.0,
            "prefill_time": 0.0,
            "first_token_time": 0.0,
            "embed_time": 0.0,
            "parse_time": 0.0,
            "pass_time": 0.0,
            "brief_chars_total": 0,
            "brief_chars_min": 10 ** 9,
            "brief_chars_max": 0,
            "caption_chars_total": 0,
            "caption_chars_min": 10 ** 9,
            "caption_chars_max": 0,
            "peak_gpu_used": 0,
            "gpu_total": 0,
            "load_time": 0.0,
        }

        cond = clip_value.cond_stage_model
        qwen = getattr(cond, cond.clip_name)
        config = qwen.transformer.model.config
        device = clip_value.patcher.load_device
        stats["device"] = device
        execution_dtype = generate_dtype(device)
        _update_peak_gpu(stats, device)
        per_token_bytes = config.num_hidden_layers * 2 * config.num_key_value_heads * config.head_dim * 2
        per_lane_kv_mb = per_token_bytes * (max_length_value + 1024) / (1024 ** 2)

        _stats_log(sep)
        _stats_log(f"START | prompts={total_prompts} | workers_requested={workers_count} | parallel_lanes={lanes} | continuous batching")
        _stats_log(
            f"  PLAN | max_length={max_length_value} | temperature={temperature_value} | top_k={top_k_value} | top_p={top_p_value} | seed={seed_value}"
            f" | approx KV per lane ~{per_lane_kv_mb:.0f} MB, active lanes ~{per_lane_kv_mb * lanes:.0f} MB"
        )
        _stats_log(
            f"  MODEL | {type(qwen.transformer.model).__name__} | layers={config.num_hidden_layers} q_heads={config.num_attention_heads} kv_heads={config.num_key_value_heads} head_dim={config.head_dim} hidden={config.hidden_size}"
            f" | compute_dtype={execution_dtype} | continuous slots refill on stage/prompt completion | {_gpu_desc(device)}"
        )
        _stats_log(f"  PROGRESS | console stats every {_STATS_INTERVAL:.1f}s")

        all_seeds = [(seed_value + i) & 0xffffffffffffffff for i in range(total_prompts)]
        all_prompt_numbers = list(range(1, total_prompts + 1))
        captions = _generate_continuous(
            clip_value, prompts, all_seeds, width_value, height_value, max_length_value,
            temperature_value, top_k_value, top_p_value, slots=lanes,
            progress=pbar.update, stats=stats, prompt_numbers=all_prompt_numbers,
        )
        if captions is None:
            _stats_log("  Continuous kernels unavailable for this CLIP; falling back to lockstep chunks")
            for chunk_idx, start_index in enumerate(range(0, total_prompts, lanes), start=1):
                chunk = prompts[start_index:start_index + lanes]
                seeds = [(seed_value + start_index + j) & 0xffffffffffffffff for j in range(len(chunk))]
                prompt_numbers = [start_index + j + 1 for j in range(len(chunk))]
                _stats_log(
                    f"CHUNK {chunk_idx}/{chunks_total} START | prompts #{prompt_numbers[0]}-#{prompt_numbers[-1]} ({len(chunk)} lanes)"
                    f" | seeds={seeds[0]}..{seeds[-1]} | elapsed={_fmt_dur(time.perf_counter() - start)} | {_gpu_desc(device)}"
                )
                chunk_start = time.perf_counter()
                chunk_captions = _generate_batch_text(
                    clip_value, chunk, seeds, width_value, height_value, max_length_value,
                    temperature_value, top_k_value, top_p_value, progress=pbar.update,
                    stats=stats, chunk_idx=chunk_idx, chunks_total=chunks_total, prompt_numbers=prompt_numbers,
                )
                for j, caption in enumerate(chunk_captions):
                    results[start_index + j] = caption
                chunk_time = time.perf_counter() - chunk_start
                stats["chunks_done"] = chunk_idx
                elapsed_now = time.perf_counter() - start
                done = stats["captions_done"]
                speed = done / elapsed_now if elapsed_now > 0 else 0.0
                overall_eta = (total_prompts - done) / speed if speed > 0 else None
                _stats_log(
                    f"CHUNK {chunk_idx}/{chunks_total} DONE | {len(chunk)} captions in {chunk_time:.2f}s"
                    f" | {len(chunk) / max(chunk_time, 1e-9):.2f} cap/s | {chunk_time / len(chunk):.2f}s/caption effective"
                    f" | total {done}/{total_prompts} ({100.0 * done / total_prompts:.1f}%) | elapsed {_fmt_dur(elapsed_now)}"
                    f" | overall {speed:.2f} cap/s ({speed * 60:.1f} cap/min) | ETA~{_fmt_dur(overall_eta)} | {_gpu_desc(device)}"
                )
        else:
            results = captions
            stats["chunks_done"] = total_prompts

        elapsed = time.perf_counter() - start
        speed = total_prompts / max(elapsed, 1e-9)
        avg_step_ms = stats["decode_time"] * 1000.0 / stats["steps_total"] if stats["steps_total"] else 0.0
        avg_tok_s = stats["tokens_total"] / max(stats["decode_time"], 1e-9)
        avg_brief_chars = stats["brief_chars_total"] / max(1, total_prompts)
        avg_caption_chars = stats["caption_chars_total"] / max(1, total_prompts)
        _stats_log(sep)
        _stats_log(
            f"COMPLETE | {total_prompts} captions in {_fmt_dur(elapsed)} ({elapsed:.2f}s) | {speed:.2f} cap/s ({speed * 60:.1f} cap/min)"
            f" | {1.0 / max(speed, 1e-9):.2f}s per caption effective | slots={lanes} | continuous batching"
        )
        _stats_log(
            f"  SPEED | passes={stats['passes_done']} | tokens={stats['tokens_total']} (brief={stats['brief_tokens_total']}, caption={stats['caption_tokens_total']})"
            f" | decode_steps={stats['steps_total']} | decode={_fmt_dur(stats['decode_time'])} | avg_step={avg_step_ms:.2f} ms"
            f" | avg {avg_tok_s:.0f} tok/s total ({avg_tok_s / max(lanes, 1e-9):.1f} tok/s/lane slot)"
        )
        _stats_log(
            f"  TIME | pass_wall={stats['pass_time']:.2f}s | decode={stats['decode_time']:.2f}s | prefill={stats['prefill_time']:.2f}s"
            f" | embed={stats['embed_time']:.2f}s | first_tok={stats['first_token_time']:.2f}s | parse={stats['parse_time']:.2f}s | model_prepare={stats['load_time']:.2f}s"
        )
        _stats_log(
            f"  TEXT | brief chars avg={avg_brief_chars:.0f} min={stats['brief_chars_min']} max={stats['brief_chars_max']}"
            f" | caption chars avg={avg_caption_chars:.0f} min={stats['caption_chars_min']} max={stats['caption_chars_max']}"
            f" | JSON ok={stats['captions_done']}/{total_prompts}"
        )
        _stats_log(
            f"  GPU | peak used {_fmt_gb(stats['peak_gpu_used'])}/{_fmt_gb(stats['gpu_total'])}GB | final {_gpu_desc(device)}"
            f" | compute_dtype={execution_dtype} | seed={seed_value} | max_length={max_length_value}"
        )
        _stats_log(sep)

        status = f"{total_prompts} captions in {elapsed:.2f}s | {speed:.2f} cap/s | {lanes} parallel lanes"
        _stats_log(f"DONE | {status}")
        return io.NodeOutput(results, "\n".join(results), status)


def _natural_file_key(text):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


class TextFileCrawlBatch:
    """Loads every matching text file under a folder tree as list outputs for batch magic prompting."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder_path": ("STRING", {"default": "", "multiline": False, "tooltip": "Root folder to crawl for text files."}),
                "file_extension": ("STRING", {"default": ".txt", "multiline": False, "tooltip": "File extension(s) to load, comma separated (e.g. .txt or .txt,.md)."}),
                "max_depth": ("INT", {"default": -1, "min": -1, "max": 100, "tooltip": "Subfolder crawl depth. 0 = root only, 1 = one level, -1 = all subfolders."}),
                "skip_suffix": ("STRING", {"default": "A_", "multiline": False, "tooltip": "Skip files whose filename stem ends with this suffix so already enhanced outputs are not re-processed."}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("texts", "folder_paths", "file_names", "file_paths", "status")
    OUTPUT_IS_LIST = (True, True, True, True, False)
    FUNCTION = "load_batch"
    CATEGORY = "CRT/Load"

    def load_batch(self, folder_path, file_extension=".txt", max_depth=-1, skip_suffix="A_"):
        t0 = time.perf_counter()
        raw_folder = str(folder_path or "").strip().strip('"')
        if not raw_folder:
            logging.warning("[MagicBatch Crawl] folder path is empty")
            return ([], [], [], [], "Text File Crawl: folder path is empty")
        root = Path(raw_folder).expanduser()
        if not root.is_dir():
            logging.warning(f"[MagicBatch Crawl] folder not found: {raw_folder}")
            return ([], [], [], [], f"Text File Crawl: folder not found: {raw_folder}")

        extensions = [e.strip().lower() for e in str(file_extension or "").split(",") if e.strip()]
        extensions = [e if e.startswith(".") or e == "*" else "." + e for e in extensions]
        if not extensions:
            extensions = [".txt"]
        max_depth = int(max_depth)
        skip_suffix = str(skip_suffix or "")

        files = []
        skipped_suffix = 0
        skipped_other = 0
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort(key=_natural_file_key)
            current = Path(dirpath)
            try:
                depth = len(current.relative_to(root).parts)
            except ValueError:
                continue
            if max_depth >= 0 and depth >= max_depth:
                dirnames[:] = []
            for filename in filenames:
                path = current / filename
                if not path.is_file():
                    continue
                lower_name = filename.lower()
                if "*" not in extensions and not any(lower_name.endswith(ext) for ext in extensions):
                    skipped_other += 1
                    continue
                if skip_suffix and path.stem.endswith(skip_suffix):
                    skipped_suffix += 1
                    continue
                files.append(path)

        files.sort(key=lambda path: _natural_file_key(str(path.relative_to(root)).replace("\\", "/")))

        texts = []
        folders = []
        names = []
        paths = []
        total_bytes = 0
        total_chars = 0
        failed = 0
        for path in files:
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
                size = path.stat().st_size
            except OSError as exc:
                failed += 1
                logging.warning("Text File Crawl: could not read %s: %s", path, exc)
                continue
            texts.append(content)
            folders.append(str(path.parent.resolve()))
            names.append(path.stem)
            paths.append(str(path.resolve()))
            total_bytes += size
            total_chars += len(content)

        elapsed = time.perf_counter() - t0
        status = f"{len(texts)} text files loaded from {root.resolve()}"
        logging.info(
            f"[MagicBatch Crawl] loaded={len(texts)} files from {len(set(folders))} folders | root={root.resolve()}"
            f" | ext={extensions} max_depth={max_depth} skip_suffix='{skip_suffix}' | skipped_by_suffix={skipped_suffix} skipped_other={skipped_other} failed={failed}"
            f" | bytes={total_bytes} chars={total_chars} avg_chars={total_chars / max(1, len(texts)):.0f} | elapsed={elapsed * 1000:.1f}ms"
        )
        return (texts, folders, names, paths, status)


NODE_CLASS_MAPPINGS = {"Ideogram46MagicPromptBatch": Ideogram46MagicPromptBatch, "TextFileCrawlBatch": TextFileCrawlBatch}
NODE_DISPLAY_NAME_MAPPINGS = {"Ideogram46MagicPromptBatch": "Ideogram 4.6 Magic Prompt (Batch)", "TextFileCrawlBatch": "Text Loader Crawl Batch List (CRT)"}
