"""Evaluate the dense grid and rolling cache policies."""

from __future__ import annotations

import argparse
import inspect
import json
import random
import re
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


def forward_accepts(model, name: str) -> bool:
    try:
        return name in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False


def quantize_cache_kivi(cache, bits, group_size=64):
    for layer in cache.layers:
        layer.keys, layer.values = quantize_tensor_slice_kivi(
            layer.keys, layer.values, bits, group_size
        )


def stratified_sample(data_file: Path, count: int, seed: int = 42) -> list[dict]:
    rows = [
        json.loads(line)
        for line in data_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_lvl = defaultdict(list)
    for idx, r in enumerate(rows):
        r["_orig_idx"] = idx
        by_lvl[int(r.get("level", 3))].append(r)
    rng = random.Random(seed)
    for lvl in by_lvl:
        rng.shuffle(by_lvl[lvl])
    selected = []
    lvls = sorted(by_lvl.keys())
    pos = {level: 0 for level in lvls}
    while len(selected) < min(count, len(rows)):
        progressed = False
        for level in lvls:
            if pos[level] < len(by_lvl[level]) and len(selected) < count:
                selected.append(by_lvl[level][pos[level]])
                pos[level] += 1
                progressed = True
        if not progressed:
            break
    return selected


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        m = re.findall(r"(-?\d+(?:\.\d+)?(?:/\d+)?)", text[-120:])
        return m[-1] if m else ""
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip()


def normalize_math(s: str) -> str:
    s = s.strip().strip("$")
    s = re.sub(r"\\(?:text|mathrm|mathbf)\{([^}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\,", "").replace(" ", "")
    s = re.sub(r"\\dfrac", r"\\frac", s)
    return s.rstrip(".")


def to_number(s: str) -> float | None:
    s = normalize_math(s)
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m:
        sign = -1 if m.group(1) == "-" else 1
        den = int(m.group(3))
        return sign * int(m.group(2)) / den if den != 0 else None
    try:
        return float(Fraction(s))
    except Exception:
        pass
    try:
        return float(s)
    except Exception:
        return None


def is_correct(pred: str, gold: str) -> bool:
    if not pred:
        return False
    np_s, ng_s = normalize_math(pred), normalize_math(gold)
    if np_s == ng_s:
        return True
    if ng_s in ("A", "B", "C", "D"):
        m_mcq = re.match(r"^\(?([A-Da-d])(?:[\)\.\:]|$)", pred.strip())
        if m_mcq and m_mcq.group(1).upper() == ng_s:
            return True
    vp, vg = to_number(pred), to_number(gold)
    if vp is not None and vg is not None:
        return abs(vp - vg) <= 1e-6 * max(1.0, abs(vg))
    return False


def format_prompt(tokenizer, problem: str) -> list[int]:
    content = (
        f"{problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    )
    if hasattr(tokenizer, "apply_chat_template"):
        msgs = [{"role": "user", "content": content}]
        res = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        ids = res["input_ids"] if (isinstance(res, dict) or hasattr(res, "input_ids")) else res
        return list(ids[0]) if (ids and isinstance(ids[0], list)) else list(ids)
    return list(tokenizer.encode(content + "\n", add_special_tokens=True))


@torch.inference_mode()
def batched_generate(
    model,
    cache_kwarg: str,
    prompt_ids: list[int],
    batch_size: int,
    max_new: int,
    eos_ids: set[int],
    temperature: float = 0.6,
    top_p: float = 0.95,
) -> tuple[list[list[int]], float]:
    p_len = len(prompt_ids)
    inp = torch.tensor([prompt_ids] * batch_size, dtype=torch.long, device="cuda")
    mask = torch.ones((batch_size, p_len), dtype=torch.long, device="cuda")
    pos = torch.arange(p_len, dtype=torch.long, device="cuda")[None].expand(batch_size, -1)
    cache = DynamicCache()

    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    out = model(
        input_ids=inp, attention_mask=mask, position_ids=pos, **{cache_kwarg: cache}, use_cache=True
    )
    logits = out.logits[:, -1].float()

    finished = torch.zeros(batch_size, dtype=torch.bool, device="cuda")
    seqs = [[] for _ in range(batch_size)]

    def sample_tok(lg):
        if temperature <= 0:
            return lg.argmax(dim=-1)
        probs = F.softmax(lg / temperature, dim=-1)
        sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(sorted_p, dim=-1)
        sorted_p[cum - sorted_p > top_p] = 0.0
        sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        choice = torch.multinomial(sorted_p, 1).squeeze(-1)
        return sorted_idx.gather(-1, choice[:, None]).squeeze(-1)

    for step in range(max_new):
        toks = sample_tok(logits)
        for b in range(batch_size):
            if not finished[b]:
                t_int = int(toks[b].item())
                seqs[b].append(t_int)
                if t_int in eos_ids:
                    finished[b] = True
        if bool(finished.all()):
            break
        cur = toks[:, None]
        mask = torch.cat(
            (mask, torch.ones((batch_size, 1), dtype=torch.long, device="cuda")), dim=1
        )
        cur_pos = torch.full((batch_size, 1), p_len + step, dtype=torch.long, device="cuda")
        out = model(
            input_ids=cur,
            attention_mask=mask,
            position_ids=cur_pos,
            **{cache_kwarg: cache},
            use_cache=True,
        )
        logits = out.logits[:, -1].float()

    ev1.record()
    torch.cuda.synchronize()
    wall_ms = float(ev0.elapsed_time(ev1))
    del cache, inp, mask, pos, out, logits
    return seqs, wall_ms


@torch.inference_mode()
def force_finish_batch(
    model,
    tokenizer,
    cache_kwarg: str,
    prompt_ids: list[int],
    prefixes: list[list[int]],
    eos_ids: set[int],
    max_force: int = 24,
    max_mb: int = 2,
) -> list[str]:
    if not prefixes:
        return []
    if len(prefixes) > max_mb:
        out_ans: list[str] = []
        for s_idx in range(0, len(prefixes), max_mb):
            out_ans.extend(
                force_finish_batch(
                    model,
                    tokenizer,
                    cache_kwarg,
                    prompt_ids,
                    prefixes[s_idx : s_idx + max_mb],
                    eos_ids,
                    max_force,
                    max_mb,
                )
            )
        return out_ans
    suffix = tokenizer.encode(
        "\n</think>\nTherefore, the final answer is \\boxed{", add_special_tokens=False
    )
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else (tokenizer.eos_token_id or 0)
    )
    full_seqs = [prompt_ids + pr + suffix for pr in prefixes]
    max_l = max(len(s) for s in full_seqs)
    bs = len(full_seqs)
    inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device="cuda")
    mask = torch.zeros((bs, max_l), dtype=torch.long, device="cuda")
    for i, s in enumerate(full_seqs):
        inp[i, max_l - len(s) :] = torch.tensor(s, dtype=torch.long, device="cuda")
        mask[i, max_l - len(s) :] = 1
    pos = (mask.cumsum(dim=-1) - 1).clamp(min=0)
    cache = DynamicCache()
    out = model(
        input_ids=inp, attention_mask=mask, position_ids=pos, **{cache_kwarg: cache}, use_cache=True
    )
    logits = out.logits[:, -1].float()
    gens = [[] for _ in range(bs)]
    done = [False] * bs
    for step in range(max_force):
        toks = logits.argmax(dim=-1)
        for i in range(bs):
            if not done[i]:
                ti = int(toks[i].item())
                gens[i].append(ti)
                if ti in eos_ids or "}" in tokenizer.decode([ti]):
                    done[i] = True
        if all(done):
            break
        mask = torch.cat((mask, torch.ones((bs, 1), dtype=torch.long, device="cuda")), dim=1)
        cur_pos = pos[:, -1:] + 1 + step
        out = model(
            input_ids=toks[:, None],
            attention_mask=mask,
            position_ids=cur_pos,
            **{cache_kwarg: cache},
            use_cache=True,
        )
        logits = out.logits[:, -1].float()
    del cache, inp, mask, pos, out, logits
    return [extract_boxed("\\boxed{" + tokenizer.decode(g, skip_special_tokens=True)) for g in gens]


def quantize_tensor_slice_kivi(
    k: torch.Tensor, v: torch.Tensor, bits: int, group_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize-dequantize a [1, H, S, D] K/V slice using KIVI-style grouping (grouped per-channel K, per-token V)."""
    if bits >= 16:
        return k, v
    qmax = (1 << bits) - 1
    _, h, s, d = k.shape
    pad = (-s) % group_size
    k_pad = torch.cat((k, k[:, :, -1:, :].expand(1, h, pad, d)), dim=2) if pad else k
    ng = k_pad.shape[2] // group_size
    k_g = k_pad.view(1, h, ng, group_size, d)
    kmin = k_g.amin(dim=-2, keepdim=True)
    kmax = k_g.amax(dim=-2, keepdim=True)
    ks = ((kmax - kmin) / qmax).clamp(min=1e-4).to(torch.float16)
    kz = kmin.to(torch.float16)
    kq = torch.clamp(torch.round((k_g - kz.to(k.dtype)) / ks.to(k.dtype).clamp(min=1e-6)), 0, qmax)
    k_out = (
        (kq * ks.to(k.dtype) + kz.to(k.dtype))
        .view(1, h, ng * group_size, d)[:, :, :s, :]
        .contiguous()
    )

    vmin, vmax = v.amin(dim=-1, keepdim=True), v.amax(dim=-1, keepdim=True)
    vs = ((vmax - vmin) / qmax).clamp(min=1e-4).to(torch.float16)
    vz = vmin.to(torch.float16)
    vq = torch.clamp(torch.round((v - vz.to(v.dtype)) / vs.to(v.dtype).clamp(min=1e-6)), 0, qmax)
    v_out = (vq * vs.to(v.dtype) + vz.to(v.dtype)).contiguous()
    return k_out, v_out


def ngram_rep_rate(token_ids: list[int], n: int = 4) -> float:
    if len(token_ids) < n + 1:
        return 0.0
    grams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return round(1.0 - len(set(grams)) / len(grams), 4)


@torch.inference_mode()
def rolling_kivi_bitbatch(
    model,
    tokenizer,
    cache_kwarg: str,
    prompt_ids: list[int],
    max_new: int,
    slots: int | None,
    bit_list: list[int],
    eos_ids: set[int],
) -> list[dict]:
    """Batched greedy decode across multiple bitwidths sharing identical (prompt_ids, slots) with zero padding."""
    B = len(bit_list)
    p_len = len(prompt_ids)
    inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
    pos = torch.arange(p_len, dtype=torch.long, device="cuda")[None]
    cache1 = DynamicCache()

    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    out1 = model(input_ids=inp, position_ids=pos, **{cache_kwarg: cache1}, use_cache=True)
    logits = out1.logits[:, -1].float().expand(B, -1).contiguous()

    cache = DynamicCache()
    for l_idx, layer in enumerate(cache1.layers):
        ks, vs = [], []
        for b_val in bit_list:
            k_i, v_i = quantize_tensor_slice_kivi(layer.keys.clone(), layer.values.clone(), b_val)
            ks.append(k_i)
            vs.append(v_i)
        cache.update(torch.cat(ks, dim=0).contiguous(), torch.cat(vs, dim=0).contiguous(), l_idx)
    del cache1, out1

    gens = [[] for _ in range(B)]
    finished = [False] * B
    peak_lens = [p_len] * B

    for step in range(max_new):
        toks = logits.argmax(dim=-1)
        for i in range(B):
            if not finished[i]:
                ti = int(toks[i].item())
                gens[i].append(ti)
                if ti in eos_ids:
                    finished[i] = True
        if all(finished):
            break
        cur = toks[:, None]
        cur_pos = torch.full((B, 1), p_len + step, dtype=torch.long, device="cuda")
        out = model(input_ids=cur, position_ids=cur_pos, **{cache_kwarg: cache}, use_cache=True)
        logits = out.logits[:, -1].float()

        cur_len = cache.get_seq_length()
        for i in range(B):
            if not finished[i]:
                peak_lens[i] = max(peak_lens[i], cur_len)

        if slots is not None and cur_len >= slots + 128:
            sink = min(16, slots // 8)
            recent = min(256, slots // 2)
            mid_keep = slots - sink - recent
            for layer in cache.layers:
                k, v = layer.keys, layer.values
                if mid_keep > 0:
                    mid_k = k[:, :, sink : cur_len - recent, :]
                    scores = mid_k.float().norm(dim=-1)
                    top_idx = scores.topk(mid_keep, dim=-1).indices.sort(dim=-1).values
                    top_idx_exp = top_idx.unsqueeze(-1).expand(-1, -1, -1, k.shape[-1])
                    k_mid = mid_k.gather(2, top_idx_exp)
                    v_mid = v[:, :, sink : cur_len - recent, :].gather(2, top_idx_exp)
                    k_cat = torch.cat((k[:, :, :sink, :], k_mid, k[:, :, -recent:, :]), dim=2)
                    v_cat = torch.cat((v[:, :, :sink, :], v_mid, v[:, :, -recent:, :]), dim=2)
                else:
                    k_cat = torch.cat((k[:, :, :sink, :], k[:, :, -recent:, :]), dim=2)
                    v_cat = torch.cat((v[:, :, :sink, :], v[:, :, -recent:, :]), dim=2)
                ks, vs = [], []
                for i, b_val in enumerate(bit_list):
                    ki, vi = quantize_tensor_slice_kivi(k_cat[i : i + 1], v_cat[i : i + 1], b_val)
                    ks.append(ki)
                    vs.append(vi)
                layer.keys = torch.cat(ks, dim=0).contiguous()
                layer.values = torch.cat(vs, dim=0).contiguous()

    ev1.record()
    torch.cuda.synchronize()
    wall_ms = float(ev0.elapsed_time(ev1)) / max(1, B)
    elems_per_tok = sum(
        layer.keys[0].numel() // cache.get_seq_length() * 2 for layer in cache.layers
    )
    results = []
    for i, b_val in enumerate(bit_list):
        txt = tokenizer.decode(gens[i], skip_special_tokens=True)
        eff_peak_len = min(peak_lens[i], slots + 127) if slots is not None else peak_lens[i]
        peak_kv_bytes = int(elems_per_tok * eff_peak_len * (b_val / 8.0))
        results.append(
            {
                "slots": slots,
                "bits": b_val,
                "text": txt,
                "tokens": len(gens[i]),
                "peak_kv_bytes": peak_kv_bytes,
                "wall_ms": round(wall_ms, 1),
                "rep_4gram": ngram_rep_rate(gens[i], 4),
                "has_boxed": "\\boxed{" in txt,
            }
        )
    del cache, inp, pos, logits
    return results


@torch.inference_mode()
def rolling_kivi_greedy(
    model,
    tokenizer,
    cache_kwarg: str,
    prompt_ids: list[int],
    max_new: int,
    slots: int | None,
    bits: int,
    eos_ids: set[int],
) -> tuple[str, int, int, float]:
    """Greedy decode with rolling SnapKV/recency eviction (cap=slots) and KIVI quantization (bits)."""
    p_len = len(prompt_ids)
    inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
    pos = torch.arange(p_len, dtype=torch.long, device="cuda")[None]
    cache = DynamicCache()

    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    out = model(input_ids=inp, position_ids=pos, **{cache_kwarg: cache}, use_cache=True)
    logits = out.logits[:, -1].float()
    if bits < 16:
        quantize_cache_kivi(cache, bits, group_size=64)

    gen = []
    peak_kv_bytes = 0
    for step in range(max_new):
        tok = int(logits.argmax(dim=-1).item())
        gen.append(tok)
        if tok in eos_ids:
            break
        cur = torch.tensor([[tok]], dtype=torch.long, device="cuda")
        cur_pos = torch.tensor([[p_len + step]], dtype=torch.long, device="cuda")
        out = model(input_ids=cur, position_ids=cur_pos, **{cache_kwarg: cache}, use_cache=True)
        logits = out.logits[:, -1].float()

        cur_len = cache.get_seq_length()
        if slots is not None and cur_len >= slots + 128:
            sink = min(16, slots // 8)
            recent = min(256, slots // 2)
            mid_keep = slots - sink - recent
            for layer in cache.layers:
                k, v = layer.keys, layer.values
                if mid_keep > 0:
                    mid_k = k[:, :, sink : cur_len - recent, :]
                    # L2 key energy proxy for rolling eviction without attention materialize
                    scores = mid_k.float().norm(dim=-1)
                    top_idx = scores.topk(mid_keep, dim=-1).indices.sort(dim=-1).values
                    top_idx_exp = top_idx.unsqueeze(-1).expand(-1, -1, -1, k.shape[-1])
                    k_mid = mid_k.gather(2, top_idx_exp)
                    v_mid = v[:, :, sink : cur_len - recent, :].gather(2, top_idx_exp)
                    layer.keys = torch.cat(
                        (k[:, :, :sink, :], k_mid, k[:, :, -recent:, :]), dim=2
                    ).contiguous()
                    layer.values = torch.cat(
                        (v[:, :, :sink, :], v_mid, v[:, :, -recent:, :]), dim=2
                    ).contiguous()
                else:
                    layer.keys = torch.cat(
                        (k[:, :, :sink, :], k[:, :, -recent:, :]), dim=2
                    ).contiguous()
                    layer.values = torch.cat(
                        (v[:, :, :sink, :], v[:, :, -recent:, :]), dim=2
                    ).contiguous()
            if bits < 16:
                quantize_cache_kivi(cache, bits, group_size=64)
        cur_bytes = sum(layer.keys.numel() + layer.values.numel() for layer in cache.layers) * (
            bits / 8.0
        )
        peak_kv_bytes = max(peak_kv_bytes, int(cur_bytes))

    if bits < 16 and peak_kv_bytes == 0:
        peak_kv_bytes = (
            sum(layer.keys.numel() + layer.values.numel() for layer in cache.layers) * bits // 8
        )
    ev1.record()
    torch.cuda.synchronize()
    wall_ms = float(ev0.elapsed_time(ev1))
    del cache, inp, pos, out, logits
    return tokenizer.decode(gen, skip_special_tokens=True), len(gen), peak_kv_bytes, wall_ms


def majority_vote(preds: list[str]) -> str:
    valid = [p for p in preds if p]
    if not valid:
        return ""
    norm_to_raw = {}
    counts = Counter()
    for p in valid:
        np_s = normalize_math(p)
        norm_to_raw.setdefault(np_s, p)
        counts[np_s] += 1
    best_norm = counts.most_common(1)[0][0]
    return norm_to_raw[best_norm]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data-file", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--checkpoints", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    p.add_argument("--kivi-count", type=int, default=32)
    p.add_argument("--kivi-slots", type=int, nargs="+", default=[512, 1024, 2048])
    p.add_argument("--kivi-bits", type=int, nargs="+", default=[16, 4, 3, 2])
    p.add_argument("--memory-fraction", type=float, default=0.94)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    ntk_path = args.out / "rows_ntk.jsonl"
    kivi_path = args.out / "rows_kivi.jsonl"

    done_ntk, rows_ntk = set(), []
    if ntk_path.exists():
        if not args.resume:
            raise FileExistsError(f"refusing to overwrite {ntk_path}; pass --resume")
        for line in ntk_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_ntk.add(r["idx"])
                rows_ntk.append(r)

    done_kivi, rows_kivi = set(), []
    if kivi_path.exists():
        if not args.resume:
            raise FileExistsError(f"refusing to overwrite {kivi_path}; pass --resume")
        for line in kivi_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_kivi.add(r["idx"])
                rows_kivi.append(r)

    problems = stratified_sample(args.data_file, args.count, seed=42)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    is_local = Path(args.model).exists()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=is_local)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=is_local,
        )
        .eval()
        .to("cuda")
    )
    cache_kwarg = (
        "cache"
        if (not forward_accepts(model, "past_key_values") and forward_accepts(model, "cache"))
        else "past_key_values"
    )

    eos_cfg = model.generation_config.eos_token_id
    eos_ids = set(eos_cfg if isinstance(eos_cfg, list) else [eos_cfg])
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)

    n_params = sum(par.numel() for par in model.parameters())
    weight_bytes = n_params * 2
    cfg = model.config
    kv_bytes_per_slot = (
        int(cfg.num_hidden_layers)
        * int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads))
        * int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
        * 2
        * 2
    )
    max_T = max(args.checkpoints)

    for idx, prob in enumerate(problems):
        if idx in done_ntk:
            continue
        t0 = time.monotonic()
        prompt_ids = format_prompt(tokenizer, prob["problem"])
        all_seqs = []
        total_wall_ms = 0.0
        rem = args.k
        cur_max_bs = args.batch_size
        while rem > 0:
            bs = min(rem, cur_max_bs)
            try:
                seqs, w_ms = batched_generate(model, cache_kwarg, prompt_ids, bs, max_T, eos_ids)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_max_bs <= 1:
                    raise
                cur_max_bs = max(1, cur_max_bs // 2)
                print(
                    f"[WARN] OOM at batch_size={bs}; auto-falling back to batch_size={cur_max_bs}",
                    flush=True,
                )
                continue
            all_seqs.extend(seqs)
            total_wall_ms += w_ms
            rem -= bs

        ckpt_res = {}
        for T in sorted(args.checkpoints):
            preds = [""] * args.k
            need_force_idx, need_force_pref = [], []
            tok_lens = []
            for k_i, seq in enumerate(all_seqs):
                if len(seq) <= T and seq and seq[-1] in eos_ids:
                    preds[k_i] = extract_boxed(tokenizer.decode(seq, skip_special_tokens=True))
                    tok_lens.append(len(seq))
                else:
                    need_force_idx.append(k_i)
                    need_force_pref.append(seq[:T])
                    tok_lens.append(T)
            if need_force_pref:
                forced = force_finish_batch(
                    model, tokenizer, cache_kwarg, prompt_ids, need_force_pref, eos_ids
                )
                for k_i, ans in zip(need_force_idx, forced):
                    preds[k_i] = ans
            corr = [is_correct(p_str, prob["answer"]) for p_str in preds]
            ckpt_res[str(T)] = {
                "preds": preds,
                "correct": corr,
                "pass_1": float(corr[0]),
                "pass_k": float(any(corr)),
                "maj_2": float(is_correct(majority_vote(preds[:2]), prob["answer"])),
                "maj_4": float(is_correct(majority_vote(preds[:4]), prob["answer"])),
                "maj_8": float(is_correct(majority_vote(preds[:8]), prob["answer"])),
                "mean_toks": float(np.mean(tok_lens)),
            }

        row = {
            "idx": idx,
            "orig_idx": prob["_orig_idx"],
            "level": prob["level"],
            "subject": prob["subject"],
            "gold": prob["answer"],
            "prompt_len": len(prompt_ids),
            "wall_ms": round(total_wall_ms, 1),
            "checkpoints": ckpt_res,
        }
        rows_ntk.append(row)
        with ntk_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print(
            f"[Grid {Path(args.model).name}] {idx + 1}/{len(problems)} L{prob['level']} T={max_T} pass@1={ckpt_res[str(max_T)]['pass_1']:.0f} maj@8={ckpt_res[str(max_T)]['maj_8']:.0f} dt={time.monotonic() - t0:.1f}s",
            flush=True,
        )

    slot_groups = [(None, [16])] + [(m, list(args.kivi_bits)) for m in args.kivi_slots]
    for idx, prob in enumerate(problems[: args.kivi_count]):
        if idx in done_kivi:
            continue
        t0 = time.monotonic()
        prompt_ids = format_prompt(tokenizer, prob["problem"])
        arm_res = []
        for slots, b_list in slot_groups:
            b_outs = rolling_kivi_bitbatch(
                model, tokenizer, cache_kwarg, prompt_ids, 2048, slots, b_list, eos_ids
            )
            for bo in b_outs:
                pred = extract_boxed(bo["text"])
                arm_res.append(
                    {
                        "slots": bo["slots"],
                        "bits": bo["bits"],
                        "pred": pred,
                        "correct": is_correct(pred, prob["answer"]),
                        "tokens": bo["tokens"],
                        "peak_kv_bytes": bo["peak_kv_bytes"],
                        "wall_ms": bo["wall_ms"],
                        "rep_4gram": bo["rep_4gram"],
                        "has_boxed": bo["has_boxed"],
                    }
                )
        row = {"idx": idx, "level": prob["level"], "gold": prob["answer"], "arms": arm_res}
        rows_kivi.append(row)
        with kivi_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print(
            f"[Cache {Path(args.model).name}] {idx + 1}/{args.kivi_count} dt={time.monotonic() - t0:.1f}s",
            flush=True,
        )

    # Summarize
    ntk_summary = {}
    for T in sorted(args.checkpoints):
        t_key = str(T)
        items = [r["checkpoints"][t_key] for r in rows_ntk]
        mean_tok = float(np.mean([x["mean_toks"] for x in items]))
        ntk_summary[t_key] = {
            "pass_1": float(np.mean([x["pass_1"] for x in items])),
            "pass_k": float(np.mean([x["pass_k"] for x in items])),
            "maj_2": float(np.mean([x["maj_2"] for x in items])),
            "maj_4": float(np.mean([x["maj_4"] for x in items])),
            "maj_8": float(np.mean([x["maj_8"] for x in items])),
            "mean_toks": mean_tok,
            "hbm_gb_per_traj": float(
                (weight_bytes + 0.5 * mean_tok * kv_bytes_per_slot) * mean_tok / (1024**3)
            ),
        }

    by_arm = defaultdict(list)
    for r in rows_kivi:
        for a in r["arms"]:
            by_arm[(a["slots"], a["bits"])].append(a)
    kivi_summary = [
        {
            "slots": sl,
            "bits": bt,
            "n": len(items),
            "acc": float(np.mean([x["correct"] for x in items])),
            "mean_tokens": float(np.mean([x["tokens"] for x in items])),
            "mean_peak_kv_mb": float(np.mean([x["peak_kv_bytes"] / (1024**2) for x in items])),
        }
        for (sl, bt), items in sorted(by_arm.items(), key=lambda x: (x[0][0] or 10**9, -x[0][1]))
    ]

    summary = {
        "schema": "inference-optimal-v1",
        "model": Path(args.model).name,
        "n_params": int(n_params),
        "weight_bytes": int(weight_bytes),
        "kv_bytes_per_slot": int(kv_bytes_per_slot),
        "n_ntk": len(rows_ntk),
        "n_kivi": len(rows_kivi),
        "ntk": ntk_summary,
        "kivi": kivi_summary,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "exit_status").write_text("0\n")
    print(f"DONE inference_optimal_eval ({Path(args.model).name})", flush=True)


if __name__ == "__main__":
    main()
