"""Evaluate cache policies with greedy decoding or four samples."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from inference_optimal_eval import (
    extract_boxed,
    format_prompt,
    forward_accepts,
    is_correct,
    ngram_rep_rate,
    normalize_math,
    quantize_tensor_slice_kivi,
    stratified_sample,
)


def exact_mcnemar(w_to_r: int, r_to_w: int) -> float:
    n = w_to_r + r_to_w
    if n == 0:
        return 1.0
    k = min(w_to_r, r_to_w)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * cdf)


def get_kv_layers(cache: DynamicCache):
    if hasattr(cache, "layers"):
        return [(lay.keys, lay.values) for lay in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def set_kv_layer(cache: DynamicCache, l_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
    if hasattr(cache, "layers"):
        cache.layers[l_idx].keys = k
        cache.layers[l_idx].values = v
    else:
        cache.key_cache[l_idx] = k
        cache.value_cache[l_idx] = v


def apply_kv_policy(
    cache: DynamicCache,
    policy: str,
    slots: int | None,
    bits: int,
    n_sink: int = 16,
    rng_gen: torch.Generator | None = None,
) -> None:
    """Apply exact causal KV retention & quantization policy in-place across all layers."""
    if slots is None and bits >= 16:
        return
    layers = get_kv_layers(cache)
    seq_len = layers[0][0].shape[2]
    keep_idx = None
    if slots is not None and seq_len > slots:
        device = layers[0][0].device
        if policy == "sink_recent":
            recent = slots - n_sink
            keep_idx = torch.cat(
                [
                    torch.arange(n_sink, device=device),
                    torch.arange(seq_len - recent, seq_len, device=device),
                ]
            )
        elif policy == "recent_only":
            keep_idx = torch.arange(seq_len - slots, seq_len, device=device)
        elif policy == "random_middle":
            # Keep n_sink + 256 most recent intact, randomly subsample middle to exact same capacity M=slots
            n_rec = min(256, slots - n_sink)
            n_mid_keep = max(0, slots - n_sink - n_rec)
            mid_pool = torch.arange(n_sink, seq_len - n_rec, device=device)
            if n_mid_keep > 0 and len(mid_pool) > 0:
                perm = torch.randperm(len(mid_pool), generator=rng_gen, device=device)[:n_mid_keep]
                mid_sel = mid_pool[perm].sort().values
                keep_idx = torch.cat(
                    [
                        torch.arange(n_sink, device=device),
                        mid_sel,
                        torch.arange(seq_len - n_rec, seq_len, device=device),
                    ]
                )
            else:
                keep_idx = torch.cat(
                    [
                        torch.arange(n_sink, device=device),
                        torch.arange(seq_len - n_rec, seq_len, device=device),
                    ]
                )
        elif policy == "stride_uniform":
            # Uniformly stride across [n_sink, seq_len - 128) + keep sinks & 128 recent
            n_rec = min(128, slots - n_sink)
            n_mid_keep = max(0, slots - n_sink - n_rec)
            mid_idx = torch.linspace(
                n_sink, seq_len - n_rec - 1, steps=n_mid_keep, device=device
            ).long()
            keep_idx = torch.cat(
                [
                    torch.arange(n_sink, device=device),
                    mid_idx,
                    torch.arange(seq_len - n_rec, seq_len, device=device),
                ]
            )

    for l_idx, (k, v) in enumerate(layers):
        if keep_idx is not None:
            k = k.index_select(2, keep_idx).contiguous()
            v = v.index_select(2, keep_idx).contiguous()
        if bits < 16:
            # Per-batch element KIVI quantization on non-recent quantized region (preserve last 32 residual tokens BF16)
            B = k.shape[0]
            s_cur = k.shape[2]
            res = 32
            if s_cur > res:
                ks_out, vs_out = [], []
                for bi in range(B):
                    kq, vq = quantize_tensor_slice_kivi(
                        k[bi : bi + 1, :, :-res, :], v[bi : bi + 1, :, :-res, :], bits
                    )
                    ks_out.append(torch.cat((kq, k[bi : bi + 1, :, -res:, :]), dim=2))
                    vs_out.append(torch.cat((vq, v[bi : bi + 1, :, -res:, :]), dim=2))
                k = torch.cat(ks_out, dim=0)
                v = torch.cat(vs_out, dim=0)
        set_kv_layer(cache, l_idx, k, v)


@torch.inference_mode()
def decode_arm(
    model,
    tokenizer,
    cache_kwarg: str,
    prompt_ids: list[int],
    max_new: int,
    policy: str,
    slots: int | None,
    bits: int,
    temperature: float,
    top_p: float,
    k_samples: int,
    eos_ids: set[int],
    seed: int,
) -> dict:
    """Decode k_samples trajectories in parallel under exact KV policy with entropy & repetition telemetry."""
    torch.manual_seed(seed)
    rng_gen = torch.Generator(device="cuda")
    rng_gen.manual_seed(seed + 1337)

    p_len = len(prompt_ids)
    inp = torch.tensor([prompt_ids] * k_samples, dtype=torch.long, device="cuda")
    pos = torch.arange(p_len, dtype=torch.long, device="cuda")[None].expand(k_samples, -1)
    cache = DynamicCache()

    out = model(input_ids=inp, position_ids=pos, **{cache_kwarg: cache}, use_cache=True)
    logits = out.logits[:, -1].float()

    seqs = [[] for _ in range(k_samples)]
    finished = [False] * k_samples
    ent_sums = [0.0] * k_samples
    ent_late_sums = [0.0] * k_samples  # Entropy after the first 512 tokens
    ent_late_cnts = [0] * k_samples

    evict_every = 32  # Periodic eviction/quantization matching rolling KIVI block granularity

    for step in range(max_new):
        probs = F.softmax(logits, dim=-1)
        ent = -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=-1)  # Shannon entropy (nats)

        if temperature <= 0.0:
            toks = logits.argmax(dim=-1)
        else:
            p_t = F.softmax(logits / temperature, dim=-1)
            sp, si = torch.sort(p_t, descending=True, dim=-1)
            cum = torch.cumsum(sp, dim=-1)
            sp[cum - sp > top_p] = 0.0
            sp = sp / sp.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            ch = torch.multinomial(sp, 1).squeeze(-1)
            toks = si.gather(-1, ch[:, None]).squeeze(-1)

        for bi in range(k_samples):
            if not finished[bi]:
                ti = int(toks[bi].item())
                seqs[bi].append(ti)
                ev = float(ent[bi].item())
                ent_sums[bi] += ev
                if step >= 512:
                    ent_late_sums[bi] += ev
                    ent_late_cnts[bi] += 1
                if ti in eos_ids:
                    finished[bi] = True

        if all(finished):
            break

        if (step + 1) % evict_every == 0:
            apply_kv_policy(cache, policy, slots, bits, rng_gen=rng_gen)

        cur_pos = torch.full((k_samples, 1), p_len + step, dtype=torch.long, device="cuda")
        out = model(
            input_ids=toks[:, None], position_ids=cur_pos, **{cache_kwarg: cache}, use_cache=True
        )
        logits = out.logits[:, -1].float()

    del cache, inp, pos, out, logits

    texts = [tokenizer.decode(s, skip_special_tokens=True) for s in seqs]
    preds = [extract_boxed(t) for t in texts]
    lens = [len(s) for s in seqs]
    caps = [int(length >= max_new) for length in lens]
    reps = [ngram_rep_rate(s, 4) for s in seqs]
    mean_ents = [ent_sums[i] / max(1, lens[i]) for i in range(k_samples)]
    late_ents = [
        ent_late_sums[i] / max(1, ent_late_cnts[i]) if ent_late_cnts[i] > 0 else mean_ents[i]
        for i in range(k_samples)
    ]

    return {
        "preds": preds,
        "lens": lens,
        "caps": caps,
        "reps": reps,
        "mean_ents": [round(x, 4) for x in mean_ents],
        "late_ents": [round(x, 4) for x in late_ents],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-file", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--count", type=int, default=128)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--mode", choices=["policy_greedy", "sampling_maj4"], required=True)
    ap.add_argument("--memory-fraction", type=float, default=0.90)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)

    rows = stratified_sample(args.data_file, args.count, seed=42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=False
    )
    model.eval()
    cache_kwarg = "past_key_values" if forward_accepts(model, "past_key_values") else "cache"
    eos_ids = {tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set()
    if isinstance(getattr(model.config, "eos_token_id", None), list):
        eos_ids.update(model.config.eos_token_id)

    if args.mode == "policy_greedy":
        # Study B: 6-arm causal eviction & precision ablation at greedy K=1
        arms = [
            ("full_bf16", "full", None, 16, 0.0, 1.0, 1),
            ("sink_recent_m1024_bf16", "sink_recent", 1024, 16, 0.0, 1.0, 1),
            ("random_middle_m1024_bf16", "random_middle", 1024, 16, 0.0, 1.0, 1),
            ("recent_only_m1024_bf16", "recent_only", 1024, 16, 0.0, 1.0, 1),
            ("sink_recent_m1024_kivi4", "sink_recent", 1024, 4, 0.0, 1.0, 1),
            ("sink_recent_m512_kivi2", "sink_recent", 512, 2, 0.0, 1.0, 1),
        ]
    else:
        # Study A: Stochastic sampling generalization (temp=0.6, top_p=0.95, K=4 -> Pass@1, Maj@4, Pass@4)
        arms = [
            ("samp_full_bf16", "full", None, 16, 0.6, 0.95, 4),
            ("samp_sink_recent_m1024_bf16", "sink_recent", 1024, 16, 0.6, 0.95, 4),
            ("samp_sink_recent_m1024_kivi4", "sink_recent", 1024, 4, 0.6, 0.95, 4),
            ("samp_sink_recent_m512_kivi2", "sink_recent", 512, 2, 0.6, 0.95, 4),
        ]

    rows_path = args.out / "rows_causal.jsonl"
    done_idxs = set()
    if rows_path.exists() and not args.resume:
        raise FileExistsError(rows_path)
    if args.resume and rows_path.exists():
        for ln in rows_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_idxs.add(json.loads(ln)["idx"])

    with rows_path.open("a", encoding="utf-8") as fout:
        for i, r in enumerate(rows):
            if i in done_idxs:
                continue
            t0 = time.perf_counter()
            pids = format_prompt(tokenizer, r["problem"])
            gold = str(r["answer"])
            arm_out = {}
            for name, pol, slots, bits, temp, topp, kk in arms:
                res = decode_arm(
                    model,
                    tokenizer,
                    cache_kwarg,
                    pids,
                    args.max_new,
                    pol,
                    slots,
                    bits,
                    temp,
                    topp,
                    kk,
                    eos_ids,
                    seed=1000 + i,
                )
                oks = [int(is_correct(p, gold)) for p in res["preds"]]
                votes = [normalize_math(p) for p in res["preds"] if normalize_math(p)]
                maj_ans = Counter(votes).most_common(1)[0][0] if votes else ""
                arm_out[name] = {
                    "pass_1": oks[0],
                    "maj_k": int(is_correct(maj_ans, gold)),
                    "pass_k": int(any(oks)),
                    "mean_len": round(sum(res["lens"]) / kk, 1),
                    "cap_rate": round(sum(res["caps"]) / kk, 4),
                    "rep4": round(sum(res["reps"]) / kk, 4),
                    "mean_ent": round(sum(res["mean_ents"]) / kk, 4),
                    "late_ent": round(sum(res["late_ents"]) / kk, 4),
                }
            rec = {
                "idx": i,
                "orig_idx": r["_orig_idx"],
                "level": r.get("level", 3),
                "arms": arm_out,
            }
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            dt = time.perf_counter() - t0
            base_k = arms[0][0]
            sr_k = arms[1][0]
            print(
                f"[CAUSAL {args.mode} {Path(args.model).name}] {i + 1}/{len(rows)} "
                f"base={arm_out[base_k]['maj_k']} sr1024={arm_out[sr_k]['maj_k']} dt={dt:.1f}s",
                flush=True,
            )

    # Aggregate summary with exact paired McNemar vs arm[0] (Full BF16)
    all_recs = [
        json.loads(line)
        for line in rows_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    base_name = arms[0][0]
    summary_arms = {}
    for name, pol, slots, bits, temp, topp, kk in arms:
        n = len(all_recs)
        p1 = sum(x["arms"][name]["pass_1"] for x in all_recs) / n
        mk = sum(x["arms"][name]["maj_k"] for x in all_recs) / n
        pk = sum(x["arms"][name]["pass_k"] for x in all_recs) / n
        cap = sum(x["arms"][name]["cap_rate"] for x in all_recs) / n
        rep4 = sum(x["arms"][name]["rep4"] for x in all_recs) / n
        ent = sum(x["arms"][name]["mean_ent"] for x in all_recs) / n
        lent = sum(x["arms"][name]["late_ent"] for x in all_recs) / n
        # Paired McNemar on maj_k (equals pass_1 when K=1) vs base_name
        w2r = sum(
            1
            for x in all_recs
            if x["arms"][base_name]["maj_k"] == 0 and x["arms"][name]["maj_k"] == 1
        )
        r2w = sum(
            1
            for x in all_recs
            if x["arms"][base_name]["maj_k"] == 1 and x["arms"][name]["maj_k"] == 0
        )
        p_val = exact_mcnemar(w2r, r2w)
        summary_arms[name] = {
            "policy": pol,
            "slots": slots,
            "bits": bits,
            "temperature": temp,
            "k": kk,
            "n": n,
            "pass_1": round(p1, 5),
            "maj_k": round(mk, 5),
            "pass_k": round(pk, 5),
            "cap_rate": round(cap, 5),
            "rep4": round(rep4, 5),
            "mean_ent": round(ent, 5),
            "late_ent": round(lent, 5),
            "w_to_r": w2r,
            "r_to_w": r2w,
            "delta_pp": round(100.0 * (w2r - r2w) / n, 3),
            "mcnemar_p": round(p_val, 6),
        }

    summary = {
        "schema": "causal-loop-ablation-v1",
        "model": Path(args.model).name,
        "mode": args.mode,
        "n": len(all_recs),
        "max_new": args.max_new,
        "arms": summary_arms,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out / "exit_status").write_text("0\n", encoding="utf-8")
    print(f"DONE causal_loop_ablation ({args.mode}, n={len(all_recs)})", flush=True)


if __name__ == "__main__":
    main()
