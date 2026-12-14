"""Score math answers at multiple reasoning lengths."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


# ---------------------------------------------------------------------------
# Grading utilities (identical to inference_optimal_eval.py for comparability)
# ---------------------------------------------------------------------------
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


def is_correct_math(pred: str, gold: str) -> bool:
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


def build_prompt_ids(tokenizer, row: dict, enable_thinking: bool = True) -> list[int]:
    problem = row["problem"]
    content = (
        f"{problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    )

    if hasattr(tokenizer, "apply_chat_template"):
        msgs = [{"role": "user", "content": content}]
        try:
            res = tokenizer.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            res = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        ids = res["input_ids"] if (isinstance(res, dict) or hasattr(res, "input_ids")) else res
        return list(ids[0]) if (ids and isinstance(ids[0], list)) else list(ids)
    return list(tokenizer.encode(content + "\n", add_special_tokens=True))


def inspect_model_arch(model_path: str) -> dict:
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=False)
    n_layers = int(getattr(cfg, "num_hidden_layers", 28))
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 8)))
    hidden = int(getattr(cfg, "hidden_size", 4096))
    n_heads = int(getattr(cfg, "num_attention_heads", 32))
    head_dim = int(getattr(cfg, "head_dim", hidden // n_heads))
    kv_bytes_per_slot = 2 * n_layers * n_kv_heads * head_dim * 2  # BF16 K+V

    num_experts = int(getattr(cfg, "num_experts", getattr(cfg, "num_local_experts", 0)) or 0)
    top_k = int(getattr(cfg, "num_experts_per_tok", 0) or 0)
    is_moe = num_experts > 1 and top_k > 0

    # Estimate total & active parameter counts from config
    vocab = int(getattr(cfg, "vocab_size", 151936))
    inter = int(getattr(cfg, "intermediate_size", 11008))
    moe_inter = int(getattr(cfg, "moe_intermediate_size", inter))
    tie = bool(getattr(cfg, "tie_word_embeddings", False))
    emb_params = vocab * hidden * (1 if tie else 2)
    attn_per_layer = hidden * (n_heads * head_dim + 2 * n_kv_heads * head_dim + n_heads * head_dim)
    if is_moe:
        expert_params = 3 * hidden * moe_inter
        router_params = hidden * num_experts
        total_params = emb_params + n_layers * (
            attn_per_layer + router_params + num_experts * expert_params
        )
        active_params = emb_params + n_layers * (
            attn_per_layer + router_params + top_k * expert_params
        )
    else:
        mlp_per_layer = 3 * hidden * inter
        total_params = emb_params + n_layers * (attn_per_layer + mlp_per_layer)
        active_params = total_params

    # Detect FP8 or INT4/GPTQ/AWQ quantization from config
    qcfg = getattr(cfg, "quantization_config", None) or {}
    qstr = str(qcfg).lower()
    if (
        isinstance(qcfg, dict)
        and qcfg.get("bits") == 4
        or "int4" in qstr
        or "gptq" in qstr
        or "awq" in qstr
    ):
        bytes_per_param = 0.5625  # 4-bit + group-128 scale/zero overhead (4.5 bits/param)
    elif isinstance(qcfg, dict) and "fp8" in qstr:
        bytes_per_param = 1.0
    else:
        bytes_per_param = 2.0

    return {
        "n_layers": n_layers,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "kv_bytes_per_slot": kv_bytes_per_slot,
        "is_moe": is_moe,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "n_total_params": total_params,
        "n_active_params": active_params,
        "bytes_per_param": bytes_per_param,
    }


def moe_effective_params(arch: dict, k_batch: int) -> float:
    """Coupon-collector expected active parameters loaded across K concurrent decode trajectories."""
    if not arch["is_moe"]:
        return float(arch["n_total_params"])
    E = arch["num_experts"]
    top_k = arch["num_experts_per_tok"]
    n_tot = float(arch["n_total_params"])
    n_act1 = float(arch["n_active_params"])
    # Approximate shared + routed split: n_act1 = n_shared + (top_k/E)*n_routed, n_tot = n_shared + n_routed
    frac1 = top_k / float(E)
    n_routed = (n_tot - n_act1) / max(1e-9, 1.0 - frac1)
    n_shared = n_tot - n_routed
    p_hit = 1.0 - (1.0 - frac1) ** max(1, k_batch)
    return n_shared + n_routed * p_hit


def batched_hbm_gb(arch: dict, mean_toks: float, k_batch: int) -> float:
    """Estimated batch reads in GiB."""
    n_eff = moe_effective_params(arch, k_batch)
    w_bytes = n_eff * arch["bytes_per_param"]
    kv_slot = arch["kv_bytes_per_slot"]
    total_bytes = mean_toks * (w_bytes + k_batch * kv_slot * (mean_toks / 2.0))
    return total_bytes / (1024.0**3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-file", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--horizons", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192])
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument(
        "--chunk-size", type=int, default=50, help="Problems per chunk for resumable generation"
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    horizons = sorted(args.horizons)
    max_t = max(horizons)
    max_model_len = args.max_model_len or (max_t + 1536)

    rows = [
        json.loads(line)
        for line in args.data_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.count < len(rows):
        # Deterministic stratified sample matching inference_optimal_eval.py
        import random

        by_lvl = defaultdict(list)
        for idx, r in enumerate(rows):
            r["_orig_idx"] = idx
            by_lvl[int(r.get("level", 3))].append(r)
        rng = random.Random(args.seed)
        for lvl in by_lvl:
            rng.shuffle(by_lvl[lvl])
        sel, lvls = [], sorted(by_lvl.keys())
        pos = {level: 0 for level in lvls}
        while len(sel) < args.count:
            prog = False
            for level in lvls:
                if pos[level] < len(by_lvl[level]) and len(sel) < args.count:
                    sel.append(by_lvl[level][pos[level]])
                    pos[level] += 1
                    prog = True
            if not prog:
                break
        rows = sel
    else:
        for idx, r in enumerate(rows):
            r["_orig_idx"] = idx

    arch = inspect_model_arch(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    prompt_ids_list = [build_prompt_ids(tokenizer, r, args.enable_thinking) for r in rows]

    print(
        f"[vLLM] Loading {args.model} (TP={args.tp}, max_len={max_model_len}, n={len(rows)}, K={args.k}, "
        f"horizons={horizons}, moe={arch['is_moe']}, active={arch['n_active_params'] / 1e9:.2f}B/"
        f"total={arch['n_total_params'] / 1e9:.2f}B)",
        flush=True,
    )
    t_load0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_mem_util,
        max_model_len=max_model_len,
        max_num_seqs=args.max_num_seqs,
        trust_remote_code=False,
        seed=args.seed,
    )
    load_s = time.perf_counter() - t_load0

    # Resumable chunked generation + per-chunk budget-forcing & grading
    rows_ntk_path = args.out / "rows_ntk.jsonl"
    done_idxs: set[int] = set()
    if args.resume and rows_ntk_path.exists():
        for ln in rows_ntk_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_idxs.add(json.loads(ln)["idx"])
        print(f"[vLLM] Resuming: {len(done_idxs)}/{len(rows)} problems already saved", flush=True)
    else:
        if rows_ntk_path.exists():
            raise FileExistsError(rows_ntk_path)

    sp_main = SamplingParams(
        n=args.k,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=max_t,
        seed=args.seed,
    )
    suffix_str = "\n</think>\nTherefore, the final answer is \\boxed{"
    suffix_ids = tokenizer.encode(suffix_str, add_special_tokens=False)
    sp_force = SamplingParams(
        n=1,
        temperature=0.0,
        max_tokens=24,
        stop=["}"],
    )

    pending_indices = [i for i in range(len(rows)) if i not in done_idxs]
    gen_wall_s = 0.0
    total_gen_tokens = 0
    force_wall_s_by_t: dict[int, float] = {t: 0.0 for t in horizons}

    for c_start in range(0, len(pending_indices), args.chunk_size):
        chunk_idxs = pending_indices[c_start : c_start + args.chunk_size]
        prompts_chunk = [TokensPrompt(prompt_token_ids=prompt_ids_list[i]) for i in chunk_idxs]

        t_g0 = time.perf_counter()
        outputs = llm.generate(prompts_chunk, sp_main)
        dt_g = time.perf_counter() - t_g0
        gen_wall_s += dt_g

        chunk_toks: list[list[list[int]]] = []
        chunk_texts: list[list[str]] = []
        chunk_fin: list[list[str]] = []
        chunk_ntok = 0
        for out in outputs:
            p_toks, p_texts, p_fin = [], [], []
            for comp in out.outputs:
                tids = list(comp.token_ids)
                p_toks.append(tids)
                p_texts.append(comp.text)
                p_fin.append(str(getattr(comp, "finish_reason", "") or ""))
                chunk_ntok += len(tids)
            chunk_toks.append(p_toks)
            chunk_texts.append(p_texts)
            chunk_fin.append(p_fin)
        total_gen_tokens += chunk_ntok

        # Budget-forced evaluation at each horizon T for this chunk
        chunk_per_t: dict[int, dict[int, list[tuple[str, bool, int]]]] = {t: {} for t in horizons}
        for T in horizons:
            need_force_idx: list[tuple[int, int]] = []
            need_force_prompts: list[TokensPrompt] = []
            natural_preds: dict[tuple[int, int], tuple[str, int]] = {}
            for local_i, orig_i in enumerate(chunk_idxs):
                for j in range(args.k):
                    tids = chunk_toks[local_i][j]
                    txt = chunk_texts[local_i][j]
                    fin = chunk_fin[local_i][j]
                    # Only treat as naturally finished if strictly within T, OR equal to T and NOT cut off by length
                    truncated_at_t = (len(tids) > T) or (len(tids) == T and fin == "length")
                    if not truncated_at_t:
                        natural_preds[(local_i, j)] = (txt, len(tids))
                    else:
                        prefix = prompt_ids_list[orig_i] + tids[:T] + suffix_ids
                        need_force_idx.append((local_i, j))
                        need_force_prompts.append(TokensPrompt(prompt_token_ids=prefix))

            forced_texts: dict[tuple[int, int], str] = {}
            tf0 = time.perf_counter()
            if need_force_prompts:
                f_outs = llm.generate(need_force_prompts, sp_force)
                for (local_i, j), fo in zip(need_force_idx, f_outs):
                    comp_txt = fo.outputs[0].text
                    forced_texts[(local_i, j)] = "\\boxed{" + comp_txt + "}"
            force_wall_s_by_t[T] += time.perf_counter() - tf0

            for local_i, orig_i in enumerate(chunk_idxs):
                gold = str(rows[orig_i]["answer"])
                row_res = []
                for j in range(args.k):
                    if (local_i, j) in natural_preds:
                        txt, tlen = natural_preds[(local_i, j)]
                        ans = extract_boxed(txt)
                    else:
                        tlen = T
                        ans = extract_boxed(forced_texts[(local_i, j)])
                    row_res.append((ans, is_correct_math(ans, gold), tlen))
                chunk_per_t[T][local_i] = row_res
        # Flush chunk rows immediately to disk!
        with rows_ntk_path.open("a", encoding="utf-8") as fr:
            for local_i, orig_i in enumerate(chunk_idxs):
                r = rows[orig_i]
                rec = {
                    "idx": orig_i,
                    "orig_idx": r["_orig_idx"],
                    "level": r.get("level", 3),
                    "horizons": {},
                }
                for T in horizons:
                    res_list = chunk_per_t[T][local_i]
                    preds = [x[0] for x in res_list]
                    oks = [x[1] for x in res_list]
                    lens = [x[2] for x in res_list]
                    rec["horizons"][str(T)] = {
                        "pass_1": int(oks[0]),
                        "pass_k": int(any(oks)),
                        "tok_lens": lens,
                        "oks": [int(o) for o in oks],
                    }
                    for kk in (2, 4, 8):
                        if kk <= args.k:
                            votes = [normalize_math(p) for p in preds[:kk] if normalize_math(p)]
                            maj_ans = Counter(votes).most_common(1)[0][0] if votes else ""
                            rec["horizons"][str(T)][f"maj_{kk}"] = int(
                                is_correct_math(maj_ans, str(r["answer"]))
                            )
                fr.write(json.dumps(rec) + "\n")
            fr.flush()

        done_so_far = len(done_idxs) + c_start + len(chunk_idxs)
        print(
            f"[vLLM] Chunk {done_so_far}/{len(rows)} saved ({chunk_ntok} toks in {dt_g:.1f}s = {chunk_ntok / max(1e-6, dt_g):.1f} tok/s)",
            flush=True,
        )

    tok_per_s = total_gen_tokens / max(1e-6, gen_wall_s) if gen_wall_s > 0 else 0.0
    ntk_summary = {}
    all_rows_saved = [
        json.loads(line)
        for line in rows_ntk_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for T in horizons:
        ts = str(T)
        n_p = len(all_rows_saved)
        p1 = sum(r["horizons"][ts]["pass_1"] for r in all_rows_saved) / n_p
        pk = sum(r["horizons"][ts]["pass_k"] for r in all_rows_saved) / n_p
        mean_toks = sum(sum(r["horizons"][ts]["tok_lens"]) for r in all_rows_saved) / (n_p * args.k)
        entry = {
            "pass_1": p1,
            "pass_k": pk,
            "mean_toks": mean_toks,
            "hbm_gb_per_traj": batched_hbm_gb(arch, mean_toks, 1),
            "hbm_gb_batched_k": {
                str(kk): batched_hbm_gb(arch, mean_toks, kk) for kk in (1, 2, 4, 8) if kk <= args.k
            },
            "force_wall_s": round(force_wall_s_by_t[T], 2),
        }
        for kk in (2, 4, 8):
            if kk <= args.k:
                entry[f"maj_{kk}"] = (
                    sum(r["horizons"][ts][f"maj_{kk}"] for r in all_rows_saved) / n_p
                )
        ntk_summary[ts] = entry

    summary = {
        "schema": "inference-optimal-v2-vllm",
        "model": Path(args.model).name,
        "data_file": args.data_file.name,
        "task_type": "math",
        "arch": arch,
        "n_params": arch["n_total_params"],
        "n_active_params": arch["n_active_params"],
        "kv_bytes_per_slot": arch["kv_bytes_per_slot"],
        "n_ntk": len(rows),
        "k": args.k,
        "horizons": horizons,
        "vllm_perf": {
            "tp": args.tp,
            "load_s": round(load_s, 2),
            "gen_wall_s": round(gen_wall_s, 2),
            "total_gen_tokens": total_gen_tokens,
            "tok_per_s": round(tok_per_s, 2),
            "sec_per_problem": round(gen_wall_s / len(rows), 3),
        },
        "ntk": ntk_summary,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out / "exit_status").write_text("0\n", encoding="utf-8")
    print(
        f"DONE vllm_scaling_eval ({summary['model']} on {args.data_file.name}, n={len(rows)}):",
        flush=True,
    )
    for T in horizons:
        s = ntk_summary[str(T)]
        print(
            f"  T={T:5d}: Pass@1={100 * s['pass_1']:.1f}% Maj@4={100 * s.get('maj_4', 0):.1f}% "
            f"Maj@8={100 * s.get('maj_8', 0):.1f}% Pass@8={100 * s['pass_k']:.1f}% mean_tok={s['mean_toks']:.0f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
