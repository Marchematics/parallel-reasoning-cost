"""Time fixed-length batches and estimate weights and cache reads per step."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from vllm_scaling_eval import inspect_model_arch, moe_effective_params


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-mem-util", type=float, default=0.88)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--gen-tokens", type=int, default=512)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    arch = inspect_model_arch(args.model)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)

    # Distinct reasoning prompts so MoE routes realistic diverse tokens across concurrent batch slots
    base_topics = [
        "Prove that there are infinitely many primes congruent to 3 modulo 4 and find the smallest five.",
        "Compute the sum of all positive integers n such that n^2 + 12n - 2007 is a perfect square.",
        "Solve the differential equation y'' + 4y' + 4y = e^{-2x} with initial conditions y(0)=1, y'(0)=0.",
        "Find the number of ordered pairs of integers (a, b) such that a^2 + b^2 = 2025.",
        "Determine all real polynomials P(x) satisfying P(x^2) = P(x)^2 - 2x P(x) for all real x.",
        "A fair die is rolled until two consecutive sixes appear. Compute the expected number of rolls.",
        "Evaluate the definite integral from 0 to pi/2 of ln(sin x) dx step by step.",
        "Find all triangles with integer sides whose area equals their perimeter.",
    ]
    prompts_pool = []
    for i in range(max(args.batch_sizes)):
        txt = (
            f"Problem #{i + 1}: "
            + base_topics[i % len(base_topics)]
            + " Show every algebraic step in detail."
        )
        ids = tok.encode(txt, add_special_tokens=True)
        # Pad lightly to ~prompt_len if shorter
        while len(ids) < args.prompt_len:
            ids = ids + tok.encode(
                f" Verify intermediate step {len(ids)}.", add_special_tokens=False
            )
        prompts_pool.append(ids[: args.prompt_len])

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_mem_util,
        max_model_len=args.prompt_len + args.gen_tokens + 256,
        trust_remote_code=False,
    )

    # Warmup CUDA graphs
    _ = llm.generate(
        [TokensPrompt(prompt_token_ids=prompts_pool[0])],
        SamplingParams(temperature=0.6, top_p=0.95, max_tokens=32, ignore_eos=True),
    )

    rows = []
    for k in args.batch_sizes:
        sp = SamplingParams(
            temperature=0.6,
            top_p=0.95,
            max_tokens=args.gen_tokens,
            ignore_eos=True,
            seed=42,
        )
        batch = [TokensPrompt(prompt_token_ids=prompts_pool[i]) for i in range(k)]
        wall_list = []
        tot_tok_list = []
        for rep in range(args.repeats):
            t0 = time.perf_counter()
            outs = llm.generate(batch, sp)
            dt = time.perf_counter() - t0
            ntok = sum(len(o.outputs[0].token_ids) for o in outs)
            wall_list.append(dt)
            tot_tok_list.append(ntok)
        # Median across repeats for timing
        wall_med = sorted(wall_list)[len(wall_list) // 2]
        toks_med = sorted(tot_tok_list)[len(tot_tok_list) // 2]
        tpot_ms = (wall_med / args.gen_tokens) * 1000.0
        agg_tps = toks_med / wall_med
        per_seq_tps = args.gen_tokens / wall_med

        # Theoretical HBM bytes per decode step (GiB/step) under uniform routing
        n_eff = moe_effective_params(arch, k)
        w_bytes = n_eff * arch["bytes_per_param"]
        mean_ctx = args.prompt_len + args.gen_tokens / 2.0
        kv_bytes = k * arch["kv_bytes_per_slot"] * mean_ctx
        step_hbm_gb = (w_bytes + kv_bytes) / (1024.0**3)

        rec = {
            "k": k,
            "wall_s_med": round(wall_med, 4),
            "wall_s_all": [round(x, 4) for x in wall_list],
            "tpot_ms": round(tpot_ms, 3),
            "agg_tok_per_s": round(agg_tps, 2),
            "per_seq_tok_per_s": round(per_seq_tps, 2),
            "n_eff_params_b": round(n_eff / 1e9, 4),
            "pred_step_hbm_gb": round(step_hbm_gb, 4),
            "pred_weight_hbm_gb": round(w_bytes / (1024.0**3), 4),
            "pred_kv_hbm_gb": round(kv_bytes / (1024.0**3), 4),
        }
        rows.append(rec)
        print(
            f"[BENCH {Path(args.model).name} TP={args.tp}] K={k:2d} | TPOT={tpot_ms:6.2f} ms | "
            f"agg={agg_tps:7.1f} tok/s | N_eff={n_eff / 1e9:5.2f}B | step_HBM={step_hbm_gb:6.2f} GiB",
            flush=True,
        )

    # Normalize TPOT(K)/TPOT(1) vs predicted step_HBM(K)/step_HBM(1)
    base_tpot = rows[0]["tpot_ms"]
    base_hbm = rows[0]["pred_step_hbm_gb"]
    for r in rows:
        r["tpot_ratio_vs_k1"] = round(r["tpot_ms"] / base_tpot, 4)
        r["pred_hbm_ratio_vs_k1"] = round(r["pred_step_hbm_gb"] / base_hbm, 4)

    summary = {
        "schema": "moe-batch-bench-v1",
        "model": Path(args.model).name,
        "tp": args.tp,
        "arch": arch,
        "gen_tokens": args.gen_tokens,
        "prompt_len": args.prompt_len,
        "rows": rows,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out / "exit_status").write_text("0\n", encoding="utf-8")
    print(f"DONE vllm_moe_batch_bench -> {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
