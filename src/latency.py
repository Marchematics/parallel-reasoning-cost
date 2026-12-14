"""Time generation and answer selection for the same math problems."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from inference_optimal_eval import (
    batched_generate,
    extract_boxed,
    force_finish_batch,
    format_prompt,
    forward_accepts,
    is_correct,
    majority_vote,
    rolling_kivi_greedy,
    stratified_sample,
)


def run_arm(arm_cfg: dict, problems: list[dict], memory_fraction: float) -> dict:
    m_path = arm_cfg["model"]
    is_local = Path(m_path).exists()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)

    tokenizer = AutoTokenizer.from_pretrained(m_path, local_files_only=is_local)
    model = (
        AutoModelForCausalLM.from_pretrained(
            m_path,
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

    rows = []
    for idx, prob in enumerate(problems):
        prompt_ids = format_prompt(tokenizer, prob["problem"])
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        if arm_cfg["mode"] == "ntk":
            k, T = arm_cfg["k"], arm_cfg["T"]
            temp = 0.0 if k == 1 else 0.6
            seqs, _ = batched_generate(
                model, cache_kwarg, prompt_ids, k, T, eos_ids, temperature=temp
            )
            preds, need_i, need_p = [""] * k, [], []
            for ki, seq in enumerate(seqs):
                if seq and seq[-1] in eos_ids:
                    preds[ki] = extract_boxed(tokenizer.decode(seq, skip_special_tokens=True))
                else:
                    need_i.append(ki)
                    need_p.append(seq[:T])
            if need_p:
                forced = force_finish_batch(
                    model, tokenizer, cache_kwarg, prompt_ids, need_p, eos_ids
                )
                for ki, ans in zip(need_i, forced):
                    preds[ki] = ans
            final_pred = preds[0] if k == 1 else majority_vote(preds)
            tok_total = sum(len(s) for s in seqs)
        else:
            txt, tok_total, _, _ = rolling_kivi_greedy(
                model,
                tokenizer,
                cache_kwarg,
                prompt_ids,
                arm_cfg["T"],
                arm_cfg["slots"],
                arm_cfg["bits"],
                eos_ids,
            )
            final_pred = extract_boxed(txt)

        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        ok = is_correct(final_pred, prob["answer"])
        rows.append(
            {
                "idx": idx,
                "correct": ok,
                "wall_s": round(wall_s, 3),
                "total_tokens": tok_total,
                "pred": final_pred,
            }
        )
        print(
            f"[Timing {arm_cfg['name']}] {idx + 1}/{len(problems)} ok={int(ok)} wall={wall_s:.2f}s",
            flush=True,
        )

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024**2))
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "name": arm_cfg["name"],
        "model": Path(m_path).name,
        "config": {k: v for k, v in arm_cfg.items() if k not in ("name", "model")},
        "n": len(rows),
        "acc": float(np.mean([r["correct"] for r in rows])),
        "mean_wall_s": float(np.mean([r["wall_s"] for r in rows])),
        "median_wall_s": float(np.median([r["wall_s"] for r in rows])),
        "mean_total_tokens": float(np.mean([r["total_tokens"] for r in rows])),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "rows": rows,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--data-file", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--memory-fraction", type=float, default=0.94)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    problems = stratified_sample(args.data_file, args.count, seed=42)

    arms = [
        {
            "name": "32B_FullBF16_T4096_Pass1",
            "model": str(args.models_dir / "DeepSeek-R1-Distill-Qwen-32B"),
            "mode": "ntk",
            "T": 4096,
            "k": 1,
        },
        {
            "name": "14B_T2048_Maj4",
            "model": str(args.models_dir / "DeepSeek-R1-Distill-Qwen-14B"),
            "mode": "ntk",
            "T": 2048,
            "k": 4,
        },
        {
            "name": "7B_T2048_Maj8",
            "model": str(args.models_dir / "DeepSeek-R1-Distill-Qwen-7B"),
            "mode": "ntk",
            "T": 2048,
            "k": 8,
        },
        {
            "name": "14B_KIVI4bit_M1024_T2048",
            "model": str(args.models_dir / "DeepSeek-R1-Distill-Qwen-14B"),
            "mode": "kivi",
            "T": 2048,
            "slots": 1024,
            "bits": 4,
        },
        {
            "name": "7B_KIVI4bit_M512_T2048",
            "model": str(args.models_dir / "DeepSeek-R1-Distill-Qwen-7B"),
            "mode": "kivi",
            "T": 2048,
            "slots": 512,
            "bits": 4,
        },
    ]

    summary_arms = [run_arm(a, problems, args.memory_fraction) for a in arms]
    summary = {"schema": "iso-latency-timing-v1", "n_problems": len(problems), "arms": summary_arms}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "exit_status").write_text("0\n")
    print("DONE iso_latency_timing", flush=True)


if __name__ == "__main__":
    main()
