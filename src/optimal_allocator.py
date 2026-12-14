"""Rank dense decoding plans and estimate batch reads for dense and sparse models."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

DEFAULT_NTK_PARAMS = {
    "E_inf": 0.0,
    "a_T": 0.48745,
    "alpha_T": 0.64160,
    "a_N": 0.19683,
    "alpha_N": 0.40243,
    "alpha_K": 0.33501,
    "gate_512": 0.71197,
}

DEFAULT_KIVI_PARAMS = {
    "c_loop": 0.21,
    "gamma_loop": 0.55,
    "c_q": 1.85,
    "gamma_q": 0.20,
    "alpha_b": 0.85,
}

MODEL_CATALOG = [
    {"name": "DeepSeek-R1-Distill-Qwen-1.5B", "N_B": 1.777, "kb_per_slot_bf16": 28.0},
    {"name": "DeepSeek-R1-Distill-Qwen-7B", "N_B": 7.616, "kb_per_slot_bf16": 56.0},
    {"name": "DeepSeek-R1-Distill-Llama-8B", "N_B": 8.030, "kb_per_slot_bf16": 128.0},
    {"name": "DeepSeek-R1-Distill-Qwen-14B", "N_B": 14.770, "kb_per_slot_bf16": 192.0},
    {"name": "DeepSeek-R1-Distill-Qwen-32B", "N_B": 32.764, "kb_per_slot_bf16": 256.0},
]


@dataclass
class InferencePlan:
    model: str
    N_B: float
    horizon_T: int
    samples_K: int
    kv_slots_M: int
    kv_bits_b: int
    vram_gb: float
    hbm_tb_read: float
    est_latency_s: float
    predicted_acc: float
    predicted_err: float


def kv_eff_ratio(bits: int) -> float:
    return 1.0 if bits >= 16 else (bits + 0.5) / 16.0


def moe_effective_params_b(
    n_total_B: float, n_active_B: float, num_experts: int, top_k: int, K: int
) -> float:
    """Expected active parameter count (billions) across K concurrent trajectories."""
    if num_experts <= 1 or top_k <= 0 or n_active_B >= n_total_B:
        return float(n_total_B)
    frac1 = float(top_k) / float(num_experts)
    n_routed = (n_total_B - n_active_B) / max(1e-9, 1.0 - frac1)
    n_shared = n_total_B - n_routed
    return float(n_shared + n_routed * (1.0 - (1.0 - frac1) ** max(1, K)))


def estimate_read_bytes(
    N_B: float,
    kb_slot: float,
    T_eff: float,
    K: int,
    M: int,
    b: int,
    prm_params_B: float = 0.0,
    n_active_B: float | None = None,
    num_experts: int = 0,
    top_k: int = 0,
    bytes_per_param: float = 2.0,
) -> float:
    """Estimated bytes read during generation."""
    n_eff_B = (
        moe_effective_params_b(N_B, n_active_B or N_B, num_experts, top_k, K)
        if num_experts > 1
        else N_B
    )
    weight_bytes = n_eff_B * 1e9 * bytes_per_param
    avg_kv_slots = min(float(M), 0.5 * T_eff)
    kv_bytes_per_step = avg_kv_slots * kb_slot * 1024.0 * kv_eff_ratio(b)
    decode_bytes = T_eff * (weight_bytes + K * kv_bytes_per_step)
    prm_bytes = 0.0
    if prm_params_B > 0.0 and K > 1:
        prm_bytes = K * (prm_params_B * 1e9 * 2.0 + T_eff * 56.0 * 1024.0)
    return decode_bytes + prm_bytes


def estimate_memory_bytes(N_B: float, kb_slot: float, K: int, M: int, b: int) -> float:
    weight_bytes = N_B * 1e9 * 2.0
    kv_bytes = K * M * kb_slot * 1024.0 * kv_eff_ratio(b)
    return weight_bytes + kv_bytes


def predict_error_5d(
    N_B: float,
    T: int,
    K: int,
    M: int,
    b: int,
    p_ntk: dict = DEFAULT_NTK_PARAMS,
    p_kivi: dict = DEFAULT_KIVI_PARAMS,
) -> float:
    gate = max(0.05, min(1.0, 1.0 - p_ntk["gate_512"] * (512.0 / T)))
    err_ntk = (
        p_ntk["E_inf"]
        + p_ntk["a_T"] * ((T / 512.0) ** (-p_ntk["alpha_T"]))
        + p_ntk["a_N"] * gate * (N_B ** (-p_ntk["alpha_N"])) * (K ** (-p_ntk["alpha_K"]))
    )
    # Quantization penalty relative to BF16 (minimal at b>=4, cliff at b=2)
    q_pen = (
        p_kivi["c_q"]
        * (N_B ** (-p_kivi["gamma_q"]))
        * ((2.0 ** (-2.0 * p_kivi["alpha_b"] * b)) - (2.0 ** (-2.0 * p_kivi["alpha_b"] * 16.0)))
    )
    # Planner adjustment for M in [512, 1024] & T >= 2048 & K == 1
    loop_bonus = 0.0
    if 512 <= M <= 1024 and T >= 2048 and K == 1:
        loop_bonus = 0.25 * p_kivi["c_loop"] * (N_B ** (-p_kivi["gamma_loop"]))
    return float(max(0.01, min(0.99, err_ntk + q_pen - loop_bonus)))


def recommend_5d_allocation(
    vram_gb: float = 80.0,
    max_hbm_tb: float = 100.0,
    hbm_bw_tb_s: float = 1.8,
    usable_vram_frac: float = 0.92,
    p_ntk: dict = DEFAULT_NTK_PARAMS,
) -> list[InferencePlan]:
    vram_budget = vram_gb * usable_vram_frac * (1024**3)
    hbm_budget = max_hbm_tb * (1024**4)
    plans: list[InferencePlan] = []

    for m in MODEL_CATALOG:
        for T in (512, 1024, 2048, 4096):
            # Empirical mean generated tokens ~ 0.65 * T at T=4096, ~0.88 * T at T=2048, ~T at T<=1024
            t_eff = T * (1.0 if T <= 1024 else (0.87 if T == 2048 else 0.65))
            for K in (1, 2, 4, 8):
                for M in sorted(set([512, 1024, min(2048, T), T])):
                    if M > T:
                        continue
                    for b in (16, 4, 3, 2):
                        v_bytes = estimate_memory_bytes(m["N_B"], m["kb_per_slot_bf16"], K, M, b)
                        if v_bytes > vram_budget:
                            continue
                        h_bytes = estimate_read_bytes(
                            m["N_B"], m["kb_per_slot_bf16"], t_eff, K, M, b
                        )
                        if h_bytes > hbm_budget:
                            continue
                        err = predict_error_5d(m["N_B"], T, K, M, b, p_ntk=p_ntk)
                        h_tb = h_bytes / (1024**4)
                        plans.append(
                            InferencePlan(
                                model=m["name"],
                                N_B=m["N_B"],
                                horizon_T=T,
                                samples_K=K,
                                kv_slots_M=M,
                                kv_bits_b=b,
                                vram_gb=round(v_bytes / (1024**3), 2),
                                hbm_tb_read=round(h_tb, 2),
                                est_latency_s=round(h_tb / hbm_bw_tb_s, 2),
                                predicted_acc=round(1.0 - err, 4),
                                predicted_err=round(err, 4),
                            )
                        )

    plans.sort(key=lambda p: (p.predicted_err, p.hbm_tb_read, p.vram_gb))
    return plans


def main():
    ap = argparse.ArgumentParser(description="5D Inference-Optimal (N, T, K, M, b) Allocator")
    ap.add_argument("--vram-gb", type=float, default=80.0)
    ap.add_argument("--hbm-tb", type=float, default=120.0)
    ap.add_argument("--bw-tb-s", type=float, default=1.8)
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()
    plans = recommend_5d_allocation(
        vram_gb=args.vram_gb, max_hbm_tb=args.hbm_tb, hbm_bw_tb_s=args.bw_tb_s
    )
    print(json.dumps([asdict(p) for p in plans[: args.top_k]], indent=2))


if __name__ == "__main__":
    main()
