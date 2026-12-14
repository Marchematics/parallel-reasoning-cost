"""Checks for the inference planner."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from optimal_allocator import (
    estimate_memory_bytes,
    estimate_read_bytes,
    moe_effective_params_b,
    predict_error_5d,
    recommend_5d_allocation,
)


def test_sequential_dominates_shallow_parallel():
    # Equal total token budget: T=4096, K=1 vs T=512, K=8 on 1.5B
    e_seq = predict_error_5d(1.777, T=4096, K=1, M=4096, b=16)
    e_par = predict_error_5d(1.777, T=512, K=8, M=512, b=16)
    assert e_seq < e_par - 0.15, f"Expected deep sequential ({e_seq}) << shallow parallel ({e_par})"


def test_4bit_beats_2bit_cliff():
    e_4 = predict_error_5d(7.616, T=2048, K=1, M=1024, b=4)
    e_2 = predict_error_5d(7.616, T=2048, K=1, M=1024, b=2)
    assert e_4 < e_2, f"Expected 4-bit ({e_4}) < 2-bit cliff ({e_2})"


def test_vram_and_hbm_constraints_enforced():
    plans = recommend_5d_allocation(vram_gb=24.0, max_hbm_tb=60.0)
    assert len(plans) > 0
    for p in plans[:10]:
        assert p.vram_gb <= 24.0 * 0.92 + 0.05
        assert p.hbm_tb_read <= 60.0 + 0.05
        assert p.N_B < 14.0, "14B BF16 weights (>27GB) must not fit in 24GB VRAM"


def test_hbm_accounting_monotone():
    h1 = estimate_read_bytes(7.616, 56.0, 2000.0, K=1, M=512, b=4)
    h2 = estimate_read_bytes(7.616, 56.0, 2000.0, K=1, M=2048, b=16)
    assert h1 < h2
    v1 = estimate_memory_bytes(32.764, 256.0, K=8, M=512, b=4)
    v2 = estimate_memory_bytes(32.764, 256.0, K=8, M=4096, b=16)
    assert v1 < v2


def test_expert_union():
    # OLMoE-1B-7B: N_tot=6.919B, N_act=1.282B, E=64, k=8
    n1 = moe_effective_params_b(6.919, 1.282, num_experts=64, top_k=8, K=1)
    n8 = moe_effective_params_b(6.919, 1.282, num_experts=64, top_k=8, K=8)
    n32 = moe_effective_params_b(6.919, 1.282, num_experts=64, top_k=8, K=32)
    assert abs(n1 - 1.282) < 1e-6
    assert n1 < n8 < n32 < 6.919
    # Matched Dense model (N_bar = 1.282B) has strictly lower HBM at K=8 than Sparse MoE
    h_dense_k8 = estimate_read_bytes(1.282, 64.0, 2048.0, K=8, M=1024, b=16)
    h_moe_k8 = estimate_read_bytes(
        6.919, 64.0, 2048.0, K=8, M=1024, b=16, n_active_B=1.282, num_experts=64, top_k=8
    )
    assert h_moe_k8 > 2.5 * h_dense_k8


if __name__ == "__main__":
    test_sequential_dominates_shallow_parallel()
    test_4bit_beats_2bit_cliff()
    test_vram_and_hbm_constraints_enforced()
    test_hbm_accounting_monotone()
    test_expert_union()
    print("ALL_OPTIMAL_ALLOCATOR_TESTS_PASSED")
