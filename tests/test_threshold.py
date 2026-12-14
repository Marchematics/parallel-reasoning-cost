"""Check that the threshold equates reads under the same history model."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from report import expert_threshold  # noqa: E402


def test_sparse_break_even():
    path = ROOT / "summaries/vllm_math500_qwen3_30b_a3b/summary.json"
    data = json.loads(path.read_text())
    grid = data["ntk"]
    threshold = expert_threshold(data["arch"], grid["2048"]["mean_toks"], grid["4096"]["mean_toks"])
    assert round(threshold, 2) == 12.54


def test_invalid_routing():
    try:
        expert_threshold({"num_experts": 4, "num_experts_per_tok": 4}, 2, 4)
    except ValueError:
        return
    raise AssertionError("Dense routing has no expert threshold")
