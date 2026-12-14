"""Compare matched reasoning allowances using recorded stopping times."""

import argparse
import json
from math import comb
from pathlib import Path


def reads(arch, lengths):
    total = arch["n_total_params"]
    routed, miss = 0, 0
    if arch["is_moe"]:
        miss = 1 - arch["num_experts_per_tok"] / arch["num_experts"]
        routed = (total - arch["n_active_params"]) / miss
    previous = 0
    size = 0
    for i, stop in enumerate(sorted(lengths)):
        active = len(lengths) - i
        size += (stop - previous) * (total - routed * miss**active) * arch["bytes_per_param"]
        size += stop * (stop - 1) // 2 * arch["kv_bytes_per_slot"]
        previous = stop
    return size / 2**40


def compare(root):
    summary = json.loads((root / "summary.json").read_text())
    short = long = 0
    wins = losses = count = 0
    with (root / "rows_ntk.jsonl").open() as rows:
        for line in rows:
            data = json.loads(line)["horizons"]
            a, b = data["2048"], data["4096"]
            if len(a["tok_lens"]) < 8 or len(b["tok_lens"]) < 4:
                raise ValueError("Incomplete sample group")
            short += reads(summary["arch"], a["tok_lens"][:8])
            long += reads(summary["arch"], b["tok_lens"][:4])
            wins += b["maj_4"] > a["maj_8"]
            losses += b["maj_4"] < a["maj_8"]
            count += 1
    if not count or count != summary["n_ntk"]:
        raise ValueError("Incomplete question set")
    n = wins + losses
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1))
    print("Mean TiB (8 short, 4 long):", short / count, long / count)
    print("Long wins, losses, exact p:", wins, losses, min(1, 2 * tail / 2**n))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    compare(parser.parse_args().root)
