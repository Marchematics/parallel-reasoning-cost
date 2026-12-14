"""Print accuracy and read estimates, or the affine timing fit for a batch sweep."""

import argparse
import json
from pathlib import Path
from statistics import mean


def report(path):
    data = json.loads(path.read_text())
    print(data["model"])
    if "rows" in data:
        rows = data["rows"]
        x = [r["pred_step_hbm_gb"] for r in rows]
        y = [r["tpot_ms"] for r in rows]
        if len(x) < 2 or len(set(x)) == 1 or len(set(y)) == 1:
            raise ValueError("The timing fit requires variation in both reads and time")
        mx, my = mean(x), mean(y)
        slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)
        residual = sum((b - my - slope * (a - mx)) ** 2 for a, b in zip(x, y))
        print("R-squared:", round(1 - residual / sum((b - my) ** 2 for b in y), 4))
        print("K,GiB,ms,relative_time")
        for row in rows:
            print(
                row["k"], row["pred_step_hbm_gb"], row["tpot_ms"], row["tpot_ratio_vs_k1"], sep=","
            )
    elif "ntk" in data and "arch" in data:
        print("T,K,token_cap,mean_length,TiB,accuracy_pct")
        for cap, metrics in data["ntk"].items():
            for k, gib in metrics["hbm_gb_batched_k"].items():
                score = metrics["pass_1" if k == "1" else "maj_" + k]
                print(
                    cap,
                    k,
                    int(cap) * int(k),
                    round(metrics["mean_toks"], 2),
                    round(gib / 1024, 3),
                    round(100 * score, 3),
                    sep=",",
                )
    else:
        raise ValueError("Supply a batch or vLLM math summary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    for file in parser.parse_args().files:
        report(file)
