"""Fit the dense model and compare decisions at five traffic budgets."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent


def load_json_if(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def fit_model_a(N, T, K, E):
    def pred(th, n, t, k):
        e_inf, a_t, al_t, a_n, al_n, al_k = th
        return e_inf + a_t * ((t / 512.0) ** (-al_t)) + a_n * (n ** (-al_n)) * (k ** (-al_k))

    res = least_squares(
        lambda th: pred(th, N, T, K) - E,
        x0=[0.05, 0.42, 0.80, 0.18, 0.25, 0.20],
        bounds=([0.0, 0.01, 0.1, 0.01, 0.02, 0.0], [0.35, 1.0, 2.5, 1.0, 1.0, 1.0]),
    )
    return res.x, pred


def fit_model_b(N, T, K, E):
    def pred(th, n, t, k):
        e_inf, a_t, al_t, a_n, al_n, al_k, g = th
        gate = np.clip(1.0 - g * (512.0 / t), 0.05, 1.0)
        return e_inf + a_t * ((t / 512.0) ** (-al_t)) + a_n * gate * (n ** (-al_n)) * (k ** (-al_k))

    res = least_squares(
        lambda th: pred(th, N, T, K) - E,
        x0=[0.02, 0.48, 0.65, 0.20, 0.38, 0.30, 0.72],
        bounds=([0.0, 0.01, 0.1, 0.01, 0.02, 0.0, 0.0], [0.35, 1.0, 2.5, 1.0, 1.0, 1.0, 0.98]),
    )
    return res.x, pred


def metrics_from_err(obs_e, hat_e, k_params: int):
    n = len(obs_e)
    rss = float(np.sum((obs_e - hat_e) ** 2))
    rmse = math.sqrt(rss / n)
    mae = float(np.mean(np.abs(obs_e - hat_e)))
    ss_tot = float(np.sum((obs_e - obs_e.mean()) ** 2))
    r2 = 1.0 - rss / max(ss_tot, 1e-12)
    aic = n * math.log(max(rss / n, 1e-12)) + 2 * k_params
    bic = n * math.log(max(rss / n, 1e-12)) + k_params * math.log(n)
    return {
        "n": n,
        "k_params": k_params,
        "r2": round(r2, 5),
        "rmse_pp": round(rmse * 100.0, 2),
        "mae_pp": round(mae * 100.0, 2),
        "aic": round(aic, 2),
        "bic": round(bic, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "summaries")
    folder = parser.parse_args().input
    qwen_specs = [("1.5B", "r1_1p5b"), ("7B", "r1_7b"), ("14B", "r1_14b"), ("32B", "r1_32b")]
    pts = []
    for lbl, jn in qwen_specs:
        s = load_json_if(folder / jn / "summary.json")
        if not s:
            raise FileNotFoundError(folder / jn / "summary.json")
        N = s["n_params"] / 1e9
        for T_str, v in s["ntk"].items():
            T = float(T_str)
            t_eff = float(v["mean_toks"])
            for K, k_key in [(1, "pass_1"), (2, "maj_2"), (4, "maj_4"), (8, "maj_8")]:
                hbm_tb = (
                    t_eff
                    * (s["weight_bytes"] + K * 0.5 * t_eff * s["kv_bytes_per_slot"])
                    / (1024**4)
                )
                pts.append(
                    {
                        "scale": lbl,
                        "N_B": N,
                        "T": T,
                        "K": float(K),
                        "err": 1.0 - float(v[k_key]),
                        "acc": float(v[k_key]),
                        "hbm_tb": hbm_tb,
                    }
                )

    N = np.array([p["N_B"] for p in pts])
    T = np.array([p["T"] for p in pts])
    K = np.array([p["K"] for p in pts])
    E = np.array([p["err"] for p in pts])

    th_a, fn_a = fit_model_a(N, T, K, E)
    th_b, fn_b = fit_model_b(N, T, K, E)
    m_a = metrics_from_err(E, fn_a(th_a, N, T, K), k_params=6)
    m_b = metrics_from_err(E, fn_b(th_b, N, T, K), k_params=7)

    # 2. Leave-One-Scale-Out (LOSO) across all 4 Qwen scales
    loso = {}
    for hold_lbl, _ in qwen_specs:
        tr = [i for i, p in enumerate(pts) if p["scale"] != hold_lbl]
        te = [i for i, p in enumerate(pts) if p["scale"] == hold_lbl]
        if not te:
            continue
        th_cv, fn_cv = fit_model_b(N[tr], T[tr], K[tr], E[tr])
        eh_te = fn_cv(th_cv, N[te], T[te], K[te])
        obs_acc = 1.0 - E[te]
        pred_acc = 1.0 - eh_te
        loso[hold_lbl] = {
            "n_test": len(te),
            "mae_pp": round(float(np.mean(np.abs(pred_acc - obs_acc))) * 100.0, 2),
            "rmse_pp": round(float(np.sqrt(np.mean((pred_acc - obs_acc) ** 2))) * 100.0, 2),
            "mre_pct": round(float(np.mean(np.abs(pred_acc - obs_acc) / obs_acc)) * 100.0, 2),
            "r2": round(
                float(
                    1.0
                    - np.sum((obs_acc - pred_acc) ** 2) / np.sum((obs_acc - obs_acc.mean()) ** 2)
                ),
                4,
            ),
        }

    cross_arch = {}
    for lbl, jn in [("Llama-8B", "r1_llama8b")]:
        s = load_json_if(folder / jn / "summary.json")
        if not s:
            raise FileNotFoundError(folder / jn / "summary.json")
        n_b = s["n_params"] / 1e9
        obs_l, pred_l = [], []
        for T_str, v in s["ntk"].items():
            for K_val, k_key in [(1, "pass_1"), (2, "maj_2"), (4, "maj_4"), (8, "maj_8")]:
                if k_key in v:
                    obs_l.append(float(v[k_key]))
                    pred_l.append(1.0 - float(fn_b(th_b, n_b, float(T_str), float(K_val))))
        oa, pa = np.array(obs_l), np.array(pred_l)
        cross_arch[lbl] = {
            "n_test": len(oa),
            "mae_pp": round(float(np.mean(np.abs(pa - oa))) * 100.0, 2),
            "rmse_pp": round(float(np.sqrt(np.mean((pa - oa) ** 2))) * 100.0, 2),
            "r2": round(float(1.0 - np.sum((oa - pa) ** 2) / np.sum((oa - oa.mean()) ** 2)), 4),
        }

    regret_rows = []
    for budget_tb in (15.0, 30.0, 60.0, 120.0, 240.0):
        feas = [p for p in pts if p["hbm_tb"] <= budget_tb]
        if not feas:
            continue
        oracle_best = max(feas, key=lambda x: x["acc"])
        law_choice = min(feas, key=lambda x: float(fn_b(th_b, x["N_B"], x["T"], x["K"])))
        # Naive baseline 1: Largest feasible model at Pass@1 (K=1)
        k1_feas = [p for p in feas if int(p["K"]) == 1]
        max_n_pass1 = max(k1_feas, key=lambda x: (x["N_B"], x["T"])) if k1_feas else law_choice
        # Naive baseline 2: Shallow Maj@8 (T=512, K=8) largest feasible model
        shallow_m8 = [p for p in feas if int(p["T"]) == 512 and int(p["K"]) == 8]
        best_shallow = max(shallow_m8, key=lambda x: x["N_B"]) if shallow_m8 else law_choice
        regret_rows.append(
            {
                "budget_hbm_tb": budget_tb,
                "oracle_best": f"{oracle_best['scale']} T={int(oracle_best['T'])} K={int(oracle_best['K'])} ({oracle_best['acc'] * 100:.1f}%)",
                "law_selected": f"{law_choice['scale']} T={int(law_choice['T'])} K={int(law_choice['K'])} ({law_choice['acc'] * 100:.1f}%)",
                "law_regret_pp": round((oracle_best["acc"] - law_choice["acc"]) * 100.0, 2),
                "naive_maxN_pass1_regret_pp": round(
                    (oracle_best["acc"] - max_n_pass1["acc"]) * 100.0, 2
                ),
                "naive_shallow_maj8_regret_pp": round(
                    (oracle_best["acc"] - best_shallow["acc"]) * 100.0, 2
                ),
            }
        )

    out = {
        "coefficients": th_b.tolist(),
        "schema": "bootstrap-loso-regret-v1",
        "model_selection": {
            "model_a_additive_uncoupled": m_a,
            "model_b_horizon_gated_coupled": m_b,
            "delta_aic": round(m_b["aic"] - m_a["aic"], 2),
            "delta_bic": round(m_b["bic"] - m_a["bic"], 2),
        },
        "leave_one_scale_out_qwen": loso,
        "cross_architecture_zero_shot": cross_arch,
        "iso_hbm_decision_regret": regret_rows,
    }
    out_path = Path("fit.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print("=== MODEL SELECTION ===")
    print("  Model A:", m_a)
    print(
        "  Model B:",
        m_b,
        f"dAIC={out['model_selection']['delta_aic']}, dBIC={out['model_selection']['delta_bic']}",
    )
    print("=== LOSO (4 Qwen Scales) ===")
    for k, v in loso.items():
        print(f"  Held-out {k}: MAE={v['mae_pp']} pp, MRE={v['mre_pct']}%, R2={v['r2']}")
    print("=== ISO-HBM DECISION REGRET ===")
    for r in regret_rows:
        print(
            f"  <= {r['budget_hbm_tb']:5.1f} TiB: Law regret={r['law_regret_pp']:4.2f} pp vs MaxN-Pass@1={r['naive_maxN_pass1_regret_pp']:5.2f} pp vs Shallow-Maj@8={r['naive_shallow_maj8_regret_pp']:5.2f} pp | picked {r['law_selected']}"
        )


if __name__ == "__main__":
    main()
