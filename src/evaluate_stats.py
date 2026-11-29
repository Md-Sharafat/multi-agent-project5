import os
import json
import math
import statistics
from scipy import stats


def summarize_sample(values):
    n = len(values)
    mean_val = statistics.mean(values)
    sd_val = statistics.stdev(values) if n > 1 else 0.0
    se_val = sd_val / math.sqrt(n) if n > 0 else 0.0
    ci95 = 1.96 * se_val
    return {
        "n": n,
        "mean": round(mean_val, 4),
        "sd": round(sd_val, 4),
        "ci95_low": round(mean_val - ci95, 4),
        "ci95_high": round(mean_val + ci95, 4),
    }


def mann_whitney_with_effect_size(sample_a, sample_b):
    """
    Computes two-sided Mann-Whitney U test p-value and Rank-Biserial Correlation (r)
    as the non-parametric effect size: r = 1 - (2U) / (n1 * n2).
    """
    n1, n2 = len(sample_a), len(sample_b)
    if n1 == 0 or n2 == 0:
        return None
    u_stat, p_val = stats.mannwhitneyu(sample_a, sample_b, alternative="two-sided")
    # Rank-biserial correlation in [-1, 1]; positive means sample_a > sample_b
    rank_biserial_r = (2 * u_stat) / (n1 * n2) - 1
    abs_r = abs(rank_biserial_r)
    if abs_r >= 0.5:
        magnitude = "Large"
    elif abs_r >= 0.3:
        magnitude = "Medium"
    elif abs_r >= 0.1:
        magnitude = "Small"
    else:
        magnitude = "Negligible"

    return {
        "U_statistic": round(float(u_stat), 4),
        "p_value": round(float(p_val), 6),
        "significant_005": bool(p_val < 0.05),
        "rank_biserial_r": round(float(rank_biserial_r), 4),
        "effect_magnitude": magnitude,
    }


def evaluate_phase2(path="logs/phase2_batch_results.json"):
    if not os.path.exists(path):
        print(f"[SKIP] {path} not found.")
        return None

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("\n" + "=" * 92)
    print("PHASE 2 STATISTICAL EVALUATION (30 Runs x 50 Rounds — Group Size Scaling)")
    print("=" * 92)
    print(f"{'Composition':<38} | {'N':<3} | {'Efficiency Mean ± SD':<22} | {'95% CI':<18}")
    print("-" * 92)

    lookup = {}
    summary_rows = []
    for entry in data:
        comp = entry["composition"]
        n_agents = entry["group_size"]
        eff_vals = [t["avg_efficiency"] for t in entry["trials"]]
        pay_vals = [t["avg_payoff"] for t in entry["trials"]]
        lookup[(comp, n_agents)] = {"eff": eff_vals, "pay": pay_vals}

        s_eff = summarize_sample(eff_vals)
        print(
            f"{comp:<38} | {n_agents:<3} | {s_eff['mean']:.3f} ± {s_eff['sd']:.3f}          | "
            f"[{s_eff['ci95_low']:.3f}, {s_eff['ci95_high']:.3f}]"
        )
        summary_rows.append({"composition": comp, "group_size": n_agents, "efficiency_stats": s_eff})

    # Hypothesis Tests: Does scaling from N=5 to N=15 significantly reduce efficiency?
    print("\n--- Hypothesis Tests: Group Size Scaling Effect (N=5 vs. N=15 Efficiency) ---")
    scaling_tests = []
    for comp in ["All Optimistic", "All Adaptive", "Mixed (40% Opt / 40% Adap / 20% Caut)", "All Cautious"]:
        if (comp, 5) in lookup and (comp, 15) in lookup:
            res = mann_whitney_with_effect_size(lookup[(comp, 5)]["eff"], lookup[(comp, 15)]["eff"])
            print(
                f"{comp:<38} | U={res['U_statistic']:>6.1f} | p={res['p_value']:<8.5f} | "
                f"r={res['rank_biserial_r']:+.3f} ({res['effect_magnitude']})"
            )
            scaling_tests.append({"comparison": f"{comp}: N=5 vs N=15", **res})

    return {"summaries": summary_rows, "scaling_tests": scaling_tests}


def evaluate_phase3(path="logs/phase3_transcripts.json"):
    if not os.path.exists(path):
        print(f"[SKIP] {path} not found.")
        return None

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("\n" + "=" * 92)
    print("PHASE 3 STATISTICAL EVALUATION (LLM Communication, Hybrid & Prompt Robustness)")
    print("=" * 92)

    lookup = {}
    summary_rows = []
    for entry in data:
        cfg = entry["config"]
        # Use round-level observations across all runs for statistical power when run count is small
        round_effs = [
            compute_eff(r["min_effort"])
            for t in entry.get("trials", [{"transcript": entry["transcript"]}])
            for r in t["transcript"]
        ]
        round_pays = [
            statistics.mean(r["payoffs"].values())
            for t in entry.get("trials", [{"transcript": entry["transcript"]}])
            for r in t["transcript"]
        ]
        lookup[cfg] = {"eff": round_effs, "pay": round_pays}
        s_eff = summarize_sample(round_effs)
        s_pay = summarize_sample(round_pays)
        print(
            f"{cfg:<26} | n_rounds={s_eff['n']:<2} | Eff: {s_eff['mean']:.3f} ± {s_eff['sd']:.3f} | "
            f"Payoff: {s_pay['mean']:+.2f} ± {s_pay['sd']:.2f}"
        )
        summary_rows.append({"config": cfg, "efficiency_stats": s_eff, "payoff_stats": s_pay})

    pairs = [
        ("LLM Neutral (With Comm)", "LLM Neutral (No Comm)", "H1: Communication Effect on Payoff"),
        ("Hybrid (LLM+Rule)", "LLM Neutral (With Comm)", "H2: Hybrid vs. Pure LLM Payoff"),
        ("Robustness: Named Game", "LLM Neutral (With Comm)", "H3: Prompt Framing Sensitivity (Robustness)"),
    ]

    print("\n--- Pairwise Mann-Whitney U Tests (Payoff Distributions) ---")
    pairwise_tests = []
    for cfg_a, cfg_b, label in pairs:
        if cfg_a in lookup and cfg_b in lookup:
            res = mann_whitney_with_effect_size(lookup[cfg_a]["pay"], lookup[cfg_b]["pay"])
            print(
                f"{label:<44} | U={res['U_statistic']:>6.1f} | p={res['p_value']:<8.5f} | "
                f"r={res['rank_biserial_r']:+.3f} ({res['effect_magnitude']})"
            )
            pairwise_tests.append({"hypothesis": label, "A": cfg_a, "B": cfg_b, **res})

    return {"summaries": summary_rows, "pairwise_tests": pairwise_tests}


def compute_eff(min_effort):
    return (min_effort - 1) / 6.0


if __name__ == "__main__":
    p2_stats = evaluate_phase2()
    p3_stats = evaluate_phase3()

    os.makedirs("logs", exist_ok=True)
    with open("logs/statistical_evaluation.json", "w", encoding="utf-8") as f:
        json.dump({"phase2": p2_stats, "phase3": p3_stats}, f, indent=2)
    print("\n[SUCCESS] Full statistical test results saved to: logs/statistical_evaluation.json")