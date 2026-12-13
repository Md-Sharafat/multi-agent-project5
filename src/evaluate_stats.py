import os
import json
import numpy as np
from scipy import stats

PHASE2_PATH = "logs/phase2_batch_results.json"
PHASE3_PATH = "logs/phase3_transcripts.json"
OUTPUT_PATH = "logs/statistical_evaluation.json"


def load_json(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required log file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def descriptive_stats(values):
    """Compute Mean, SD, Median, IQR, and 95% CI for independent run-level observations."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    median = float(np.median(arr))
    iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25)) if n > 1 else 0.0

    if n > 1 and sd > 0:
        se = sd / np.sqrt(n)
        t_crit = stats.t.ppf(0.975, df=n - 1)
        ci_low = float(mean - t_crit * se)
        ci_high = float(mean + t_crit * se)
    else:
        ci_low, ci_high = mean, mean

    return {
        "n_runs": n,
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "median": round(median, 4),
        "iqr": round(iqr, 4),
        "ci_95": [round(ci_low, 4), round(ci_high, 4)],
    }


def mann_whitney_test(label, group_a_name, values_a, group_b_name, values_b, metric_name):
    """Two-sided Mann-Whitney U test with Rank-Biserial correlation r = 1 - (2U)/(n1*n2)."""
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    n1, n2 = len(a), len(b)

    u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
    # Rank-biserial correlation: +1 means all values in A > B; -1 means all values in A < B
    r_rb = float((2.0 * u_stat) / (n1 * n2) - 1.0)

    return {
        "Hypothesis / Test": label,
        "Metric": metric_name,
        "Group A": f"{group_a_name} (n={n1})",
        "Mean A": round(float(np.mean(a)), 3),
        "Group B": f"{group_b_name} (n={n2})",
        "Mean B": round(float(np.mean(b)), 3),
        "U": round(float(u_stat), 2),
        "p_value": round(float(p_val), 5),
        "Effect Size (r)": round(r_rb, 3),
        "Significant (alpha=0.05)": bool(p_val < 0.05),
    }


def extract_phase2_run_efficiencies(entry):
    """Extract independent run-level mean normalized efficiencies from a Phase 2 batch entry."""
    if "run_efficiencies" in entry:
        return entry["run_efficiencies"]
    if "trials" in entry:
        return [
            t.get("run_mean_efficiency", (t["avg_min_effort"] - 1.0) / 6.0)
            for t in entry["trials"]
        ]
    if "runs" in entry:
        out = []
        for run in entry["runs"]:
            if isinstance(run, dict) and "avg_min_effort" in run:
                out.append((run["avg_min_effort"] - 1.0) / 6.0)
            elif isinstance(run, list):
                out.append(float(np.mean([(m - 1.0) / 6.0 for m in run])))
        if out:
            return out
    raise KeyError(
        f"Could not locate run-level efficiencies in Phase 2 entry for {entry.get('composition')}"
    )


def evaluate_phase2(phase2_data):
    """Evaluate H1: Group Size Scaling (N=5 vs. N=10 vs. N=15) on independent runs."""
    descriptives = []
    by_comp_and_n = {}

    for entry in phase2_data:
        comp = entry["composition"]
        n_size = entry["group_size"]
        run_effs = extract_phase2_run_efficiencies(entry)
        by_comp_and_n[(comp, n_size)] = run_effs

        stats_dict = descriptive_stats(run_effs)
        stats_dict["composition"] = comp
        stats_dict["group_size"] = n_size
        descriptives.append(stats_dict)

    scaling_tests = []
    compositions = sorted(list({entry["composition"] for entry in phase2_data}))
    for comp in compositions:
        if (comp, 5) in by_comp_and_n and (comp, 15) in by_comp_and_n:
            test_res = mann_whitney_test(
                label=f"H1 Scaling ({comp}: N=5 vs N=15)",
                group_a_name="N=5",
                values_a=by_comp_and_n[(comp, 5)],
                group_b_name="N=15",
                values_b=by_comp_and_n[(comp, 15)],
                metric_name="Normalized Efficiency",
            )
            scaling_tests.append(test_res)

    return {
        "unit_of_analysis": "Independent simulation run mean (n=30 runs per configuration)",
        "descriptives": descriptives,
        "scaling_tests": scaling_tests,
    }


def evaluate_phase3(phase3_data):
    """Evaluate H2, H3a, H3b, and Prompt Robustness on independent run-level means."""
    by_cfg = {entry["config"]: entry for entry in phase3_data}
    descriptives = []

    for cfg, entry in by_cfg.items():
        trials = entry.get("trials", [])
        run_effs = [t["run_mean_efficiency"] for t in trials]
        run_pays = [t["run_mean_payoff"] for t in trials]

        eff_desc = descriptive_stats(run_effs)
        pay_desc = descriptive_stats(run_pays)
        descriptives.append(
            {
                "config": cfg,
                "hypothesis_role": entry.get("hypothesis_role", ""),
                "efficiency": eff_desc,
                "payoff": pay_desc,
                "mean_consistency_pct": entry.get("summary", {}).get("mean_consistency_pct"),
            }
        )

    pairwise_tests = []

    def add_pair(label, cfg_a, cfg_b):
        if cfg_a in by_cfg and cfg_b in by_cfg:
            trials_a = by_cfg[cfg_a]["trials"]
            trials_b = by_cfg[cfg_b]["trials"]

            pairwise_tests.append(
                mann_whitney_test(
                    label=label,
                    group_a_name=cfg_a,
                    values_a=[t["run_mean_efficiency"] for t in trials_a],
                    group_b_name=cfg_b,
                    values_b=[t["run_mean_efficiency"] for t in trials_b],
                    metric_name="Normalized Efficiency",
                )
            )
            pairwise_tests.append(
                mann_whitney_test(
                    label=label,
                    group_a_name=cfg_a,
                    values_a=[t["run_mean_payoff"] for t in trials_a],
                    group_b_name=cfg_b,
                    values_b=[t["run_mean_payoff"] for t in trials_b],
                    metric_name="Mean Payoff",
                )
            )

    # H2: Pre-round Cheap Talk Communication
    add_pair(
        "H2: Cheap Talk Effect",
        "LLM Neutral (With Comm)",
        "LLM Neutral (No Comm)",
    )

    # H3a: Hybrid Bottleneck Vulnerability (2 Rigid Rule Cautious Agents)
    add_pair(
        "H3a: Hybrid Bottleneck Vulnerability",
        "LLM Neutral (With Comm)",
        "Hybrid (LLM+Rule)",
    )

    # H3b: Controlled Effort-Drop (Exogenous Shock at Round 4)
    add_pair(
        "H3b: Controlled Shock Impact",
        "LLM Neutral (With Comm)",
        "Controlled Shock (Drop at R4)",
    )

    # Robustness Check: Neutral Framing vs. Named Textbook Game
    add_pair(
        "Robustness: Neutral vs. Named Game",
        "LLM Neutral (With Comm)",
        "Robustness: Named Game",
    )

    # Within-Condition Pre-Shock (R1-R3) vs. Post-Shock (R5-R8) Recovery Test
    shock_recovery_analysis = None
    shock_cfg = "Controlled Shock (Drop at R4)"
    if shock_cfg in by_cfg:
        shock_trials = by_cfg[shock_cfg]["trials"]
        pre_vals = [t["pre_shock_efficiency_r1_r3"] for t in shock_trials]
        post_vals = [t["post_shock_efficiency_r5_r8"] for t in shock_trials]
        w_stat, w_pval = stats.wilcoxon(pre_vals, post_vals, alternative="two-sided")
        shock_recovery_analysis = {
            "condition": shock_cfg,
            "n_runs": len(shock_trials),
            "pre_shock_mean_r1_r3": round(float(np.mean(pre_vals)), 4),
            "post_shock_mean_r5_r8": round(float(np.mean(post_vals)), 4),
            "wilcoxon_stat": round(float(w_stat), 4),
            "p_value": round(float(w_pval), 5),
            "recovered_to_pre_shock": bool(np.mean(post_vals) >= 0.9 * np.mean(pre_vals)),
        }

    return {
        "unit_of_analysis": "Independent simulation run mean (n=10 runs per configuration)",
        "descriptives": descriptives,
        "pairwise_tests": pairwise_tests,
        "shock_recovery_analysis": shock_recovery_analysis,
    }


def main():
    os.makedirs("logs", exist_ok=True)
    phase2_data = load_json(PHASE2_PATH)
    phase3_data = load_json(PHASE3_PATH)

    results = {
        "phase2": evaluate_phase2(phase2_data),
        "phase3": evaluate_phase3(phase3_data),
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"[SUCCESS] Statistical evaluation saved to: {OUTPUT_PATH}\n")
    print("=== PHASE 3 RUN-LEVEL HYPOTHESIS TESTS ===")
    for row in results["phase3"]["pairwise_tests"]:
        if row["Metric"] == "Normalized Efficiency":
            print(
                f"{row['Hypothesis / Test']:38s} | "
                f"{row['Mean A']:.3f} vs {row['Mean B']:.3f} | "
                f"U={row['U']:5.1f}, p={row['p_value']:.5f}, r={row['Effect Size (r)']:+.3f}"
            )


if __name__ == "__main__":
    main()