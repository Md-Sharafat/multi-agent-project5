import os
import json
import random
import statistics
import matplotlib.pyplot as plt
from environment import MinimumEffortGame
from agents.optimistic import OptimisticAgent
from agents.cautious import CautiousAgent
from agents.adaptive import AdaptiveAgent


def build_agent_group(composition_name, group_size):
    """Builds a group of size N (5, 10, or 15) according to the specified composition."""
    agents = []
    if composition_name == "All Optimistic":
        for i in range(1, group_size + 1):
            agents.append(OptimisticAgent(f"Opt_{i}"))
    elif composition_name == "All Cautious":
        for i in range(1, group_size + 1):
            agents.append(CautiousAgent(f"Caut_{i}"))
    elif composition_name == "All Adaptive":
        for i in range(1, group_size + 1):
            agents.append(AdaptiveAgent(f"Adap_{i}"))
    elif composition_name == "Mixed (40% Opt / 40% Adap / 20% Caut)":
        n_opt = max(1, round(group_size * 0.4))
        n_adap = max(1, round(group_size * 0.4))
        n_caut = max(1, group_size - n_opt - n_adap)
        for i in range(1, n_opt + 1):
            agents.append(OptimisticAgent(f"Opt_{i}"))
        for i in range(1, n_adap + 1):
            agents.append(AdaptiveAgent(f"Adap_{i}"))
        for i in range(1, n_caut + 1):
            agents.append(CautiousAgent(f"Caut_{i}"))
    return agents


def compute_normalized_efficiency(min_effort, min_scale=1, max_scale=7):
    """Project 5 Normalized Efficiency Index in [0, 1]."""
    return (min_effort - min_scale) / (max_scale - min_scale)


def run_single_trial(composition_name, group_size, num_rounds, seed, tremble_prob=0.05):
    """
    Runs one 50-round simulation with reproducible seeding and small behavioral
    tremble/random initialization (Project 5c) so independent runs differ.
    """
    rng = random.Random(seed)
    random.seed(seed)  # Ensures agents using global random() are also seeded reproducibly

    agents = build_agent_group(composition_name, group_size)
    game = MinimumEffortGame(group_size=group_size)

    min_effort_series = []
    mean_effort_series = []
    efficiency_series = []
    payoff_series = []

    for r in range(1, num_rounds + 1):
        current_efforts = {}
        for agent in agents:
            if r == 1:
                # Random initial anchor on Round 1 (Project 5c) weighted by agent archetype
                if isinstance(agent, OptimisticAgent):
                    effort = rng.choice([5, 6, 7])
                elif isinstance(agent, CautiousAgent):
                    effort = rng.choice([1, 2, 3])
                else:
                    effort = rng.randint(1, 7)
            else:
                effort = agent.choose_effort(game.history)
                # Occasional trembling-hand perturbation (5%) for stochastic realism
                if rng.random() < tremble_prob:
                    effort = max(1, min(7, effort + rng.choice([-1, 1])))

            current_efforts[agent.name] = effort

        round_res = game.calculate_payoffs(current_efforts)
        m = round_res["min_effort"]
        mean_e = sum(current_efforts.values()) / group_size
        eff_idx = compute_normalized_efficiency(m)
        mean_pay = sum(round_res["payoffs"].values()) / group_size

        min_effort_series.append(m)
        mean_effort_series.append(mean_e)
        efficiency_series.append(eff_idx)
        payoff_series.append(mean_pay)

    # Time to collapse (first round where m == 1 and stays 1) or stabilization
    collapse_round = None
    for idx in range(num_rounds):
        if all(x == 1 for x in min_effort_series[idx:]):
            collapse_round = idx + 1
            break

    return {
        "seed": seed,
        "avg_min_effort": statistics.mean(min_effort_series),
        "final_min_effort": min_effort_series[-1],
        "avg_efficiency": statistics.mean(efficiency_series),
        "final_efficiency": efficiency_series[-1],
        "avg_payoff": statistics.mean(payoff_series),
        "collapse_round": collapse_round,
        "min_effort_series": min_effort_series,
        "mean_effort_series": mean_effort_series,
        "efficiency_series": efficiency_series,
    }


def run_batch_experiments(num_runs=30, num_rounds=50, group_sizes=(5, 10, 15)):
    compositions = [
        "All Optimistic",
        "All Adaptive",
        "Mixed (40% Opt / 40% Adap / 20% Caut)",
        "All Cautious",
    ]

    all_experiments = []

    print(f"{'='*85}")
    print(f"PHASE 2 BATCH EXPERIMENT: {num_runs} Runs x {num_rounds} Rounds | Group Sizes: {list(group_sizes)}")
    print(f"{'='*85}")
    print(f"{'Composition':<38} | {'N':<3} | {'Min Effort (Mean±SD)':<21} | {'Efficiency':<10} | {'Avg Payoff':<10}")
    print("-" * 85)

    for N in group_sizes:
        for comp in compositions:
            trials = []
            for run_idx in range(num_runs):
                seed = 1000 * N + run_idx
                trial_data = run_single_trial(comp, N, num_rounds, seed=seed)
                trials.append(trial_data)

            min_effs = [t["avg_min_effort"] for t in trials]
            effs = [t["avg_efficiency"] for t in trials]
            pays = [t["avg_payoff"] for t in trials]

            mean_min = statistics.mean(min_effs)
            sd_min = statistics.stdev(min_effs) if len(min_effs) > 1 else 0.0
            mean_eff = statistics.mean(effs)
            mean_pay = statistics.mean(pays)

            # Compute average trajectory across all 30 runs for plotting
            avg_trajectory = [
                statistics.mean(t["min_effort_series"][r] for t in trials)
                for r in range(num_rounds)
            ]

            print(
                f"{comp:<38} | {N:<3} | {mean_min:>6.2f} ± {sd_min:<11.2f} | {mean_eff:>10.3f} | {mean_pay:>10.2f}"
            )

            all_experiments.append(
                {
                    "composition": comp,
                    "group_size": N,
                    "num_runs": num_runs,
                    "num_rounds": num_rounds,
                    "summary": {
                        "mean_min_effort": mean_min,
                        "sd_min_effort": sd_min,
                        "mean_efficiency": mean_eff,
                        "sd_efficiency": statistics.stdev(effs) if len(effs) > 1 else 0.0,
                        "mean_payoff": mean_pay,
                        "sd_payoff": statistics.stdev(pays) if len(pays) > 1 else 0.0,
                    },
                    "avg_min_effort_trajectory": avg_trajectory,
                    "trials": trials,
                }
            )

    os.makedirs("logs", exist_ok=True)
    out_path = "logs/phase2_batch_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_experiments, f, indent=2)
    print(f"\n[SUCCESS] Saved 30-run dataset to: {out_path}")

    plot_scaling_results(all_experiments, group_sizes, num_rounds)


def plot_scaling_results(all_experiments, group_sizes, num_rounds):
    fig, axes = plt.subplots(1, len(group_sizes), figsize=(15, 5), sharey=True)
    colors = {
        "All Optimistic": "#2ecc71",
        "All Adaptive": "#3498db",
        "Mixed (40% Opt / 40% Adap / 20% Caut)": "#9b59b6",
        "All Cautious": "#e74c3c",
    }

    for idx, N in enumerate(group_sizes):
        ax = axes[idx]
        subset = [e for e in all_experiments if e["group_size"] == N]
        for exp in subset:
            comp = exp["composition"]
            ax.plot(
                range(1, num_rounds + 1),
                exp["avg_min_effort_trajectory"],
                label=comp,
                color=colors.get(comp, "#333333"),
                linewidth=2,
            )
        ax.set_title(f"Group Size N = {N}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Round (1 to 50)")
        if idx == 0:
            ax.set_ylabel("Mean Group Minimum Effort (30 Runs)")
        ax.set_ylim(0.8, 7.2)
        ax.grid(True, linestyle="--", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    plt.suptitle(
        "Phase 2: Group Size Scaling & Equilibrium Convergence (30 Runs × 50 Rounds)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    os.makedirs("data", exist_ok=True)
    chart_path = "data/phase2_scaling_comparison.png"
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    print(f"[SUCCESS] Scaling chart saved to: {chart_path}")


if __name__ == "__main__":
    run_batch_experiments(num_runs=30, num_rounds=50, group_sizes=(5, 10, 15))