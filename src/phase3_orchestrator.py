import os
import re
import json
import statistics
import matplotlib.pyplot as plt
from environment import MinimumEffortGame
from agents.llm_agent import LLMAgent
from agents.cautious import CautiousAgent


def extract_announced_effort(message_text):
    """Extracts the primary target effort (1-7) stated in an agent's pre-round message."""
    matches = re.findall(r"\b([1-7])\b", message_text)
    if not matches:
        return None
    # Use the first explicit target effort mentioned (1-7)
    return int(matches[0])


def compute_normalized_efficiency(min_effort, min_scale=1, max_scale=7):
    return (min_effort - min_scale) / (max_scale - min_scale)


def run_llm_experiment(
    config_name,
    agents,
    num_runs=3,
    num_rounds=8,
    enable_communication=False,
    neutral_framing=True,
):
    print(f"\n{'='*78}")
    print(
        f"--- {config_name} | Runs: {num_runs} x {num_rounds} Rounds | "
        f"Comm: {enable_communication} | Neutral: {neutral_framing} ---"
    )
    print(f"{'='*78}")

    trials = []
    all_audit_logs = []

    for run_idx in range(num_runs):
        print(f"\n>> Run {run_idx + 1}/{num_runs}")
        # Re-instantiate fresh agents per run so memory/logs start clean
        fresh_agents = []
        for ag in agents:
            if isinstance(ag, LLMAgent):
                fresh_agents.append(
                    LLMAgent(
                        name=ag.name,
                        persona=ag.persona,
                        model=ag.model,
                        neutral_framing=neutral_framing,
                        group_size=len(agents),
                        num_thread=ag.num_thread,
                    )
                )
            else:
                fresh_agents.append(CautiousAgent(ag.name))

        game = MinimumEffortGame(group_size=len(fresh_agents))
        transcript = []
        min_effort_series = []
        efficiency_series = []
        payoff_series = []

        total_announcements = 0
        matched_announcements = 0

        for round_num in range(1, num_rounds + 1):
            chat_log = []
            announced_targets = {}

            # Phase A: Pre-Round Non-Binding Communication
            if enable_communication:
                for agent in fresh_agents:
                    if hasattr(agent, "send_message"):
                        msg = agent.send_message(game.history, chat_log)
                        chat_log.append(f"{agent.name}: {msg}")
                        target = extract_announced_effort(msg)
                        if target is not None:
                            announced_targets[agent.name] = target

            # Phase B: Simultaneous Effort Choice
            current_efforts = {}
            for agent in fresh_agents:
                if hasattr(agent, "send_message"):
                    eff = agent.choose_effort(
                        game.history,
                        chat_log=chat_log if enable_communication else None,
                    )
                else:
                    eff = agent.choose_effort(game.history)
                current_efforts[agent.name] = eff

                # Track Announcement-Action Consistency (Project 5 Special Focus)
                if agent.name in announced_targets:
                    total_announcements += 1
                    if eff == announced_targets[agent.name]:
                        matched_announcements += 1

            # Phase C: Payoff & Efficiency Calculation
            round_result = game.calculate_payoffs(current_efforts)
            m = round_result["min_effort"]
            eff_idx = compute_normalized_efficiency(m)
            mean_pay = sum(round_result["payoffs"].values()) / len(fresh_agents)

            min_effort_series.append(m)
            efficiency_series.append(eff_idx)
            payoff_series.append(mean_pay)

            print(
                f"  Round {round_num:02d} -> Min: {m} | Eff: {eff_idx:.2f} | "
                f"AvgPay: {mean_pay:+.2f} | Efforts: {current_efforts}"
            )

            transcript.append(
                {
                    "round": round_num,
                    "chat": chat_log,
                    "announced_targets": announced_targets,
                    "efforts": current_efforts,
                    "min_effort": m,
                    "normalized_efficiency": eff_idx,
                    "payoffs": round_result["payoffs"],
                }
            )

        # Collect full prompt/response audit logs (Requirement 9)
        for ag in fresh_agents:
            if hasattr(ag, "interaction_logs"):
                for entry in ag.interaction_logs:
                    entry["config"] = config_name
                    entry["run_id"] = run_idx + 1
                    all_audit_logs.append(entry)

        consistency_rate = (
            (matched_announcements / total_announcements) * 100
            if total_announcements > 0
            else None
        )

        trials.append(
            {
                "run_id": run_idx + 1,
                "avg_min_effort": statistics.mean(min_effort_series),
                "avg_efficiency": statistics.mean(efficiency_series),
                "avg_payoff": statistics.mean(payoff_series),
                "announcement_consistency_pct": consistency_rate,
                "min_effort_series": min_effort_series,
                "transcript": transcript,
            }
        )

    min_effs = [t["avg_min_effort"] for t in trials]
    effs = [t["avg_efficiency"] for t in trials]
    pays = [t["avg_payoff"] for t in trials]
    cons_vals = [
        t["announcement_consistency_pct"]
        for t in trials
        if t["announcement_consistency_pct"] is not None
    ]

    summary = {
        "mean_min_effort": statistics.mean(min_effs),
        "sd_min_effort": statistics.stdev(min_effs) if len(min_effs) > 1 else 0.0,
        "mean_efficiency": statistics.mean(effs),
        "sd_efficiency": statistics.stdev(effs) if len(effs) > 1 else 0.0,
        "mean_payoff": statistics.mean(pays),
        "sd_payoff": statistics.stdev(pays) if len(pays) > 1 else 0.0,
        "mean_consistency_pct": statistics.mean(cons_vals) if cons_vals else None,
    }

    print(
        f"\nSummary ({config_name}) -> Min Effort: {summary['mean_min_effort']:.2f} ± {summary['sd_min_effort']:.2f} | "
        f"Efficiency: {summary['mean_efficiency']:.3f} | Avg Payoff: {summary['mean_payoff']:+.2f}"
    )

    return (
        {
            "config": config_name,
            "communication": enable_communication,
            "neutral_framing": neutral_framing,
            "num_runs": num_runs,
            "num_rounds": num_rounds,
            "summary": summary,
            "avg_min_effort": summary["mean_min_effort"],
            "avg_payoff": summary["mean_payoff"],
            "trials": trials,
            # Keep first run transcript at top level for backward compatibility with dashboard
            "transcript": trials[0]["transcript"],
        },
        all_audit_logs,
    )


def generate_phase3_chart(results):
    labels = [r["config"] for r in results]
    min_efforts = [r["summary"]["mean_min_effort"] for r in results]
    sd_efforts = [r["summary"]["sd_min_effort"] for r in results]
    payoffs = [r["summary"]["mean_payoff"] for r in results]
    sd_payoffs = [r["summary"]["sd_payoff"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#3498db", "#2ecc71", "#9b59b6", "#f39c12"]

    bars1 = ax1.bar(
        labels, min_efforts, yerr=sd_efforts, capsize=5, color=colors[: len(results)], width=0.5
    )
    ax1.set_title("Mean Group Minimum Effort (± SD)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Effort Level (1 - 7)")
    ax1.set_ylim(0, 8)
    ax1.tick_params(axis="x", rotation=15)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, yval + 0.25, f"{yval:.2f}", ha="center", fontweight="bold")

    bars2 = ax2.bar(
        labels, payoffs, yerr=sd_payoffs, capsize=5, color=colors[: len(results)], width=0.5
    )
    ax2.set_title("Mean Payoff per Agent (± SD)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Payoff Score")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylim(min(min(payoffs) - 1.5, -1.5), 8)
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    for bar in bars2:
        yval = bar.get_height()
        offset = 0.25 if yval >= 0 else -0.55
        ax2.text(bar.get_x() + bar.get_width() / 2, yval + offset, f"{yval:+.2f}", ha="center", fontweight="bold")

    plt.suptitle("Phase 3: Controlled LLM Experiments & Prompt Robustness Check", fontsize=13, fontweight="bold")
    plt.tight_layout()

    os.makedirs("data", exist_ok=True)
    chart_path = "data/phase3_comparison.png"
    plt.savefig(chart_path, dpi=300)
    print(f"\n[SUCCESS] Phase 3 chart saved to: {chart_path}")


if __name__ == "__main__":
    # 3 independent runs x 8 rounds per condition balances statistical dispersion with local CPU runtime
    NUM_RUNS = 3
    NUM_ROUNDS = 8

    base_llm_group = [
        LLMAgent("LLM_Coop_1", persona="cooperative", num_thread=3),
        LLMAgent("LLM_Strat_2", persona="strategic", num_thread=3),
        LLMAgent("LLM_Strat_3", persona="strategic", num_thread=3),
        LLMAgent("LLM_Caut_4", persona="cautious", num_thread=3),
        LLMAgent("LLM_Caut_5", persona="cautious", num_thread=3),
    ]

    hybrid_group = [
        LLMAgent("LLM_Coop_1", persona="cooperative", num_thread=3),
        LLMAgent("LLM_Strat_2", persona="strategic", num_thread=3),
        LLMAgent("LLM_Strat_3", persona="strategic", num_thread=3),
        CautiousAgent("Rule_Caut_1"),
        CautiousAgent("Rule_Caut_2"),
    ]

    results = []
    audit_logs = []

    # 1. Neutral Framing, No Communication
    res1, logs1 = run_llm_experiment(
        "LLM Neutral (No Comm)",
        base_llm_group,
        num_runs=NUM_RUNS,
        num_rounds=NUM_ROUNDS,
        enable_communication=False,
        neutral_framing=True,
    )
    results.append(res1)
    audit_logs.extend(logs1)

    # 2. Neutral Framing, With Pre-Round Communication
    res2, logs2 = run_llm_experiment(
        "LLM Neutral (With Comm)",
        base_llm_group,
        num_runs=NUM_RUNS,
        num_rounds=NUM_ROUNDS,
        enable_communication=True,
        neutral_framing=True,
    )
    results.append(res2)
    audit_logs.extend(logs2)

    # 3. Hybrid Group (3 Neutral LLMs + 2 Rule-Based Cautious), With Communication
    res3, logs3 = run_llm_experiment(
        "Hybrid (LLM+Rule)",
        hybrid_group,
        num_runs=NUM_RUNS,
        num_rounds=NUM_ROUNDS,
        enable_communication=True,
        neutral_framing=True,
    )
    results.append(res3)
    audit_logs.extend(logs3)

    # 4. Robustness Check (Requirement 10): Named Game Prompt, With Communication
    res4, logs4 = run_llm_experiment(
        "Robustness: Named Game",
        base_llm_group,
        num_runs=NUM_RUNS,
        num_rounds=NUM_ROUNDS,
        enable_communication=True,
        neutral_framing=False,
    )
    results.append(res4)
    audit_logs.extend(logs4)

    os.makedirs("logs", exist_ok=True)
    with open("logs/phase3_transcripts.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open("logs/phase3_full_audit_logs.json", "w", encoding="utf-8") as f:
        json.dump(audit_logs, f, indent=2)

    print("\n[SUCCESS] Saved summary transcripts to: logs/phase3_transcripts.json")
    print(f"[SUCCESS] Saved {len(audit_logs)} full prompt/response audit records to: logs/phase3_full_audit_logs.json")

    print(f"\n{'='*88}")
    print("PHASE 3 CONTROLLED EXPERIMENTS & ROBUSTNESS SUMMARY")
    print(f"{'='*88}")
    print(f"{'Configuration':<25} | {'Min Effort':<14} | {'Efficiency':<10} | {'Avg Payoff':<12} | {'Promise Match':<13}")
    print("-" * 88)
    for r in results:
        s = r["summary"]
        cons = f"{s['mean_consistency_pct']:.1f}%" if s["mean_consistency_pct"] is not None else "N/A"
        print(
            f"{r['config']:<25} | {s['mean_min_effort']:.2f} ± {s['sd_min_effort']:.2f}   | "
            f"{s['mean_efficiency']:<10.3f} | {s['mean_payoff']:+6.2f} ± {s['sd_payoff']:.2f} | {cons:<13}"
        )

    generate_phase3_chart(results)