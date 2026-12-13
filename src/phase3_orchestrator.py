import os
import re
import json
import time
import random
import numpy as np
import matplotlib.pyplot as plt
from environment import MinimumEffortGame
from agents.llm_agent import LLMAgent
from agents.cautious import CautiousAgent

TRANSCRIPTS_PATH = "logs/phase3_transcripts.json"
AUDIT_LOGS_PATH = "logs/phase3_full_audit_logs.json"
CHART_PATH = "data/phase3_comparison.png"

NUM_RUNS = 10
NUM_ROUNDS = 8
BASE_SEED = 42


def extract_announced_target(message: str):
    """Extract the effort integer (1-7) stated in an agent's pre-round chat message."""
    if not message:
        return None
    matches = re.findall(r"\b([1-7])\b", message)
    if matches:
        return int(matches[-1])
    return None


def build_agent_group(group_type: str, neutral_framing: bool, seed: int):
    """Construct a fixed N=5 agent group with deterministic per-agent Ollama seeds."""
    if group_type == "pure_llm":
        return [
            LLMAgent("LLM_Coop_1", persona="cooperative", neutral_framing=neutral_framing, num_thread=3, seed=seed * 10 + 1),
            LLMAgent("LLM_Strat_2", persona="strategic", neutral_framing=neutral_framing, num_thread=3, seed=seed * 10 + 2),
            LLMAgent("LLM_Strat_3", persona="strategic", neutral_framing=neutral_framing, num_thread=3, seed=seed * 10 + 3),
            LLMAgent("LLM_Caut_4", persona="cautious", neutral_framing=neutral_framing, num_thread=3, seed=seed * 10 + 4),
            LLMAgent("LLM_Caut_5", persona="cautious", neutral_framing=neutral_framing, num_thread=3, seed=seed * 10 + 5),
        ]
    elif group_type == "hybrid":
        return [
            LLMAgent("LLM_Coop_1", persona="cooperative", neutral_framing=neutral_framing, num_thread=3, seed=seed * 10 + 1),
            LLMAgent("LLM_Strat_2", persona="strategic", neutral_framing=neutral_framing, num_thread=3, seed=seed * 10 + 2),
            LLMAgent("LLM_Strat_3", persona="strategic", neutral_framing=neutral_framing, num_thread=3, seed=seed * 10 + 3),
            CautiousAgent("Rule_Caut_1"),
            CautiousAgent("Rule_Caut_2"),
        ]
    else:
        raise ValueError(f"Unknown group_type: {group_type}")


def drain_agent_audit_logs(agents, config_name: str, run_id: int, seed: int, audit_logs: list):
    """Collect and clear interaction_logs from all LLM agents so no audit record is lost."""
    if audit_logs is None:
        return
    for agent in agents:
        if hasattr(agent, "interaction_logs") and agent.interaction_logs:
            for entry in agent.interaction_logs:
                record = dict(entry)
                record.update(
                    {
                        "config": config_name,
                        "run_id": run_id,
                        "seed": seed,
                    }
                )
                audit_logs.append(record)
            agent.interaction_logs.clear()


def run_single_trial(
    config_name: str,
    run_id: int,
    num_rounds: int,
    enable_comm: bool,
    neutral_framing: bool,
    group_type: str,
    shock_round: int = None,
    shock_agent: str = "LLM_Coop_1",
    shock_effort: int = 1,
    audit_logs: list = None,
):
    """Run one independent multi-round episode and return run-level metrics + transcript."""
    seed = BASE_SEED + run_id
    random.seed(seed)
    np.random.seed(seed)

    agents = build_agent_group(group_type, neutral_framing, seed=seed)
    game = MinimumEffortGame(group_size=len(agents))
    transcript = []

    consistency_matches = 0
    consistency_total = 0

    for r in range(1, num_rounds + 1):
        chat_log = []
        announced_targets = {}

        # 1. Pre-Round Non-Binding Communication ("Cheap Talk")
        if enable_comm:
            for agent in agents:
                if hasattr(agent, "send_message"):
                    msg = agent.send_message(game.history, chat_log)
                    chat_log.append(f"{agent.name}: {msg}")
                    target = extract_announced_target(msg)
                    if target is not None:
                        announced_targets[agent.name] = target

        # 2. Simultaneous Effort Choice
        efforts = {}
        for agent in agents:
            if hasattr(agent, "send_message"):
                chosen = agent.choose_effort(
                    game.history, chat_log=chat_log if enable_comm else None
                )
            else:
                chosen = agent.choose_effort(game.history)

            # Controlled Exogenous Shock Intervention (e.g., forced drop to 1 at Round 4)
            is_shocked = shock_round is not None and r == shock_round and agent.name == shock_agent
            if is_shocked:
                chosen = shock_effort

            efforts[agent.name] = chosen

            # Track announcement-action consistency (excluding forced shock override)
            if enable_comm and not is_shocked and agent.name in announced_targets:
                consistency_total += 1
                if chosen == announced_targets[agent.name]:
                    consistency_matches += 1

        # Drain full interaction_logs (communication + decision + fallbacks) for this round
        drain_agent_audit_logs(agents, config_name, run_id, seed, audit_logs)

        # 3. Payoff Resolution
        res = game.calculate_payoffs(efforts)
        m = res["min_effort"]
        norm_eff = (m - 1) / 6.0

        transcript.append(
            {
                "round": r,
                "shock_applied": shock_round is not None and r == shock_round,
                "chat": chat_log,
                "announced_targets": announced_targets,
                "efforts": efforts,
                "min_effort": m,
                "normalized_efficiency": norm_eff,
                "payoffs": res["payoffs"],
            }
        )

    # Compute independent run-level summary metrics
    min_efforts = [step["min_effort"] for step in transcript]
    efficiencies = [step["normalized_efficiency"] for step in transcript]
    all_payoffs = [p for step in transcript for p in step["payoffs"].values()]

    run_mean_min = float(np.mean(min_efforts))
    run_mean_eff = float(np.mean(efficiencies))
    run_mean_pay = float(np.mean(all_payoffs))
    run_consistency = (
        float(100.0 * consistency_matches / consistency_total)
        if consistency_total > 0
        else None
    )

    pre_eff = float(np.mean([s["normalized_efficiency"] for s in transcript if s["round"] < 4]))
    post_eff = float(np.mean([s["normalized_efficiency"] for s in transcript if s["round"] > 4]))

    return {
        "run_id": run_id,
        "seed": seed,
        "run_mean_min_effort": run_mean_min,
        "run_mean_efficiency": run_mean_eff,
        "run_mean_payoff": run_mean_pay,
        "run_consistency_pct": run_consistency,
        "pre_shock_efficiency_r1_r3": pre_eff,
        "post_shock_efficiency_r5_r8": post_eff,
        "transcript": transcript,
    }


def generate_comparison_chart(results: list):
    """Save a publication-ready bar chart comparing all Phase 3 conditions."""
    os.makedirs(os.path.dirname(CHART_PATH), exist_ok=True)

    labels = [r["config"] for r in results]
    eff_means = [r["summary"]["mean_efficiency"] for r in results]
    eff_sds = [r["summary"]["sd_efficiency"] for r in results]
    pay_means = [r["summary"]["mean_payoff"] for r in results]
    pay_sds = [r["summary"]["sd_payoff"] for r in results]

    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.bar(x, eff_means, yerr=eff_sds, capsize=5, color="#2b6cb0", alpha=0.9)
    ax1.set_title("Normalized Coordination Efficiency [0–1] (Run-Level Mean ± SD)")
    ax1.set_ylabel("Normalized Efficiency (m - 1) / 6")
    ax1.set_ylim(0, 1.05)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax2.bar(x, pay_means, yerr=pay_sds, capsize=5, color="#38a169", alpha=0.9)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_title("Mean Agent Payoff per Round (Run-Level Mean ± SD)")
    ax2.set_ylabel("Payoff U_i = 2m - e_i")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, ha="right")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(CHART_PATH, dpi=300)
    plt.close()
    print(f"[SUCCESS] Phase 3 chart saved to: {CHART_PATH}")


def main():
    os.makedirs("logs", exist_ok=True)

    # Original R1 Hypothesis Alignment:
    # H1: Communication improves coordination
    # H2: Larger groups experience more coordination failure (Phase 2)
    # H3: A single effort drop causes persistent low coordination
    conditions = [
        {
            "config": "LLM Neutral (No Comm)",
            "hypothesis_role": "H1_Baseline",
            "enable_comm": False,
            "neutral_framing": True,
            "group_type": "pure_llm",
            "shock_round": None,
        },
        {
            "config": "LLM Neutral (With Comm)",
            "hypothesis_role": "H1_Treatment_And_H3_Control",
            "enable_comm": True,
            "neutral_framing": True,
            "group_type": "pure_llm",
            "shock_round": None,
        },
        {
            "config": "Hybrid (LLM+Rule)",
            "hypothesis_role": "Aux_Bottleneck_Vulnerability",
            "enable_comm": True,
            "neutral_framing": True,
            "group_type": "hybrid",
            "shock_round": None,
        },
        {
            "config": "Controlled Shock (Drop at R4)",
            "hypothesis_role": "H3_Shock_Recovery",
            "enable_comm": True,
            "neutral_framing": True,
            "group_type": "pure_llm",
            "shock_round": 4,
        },
        {
            "config": "Robustness: Named Game",
            "hypothesis_role": "Robustness_Prompt_Framing",
            "enable_comm": True,
            "neutral_framing": False,
            "group_type": "pure_llm",
            "shock_round": None,
        },
    ]

    all_results = []
    all_audit_logs = []
    start_time = time.time()

    print(
        f"Starting Phase 3 Controlled LLM Experiments: "
        f"{len(conditions)} conditions x {NUM_RUNS} runs x {NUM_ROUNDS} rounds\n"
    )

    for cond in conditions:
        cfg = cond["config"]
        print(
            f"=== Condition: {cfg} | Comm: {cond['enable_comm']} | "
            f"Neutral: {cond['neutral_framing']} | Shock: {cond['shock_round']} ==="
        )
        trials = []

        for run_id in range(1, NUM_RUNS + 1):
            t0 = time.time()
            trial = run_single_trial(
                config_name=cfg,
                run_id=run_id,
                num_rounds=NUM_ROUNDS,
                enable_comm=cond["enable_comm"],
                neutral_framing=cond["neutral_framing"],
                group_type=cond["group_type"],
                shock_round=cond["shock_round"],
                audit_logs=all_audit_logs,
            )
            trials.append(trial)
            elapsed = time.time() - t0
            print(
                f"  Run {run_id:02d}/{NUM_RUNS} | Mean Min: {trial['run_mean_min_effort']:.2f} | "
                f"Eff: {trial['run_mean_efficiency']:.3f} | Payoff: {trial['run_mean_payoff']:+.2f} "
                f"({elapsed:.1f}s)"
            )

        run_mins = [t["run_mean_min_effort"] for t in trials]
        run_effs = [t["run_mean_efficiency"] for t in trials]
        run_pays = [t["run_mean_payoff"] for t in trials]
        run_cons = [t["run_consistency_pct"] for t in trials if t["run_consistency_pct"] is not None]
        pre_effs = [t["pre_shock_efficiency_r1_r3"] for t in trials]
        post_effs = [t["post_shock_efficiency_r5_r8"] for t in trials]

        summary = {
            "num_runs": NUM_RUNS,
            "num_rounds": NUM_ROUNDS,
            "mean_min_effort": float(np.mean(run_mins)),
            "sd_min_effort": float(np.std(run_mins, ddof=1)),
            "mean_efficiency": float(np.mean(run_effs)),
            "sd_efficiency": float(np.std(run_effs, ddof=1)),
            "mean_payoff": float(np.mean(run_pays)),
            "sd_payoff": float(np.std(run_pays, ddof=1)),
            "mean_consistency_pct": float(np.mean(run_cons)) if run_cons else None,
            "mean_pre_shock_efficiency": float(np.mean(pre_effs)),
            "mean_post_shock_efficiency": float(np.mean(post_effs)),
        }

        all_results.append(
            {
                "config": cfg,
                "hypothesis_role": cond["hypothesis_role"],
                "communication": cond["enable_comm"],
                "neutral_framing": cond["neutral_framing"],
                "shock_round": cond["shock_round"],
                "avg_min_effort": summary["mean_min_effort"],
                "avg_payoff": summary["mean_payoff"],
                "summary": summary,
                "trials": trials,
                "transcript": trials[0]["transcript"],
            }
        )
        print(
            f"--> Summary [{cfg}]: Eff = {summary['mean_efficiency']:.3f} ± {summary['sd_efficiency']:.3f}, "
            f"Payoff = {summary['mean_payoff']:+.2f} ± {summary['sd_payoff']:.2f}\n"
        )

    with open(TRANSCRIPTS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"[SUCCESS] Transcripts saved to: {TRANSCRIPTS_PATH}")

    with open(AUDIT_LOGS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_audit_logs, f, indent=2)
    print(f"[SUCCESS] Audit logs saved to: {AUDIT_LOGS_PATH} ({len(all_audit_logs)} records)")

    generate_comparison_chart(all_results)
    print(f"Total Phase 3 runtime: {(time.time() - start_time) / 60:.1f} minutes.")


if __name__ == "__main__":
    main()