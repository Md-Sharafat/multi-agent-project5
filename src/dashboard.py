import os
import json
import numpy as np
import pandas as pd
import streamlit as st
from environment import MinimumEffortGame
from agents.llm_agent import LLMAgent
from agents.cautious import CautiousAgent

st.set_page_config(
    page_title="WK2616 Project 5 | Minimum-Effort Coordination Dashboard",
    layout="wide",
)

st.title("Minimum-Effort Coordination Game: Multi-Agent Dashboard")
st.caption(
    "WK2616 Multi-Agent Systems (Project 5) — Equilibrium Selection, Group Scaling (N=5,10,15), "
    "Cheap Talk, Shock Recovery & Statistical Validation"
)

PHASE2_PATH = "logs/phase2_batch_results.json"
PHASE3_PATH = "logs/phase3_transcripts.json"
STATS_PATH = "logs/statistical_evaluation.json"
AUDIT_PATH = "logs/phase3_full_audit_logs.json"


def load_json(path, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


phase2_data = load_json(PHASE2_PATH, [])
phase3_data = load_json(PHASE3_PATH, [])
stats_data = load_json(STATS_PATH, {})
audit_data = load_json(AUDIT_PATH, [])

# --- SIDEBAR CONTROLS ---
st.sidebar.header("Simulation & Demo Controls")
mode = st.sidebar.radio("Data Source", ["Saved Experiment Logs", "Run Live Demo (Fast)"])

if mode == "Run Live Demo (Fast)":
    st.sidebar.subheader("Live Run Settings")
    demo_rounds = st.sidebar.slider("Number of Rounds", min_value=2, max_value=6, value=3)
    enable_comm = st.sidebar.checkbox("Enable Pre-Round Communication", value=True)
    neutral_prompt = st.sidebar.checkbox("Use Neutral Framing (No Game Name)", value=True)
    group_type = st.sidebar.selectbox(
        "Group Composition", ["5 Mixed LLMs", "Hybrid (3 LLMs + 2 Rule Cautious)"]
    )

    if st.sidebar.button("Run Simulation", type="primary"):
        if group_type == "5 Mixed LLMs":
            agents = [
                LLMAgent("LLM_Coop_1", persona="cooperative", neutral_framing=neutral_prompt, num_thread=3, seed=101),
                LLMAgent("LLM_Strat_2", persona="strategic", neutral_framing=neutral_prompt, num_thread=3, seed=102),
                LLMAgent("LLM_Strat_3", persona="strategic", neutral_framing=neutral_prompt, num_thread=3, seed=103),
                LLMAgent("LLM_Caut_4", persona="cautious", neutral_framing=neutral_prompt, num_thread=3, seed=104),
                LLMAgent("LLM_Caut_5", persona="cautious", neutral_framing=neutral_prompt, num_thread=3, seed=105),
            ]
        else:
            agents = [
                LLMAgent("LLM_Coop_1", persona="cooperative", neutral_framing=neutral_prompt, num_thread=3, seed=101),
                LLMAgent("LLM_Strat_2", persona="strategic", neutral_framing=neutral_prompt, num_thread=3, seed=102),
                LLMAgent("LLM_Strat_3", persona="strategic", neutral_framing=neutral_prompt, num_thread=3, seed=103),
                CautiousAgent("Rule_Caut_1"),
                CautiousAgent("Rule_Caut_2"),
            ]

        game = MinimumEffortGame(group_size=len(agents))
        transcript = []
        progress = st.progress(0, text="Running agents...")

        for r in range(1, demo_rounds + 1):
            chat_log = []
            if enable_comm:
                for agent in agents:
                    if hasattr(agent, "send_message"):
                        msg = agent.send_message(game.history, chat_log)
                        chat_log.append(f"{agent.name}: {msg}")

            efforts = {}
            for agent in agents:
                if hasattr(agent, "send_message"):
                    efforts[agent.name] = agent.choose_effort(
                        game.history, chat_log=chat_log if enable_comm else None
                    )
                else:
                    efforts[agent.name] = agent.choose_effort(game.history)

            res = game.calculate_payoffs(efforts)
            m = res["min_effort"]
            transcript.append(
                {
                    "round": r,
                    "chat": chat_log,
                    "announced_targets": {},
                    "efforts": efforts,
                    "min_effort": m,
                    "normalized_efficiency": (m - 1) / 6.0,
                    "payoffs": res["payoffs"],
                }
            )
            progress.progress(r / demo_rounds, text=f"Completed Round {r}/{demo_rounds}")

        avg_min = sum(x["min_effort"] for x in transcript) / demo_rounds
        all_pay = [p for x in transcript for p in x["payoffs"].values()]
        avg_pay = sum(all_pay) / len(all_pay)

        live_entry = {
            "config": f"Live: {group_type} ({'Comm' if enable_comm else 'No Comm'})",
            "communication": enable_comm,
            "neutral_framing": neutral_prompt,
            "avg_min_effort": avg_min,
            "avg_payoff": avg_pay,
            "summary": {
                "mean_min_effort": avg_min,
                "sd_min_effort": 0.0,
                "mean_efficiency": (avg_min - 1) / 6.0,
                "mean_payoff": avg_pay,
                "sd_payoff": 0.0,
                "mean_consistency_pct": None,
            },
            "trials": [{"run_id": 1, "transcript": transcript}],
            "transcript": transcript,
        }
        st.session_state["live_result"] = live_entry

    if "live_result" in st.session_state:
        phase3_data = [st.session_state["live_result"]] + phase3_data

# --- MAIN TABS ---
tab1, tab2, tab3 = st.tabs(
    [
        "1. LLM Coordination, Shock & Chat Inspector",
        "2. Group Size Scaling (N=5, 10, 15)",
        "3. Statistical Validation & Audit Logs",
    ]
)

# ==============================================================================
# TAB 1: PHASE 3 LLM EXPERIMENTS & ROUND INSPECTOR
# ==============================================================================
with tab1:
    if not phase3_data:
        st.warning(
            "No saved Phase 3 logs found in `logs/phase3_transcripts.json`. "
            "Run `python src/phase3_orchestrator.py` or use 'Run Live Demo (Fast)' in the sidebar."
        )
    else:
        sel_col1, sel_col2 = st.columns([2, 1])
        with sel_col1:
            config_names = [r["config"] for r in phase3_data]
            selected_config = st.selectbox("Select Phase 3 Condition to Inspect", config_names)
            selected_run = next(r for r in phase3_data if r["config"] == selected_config)

        trials = selected_run.get("trials", [{"run_id": 1, "transcript": selected_run["transcript"]}])
        with sel_col2:
            run_ids = [t["run_id"] for t in trials]
            selected_run_id = st.selectbox(
                "Select Independent Run", run_ids, format_func=lambda x: f"Run {x} of {len(run_ids)}"
            )

        active_trial = next(t for t in trials if t["run_id"] == selected_run_id)
        transcript = active_trial["transcript"]

        summary = selected_run.get("summary", {})
        mean_min = summary.get("mean_min_effort", selected_run["avg_min_effort"])
        mean_eff = summary.get("mean_efficiency", (mean_min - 1) / 6.0)
        mean_pay = summary.get("mean_payoff", selected_run["avg_payoff"])
        cons_pct = summary.get("mean_consistency_pct", None)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Avg Group Min Effort", f"{mean_min:.2f} / 7.00")
        col2.metric("Normalized Efficiency [0–1]", f"{mean_eff:.3f}")
        col3.metric("Avg Payoff per Agent", f"{mean_pay:+.2f}")
        col4.metric(
            "Announcement-Action Match",
            f"{cons_pct:.1f}%" if cons_pct is not None else "N/A (No Comm)",
        )

        st.divider()

        if len(phase3_data) > 1:
            st.subheader("Cross-Condition Comparison (All Runs)")
            comp_df = pd.DataFrame(
                [
                    {
                        "Configuration": r["config"],
                        "Framing": "Neutral" if r.get("neutral_framing", True) else "Named Game",
                        "Communication": "Yes" if r["communication"] else "No",
                        "Mean Min Effort": round(r["summary"]["mean_min_effort"], 2),
                        "Normalized Efficiency": round(r["summary"]["mean_efficiency"], 3),
                        "Mean Payoff": round(r["summary"]["mean_payoff"], 2),
                    }
                    for r in phase3_data
                ]
            )
            c1, c2 = st.columns([1.2, 1.3])
            with c1:
                st.dataframe(comp_df, use_container_width=True, hide_index=True)
            with c2:
                st.bar_chart(
                    comp_df.set_index("Configuration")[["Mean Min Effort", "Mean Payoff"]],
                    stack=False,
                )

            # Dedicated H3 Shock vs. No-Shock Trajectory Chart
            by_cfg_map = {r["config"]: r for r in phase3_data}
            if "Controlled Shock (Drop at R4)" in by_cfg_map and "LLM Neutral (With Comm)" in by_cfg_map:
                st.subheader("H3: Controlled Effort-Drop Recovery (Round-by-Round Efficiency, n=10 Runs)")
                shock_trials = by_cfg_map["Controlled Shock (Drop at R4)"].get("trials", [])
                ctrl_trials = by_cfg_map["LLM Neutral (With Comm)"].get("trials", [])
                if shock_trials and ctrl_trials:
                    num_r = len(shock_trials[0]["transcript"])
                    traj_rows = []
                    for r_idx in range(num_r):
                        s_eff = float(np.mean([t["transcript"][r_idx]["normalized_efficiency"] for t in shock_trials]))
                        c_eff = float(np.mean([t["transcript"][r_idx]["normalized_efficiency"] for t in ctrl_trials]))
                        traj_rows.append(
                            {
                                "Round": r_idx + 1,
                                "Controlled Shock (Drop at R4)": round(s_eff, 3),
                                "No-Shock Control (With Comm)": round(c_eff, 3),
                            }
                        )
                    st.line_chart(pd.DataFrame(traj_rows).set_index("Round"))

            st.divider()

        st.subheader(f"Round-by-Round Effort & Payoff Dynamics (Run {selected_run_id})")
        effort_rows = []
        payoff_rows = []
        for r in transcript:
            e_row = {"Round": r["round"], "Group Min (m)": r["min_effort"]}
            e_row.update(r["efforts"])
            effort_rows.append(e_row)

            p_row = {"Round": r["round"]}
            p_row.update(r["payoffs"])
            payoff_rows.append(p_row)

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.markdown("**Agent Efforts vs. Group Minimum ($m$)**")
            st.line_chart(pd.DataFrame(effort_rows).set_index("Round"))
        with chart_col2:
            st.markdown("**Agent Payoffs per Round ($U_i = 2m - e_i$)**")
            st.line_chart(pd.DataFrame(payoff_rows).set_index("Round"))

        st.divider()

        st.subheader("Round-by-Round Decision & Negotiation Inspector")
        round_choice = st.slider(
            "Inspect Specific Round", min_value=1, max_value=len(transcript), value=1
        )
        round_data = transcript[round_choice - 1]
        announced = round_data.get("announced_targets", {})

        left_col, right_col = st.columns([1.2, 1])
        with left_col:
            st.markdown(f"**Pre-Round Negotiation Chat (Round {round_choice})**")
            if round_data["chat"]:
                for line in round_data["chat"]:
                    speaker, _, text = line.partition(":")
                    with st.chat_message("assistant" if "LLM" in speaker else "user"):
                        st.markdown(f"**{speaker.strip()}:** {text.strip()}")
            else:
                st.info("Communication was disabled for this condition (or agents were rule-based).")

        with right_col:
            st.markdown(f"**Locked-In Decisions & Payoffs (Round {round_choice})**")
            st.info(
                f"Group Minimum ($m$): **{round_data['min_effort']}** | "
                f"Normalized Efficiency: **{(round_data['min_effort'] - 1) / 6.0:.2f}**"
            )
            decision_rows = []
            for agent_name, eff in round_data["efforts"].items():
                pay = round_data["payoffs"][agent_name]
                spoken = announced.get(agent_name, "—")
                if spoken != "—":
                    promise_status = "Kept Promise" if eff == spoken else f"Deviated (Said {spoken})"
                else:
                    promise_status = "N/A"
                outcome = (
                    "Bottleneck (Set Min)"
                    if eff == round_data["min_effort"]
                    else ("Over-committed (Loss)" if pay < 0 else "Coordinated")
                )
                decision_rows.append(
                    {
                        "Agent": agent_name,
                        "Chat Promise": spoken,
                        "Chosen Effort": eff,
                        "Promise Check": promise_status,
                        "Payoff": f"{pay:+d}",
                        "Outcome": outcome,
                    }
                )
            st.dataframe(pd.DataFrame(decision_rows), use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: PHASE 2 GROUP SIZE SCALING (30 RUNS x 50 ROUNDS)
# ==============================================================================
with tab2:
    st.subheader("Phase 2 Baseline (H2): Group Size Scaling Effect (30 Runs × 50 Rounds)")
    if not phase2_data:
        st.warning("No Phase 2 batch logs found. Run `python src/orchestrator.py` first.")
    else:
        available_sizes = sorted(list({d["group_size"] for d in phase2_data}))
        selected_n = st.radio(
            "Select Group Size (N)",
            available_sizes,
            horizontal=True,
            format_func=lambda n: f"N = {n} Agents",
        )

        subset_n = [d for d in phase2_data if d["group_size"] == selected_n]

        p2_table = pd.DataFrame(
            [
                {
                    "Agent Composition": d["composition"],
                    "Group Size (N)": d["group_size"],
                    "Mean Min Effort": f"{d['summary']['mean_min_effort']:.2f} ± {d['summary']['sd_min_effort']:.2f}",
                    "Normalized Efficiency": round(d["summary"]["mean_efficiency"], 3),
                    "Mean Payoff": f"{d['summary']['mean_payoff']:+.2f}",
                }
                for d in subset_n
            ]
        )
        st.dataframe(p2_table, use_container_width=True, hide_index=True)

        st.markdown(
            f"**Mean Group Minimum Effort Trajectory Across 50 Rounds (N = {selected_n}, 30-Run Average)**"
        )
        traj_dict = {"Round": list(range(1, subset_n[0]["num_rounds"] + 1))}
        for d in subset_n:
            traj_dict[d["composition"]] = d["avg_min_effort_trajectory"]
        st.line_chart(pd.DataFrame(traj_dict).set_index("Round"))

        st.markdown("**Cross-Size Efficiency Collapse Comparison (N = 5 vs. 10 vs. 15)**")
        pivot_rows = []
        for d in phase2_data:
            pivot_rows.append(
                {
                    "Composition": d["composition"],
                    "Group Size": f"N={d['group_size']}",
                    "Normalized Efficiency": round(d["summary"]["mean_efficiency"], 3),
                }
            )
        pivot_df = pd.DataFrame(pivot_rows).pivot(
            index="Composition", columns="Group Size", values="Normalized Efficiency"
        )
        st.bar_chart(pivot_df, stack=False)

# ==============================================================================
# TAB 3: STATISTICAL VALIDATION & FULL LLM AUDIT LOGS
# ==============================================================================
with tab3:
    st.subheader("Non-Parametric Hypothesis Tests (Mann-Whitney U, Wilcoxon & Holm-Bonferroni)")
    if not stats_data:
        st.warning("No statistical report found. Run `python src/evaluate_stats.py` first.")
    else:
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("**Phase 2 (H2): Group Size Scaling (N=5 vs. N=15 Efficiency)**")
            p2_tests = stats_data.get("phase2", {}).get("scaling_tests", [])
            if p2_tests:
                st.dataframe(pd.DataFrame(p2_tests), use_container_width=True, hide_index=True)

        with col_s2:
            st.markdown("**Phase 3 (H1, H3, Auxiliary & Framing): Run-Level Tests**")
            p3_tests = stats_data.get("phase3", {}).get("pairwise_tests", [])
            if p3_tests:
                st.dataframe(pd.DataFrame(p3_tests), use_container_width=True, hide_index=True)

        shock_rec = stats_data.get("phase3", {}).get("shock_recovery_analysis")
        if shock_rec:
            st.markdown("**H3 Within-Condition Shock Recovery (Wilcoxon Signed-Rank: R1–R3 vs. R5–R8)**")
            st.dataframe(pd.DataFrame([shock_rec]), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Full Prompt, Reasoning & Parameter Audit Inspector (Requirement 9)")
    if not audit_data:
        st.warning(
            "Audit log file is currently empty (`[]`). The `interaction_logs` collection bug has been "
            "patched in `src/phase3_orchestrator.py`; re-running Phase 3 will populate full records."
        )
    else:
        st.caption(f"Total recorded LLM API interactions: {len(audit_data)}")
        configs_avail = sorted(list({item.get("config", "Unknown") for item in audit_data}))
        sel_audit_cfg = st.selectbox("Filter Audit Logs by Condition", configs_avail)
        filtered_logs = [item for item in audit_data if item.get("config") == sel_audit_cfg]

        idx_choice = st.slider(
            "Select Interaction Record",
            min_value=0,
            max_value=max(0, len(filtered_logs) - 1),
            value=0,
        )
        record = filtered_logs[idx_choice]
        st.json(record)