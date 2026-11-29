# WK2616 Multi-Agent Systems — Project 5: Minimum-Effort Coordination Game

An empirical multi-agent simulation studying equilibrium selection, group-size scaling ($N \in \{5, 10, 15\}$), non-binding pre-round communication ("cheap talk"), hybrid LLM–rule vulnerability, and prompt framing robustness in the **Minimum-Effort (Weakest-Link) Coordination Game** (Van Huyck et al., 1990).

## 1. Repository Structure

```text
multi-agent-project5/
├── data/
│   ├── phase2_scaling_comparison.png   # 30-run x 50-round group size scaling trajectories
│   └── phase3_comparison.png           # Controlled LLM & robustness comparison charts
├── logs/
│   ├── phase2_batch_results.json       # Full 30-run x 50-round rule-based baseline dataset
│   ├── phase3_transcripts.json         # Round-by-round LLM chat, efforts, payoffs & consistency
│   ├── phase3_full_audit_logs.json     # Full system/user prompts, raw JSON responses & parameters
│   └── statistical_evaluation.json     # Means, SDs, 95% CIs, Mann-Whitney U p-values & effect sizes
├── src/
│   ├── agents/
│   │   ├── adaptive.py                 # History-matching adaptive rule-based agent
│   │   ├── cautious.py                 # Risk-averse rule-based agent
│   │   ├── llm_agent.py                # Local Ollama LLM agent with neutral/named prompt toggle
│   │   └── optimistic.py               # Payoff-dominant seeking rule-based agent
│   ├── dashboard.py                    # 3-tab interactive Streamlit visualization & demo app
│   ├── environment.py                  # Minimum-Effort Coordination Game engine
│   ├── evaluate_stats.py               # Non-parametric statistical validation (SciPy)
│   ├── orchestrator.py                 # Phase 2 batch runner (30 runs x 50 rounds, N=5,10,15)
│   └── phase3_orchestrator.py          # Phase 3 controlled LLM & prompt robustness runner
├── requirements.txt
└── README.md# multi-agent-project5
