import os
import json
import re
from datetime import datetime
import ollama
from dotenv import load_dotenv

load_dotenv()


class LLMAgent:
    def __init__(
        self,
        name,
        persona="strategic",
        model=None,
        neutral_framing=True,
        group_size=5,
        num_thread=3,
        seed=None,
    ):
        self.name = name
        self.persona = persona
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2:1b")
        self.neutral_framing = neutral_framing
        self.group_size = group_size
        self.num_thread = num_thread
        self.seed = seed

        # Full audit log of every prompt, raw response, and hyperparameter (Requirement 9)
        self.interaction_logs = []

        self.persona_descriptions = {
            "strategic": (
                "You are a rational, strategic team member. Your goal is to maximize your "
                "cumulative score by balancing high team output with protection against downside loss."
            ),
            "cooperative": (
                "You are a cooperative team-builder. You strongly favor achieving the highest "
                "collective output (7) and actively encourage teammates to commit to 7."
            ),
            "cautious": (
                "You are a cautious, risk-averse team member. You want high scores, but you "
                "strongly dislike losing points when others pick low numbers unless you trust their commitments."
            ),
        }

        persona_text = self.persona_descriptions.get(
            self.persona, self.persona_descriptions["strategic"]
        )

        if self.neutral_framing:
            # Neutral project framing (avoids textbook game-theory leakage)
            self.system_prompt = (
                f"You are {self.name}, one of {self.group_size} team members working on a repeated joint project.\n"
                f"Mindset: {persona_text}\n\n"
                "PROJECT RULES:\n"
                f"- In each round, all {self.group_size} members independently choose an integer effort level e_i from 1 to 7.\n"
                "- The project's outcome depends strictly on the lowest effort chosen in the team: m = min(all efforts).\n"
                "- Your score for the round is calculated as: Score = (2 * m) - e_i.\n"
                "- If everyone chooses 7, m = 7 and everyone earns +7.\n"
                "- If you choose 7 while another member chooses 2, m = 2 and you lose points: (2 * 2) - 7 = -3.\n"
                "- Matching the lowest team effort (e_i = m) guarantees a positive score equal to m."
            )
        else:
            # Explicit game-theoretic framing (Prompt Framing & Information Sensitivity variant)
            self.system_prompt = (
                f"You are {self.name}, playing a {self.group_size}-player repeated Minimum-Effort Coordination Game (Weakest-Link Game).\n"
                f"Persona: {persona_text}\n\n"
                "GAME RULES:\n"
                f"- In each round, all {self.group_size} players simultaneously choose an integer effort e_i from 1 to 7.\n"
                "- The group's minimum effort is m = min(all efforts), which defines the Pareto-ranked Nash equilibria.\n"
                "- Your payoff for the round is: Payoff = (2 * m) - e_i.\n"
                "- Choosing 7 is payoff-dominant (+7 if all choose 7), while choosing 1 is risk-dominant (safe floor).\n"
                "- If you choose 7 while someone else chooses 2, m = 2 and your payoff is (2 * 2) - 7 = -3."
            )

    def _build_options(self, temperature, num_predict):
        opts = {
            "temperature": temperature,
            "num_predict": num_predict,
            "num_thread": self.num_thread,
        }
        if self.seed is not None:
            opts["seed"] = int(self.seed)
        return opts

    def _format_history(self, history, max_recent=5):
        if not history:
            return "No rounds completed yet (this is Round 1)."

        recent = history[-max_recent:]
        start_round = len(history) - len(recent) + 1
        lines = []
        for idx, r in enumerate(recent):
            r_num = start_round + idx
            my_eff = r["agent_efforts"].get(self.name, "N/A")
            my_pay = r["payoffs"].get(self.name, "N/A")
            lines.append(
                f"Round {r_num}: Lowest Effort (m) = {r['min_effort']} | "
                f"All Efforts = {r['agent_efforts']} | "
                f"Your Effort = {my_eff}, Your Score = {my_pay}"
            )
        return "\n".join(lines)

    def _record_log(self, phase, round_num, user_prompt, raw_response, parsed_output, options):
        self.interaction_logs.append(
            {
                "timestamp": datetime.now().isoformat(),
                "agent": self.name,
                "persona": self.persona,
                "neutral_framing": self.neutral_framing,
                "round": round_num,
                "phase": phase,
                "model": self.model,
                "options": options,
                "system_prompt": self.system_prompt,
                "user_prompt": user_prompt,
                "raw_response": raw_response,
                "parsed_output": parsed_output,
            }
        )

    def send_message(self, history, current_chat_log):
        """Generates a short pre-round message to broadcast to the group."""
        round_num = len(history) + 1
        history_text = self._format_history(history)
        chat_text = (
            "\n".join(current_chat_log)
            if current_chat_log
            else "No messages yet in this round."
        )

        prompt = (
            f"RECENT HISTORY:\n{history_text}\n\n"
            f"CURRENT ROUND CHAT SO FAR:\n{chat_text}\n\n"
            "Write a brief message (1-2 sentences max) to the group before everyone chooses their effort. "
            "State your intended target effort (1-7) clearly. "
            "Reply ONLY with your chat message text."
        )

        options = self._build_options(temperature=0.4, num_predict=50)

        try:
            response = ollama.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt},
                ],
                options=options,
            )
            raw_text = response["message"]["content"]
            msg = raw_text.strip().replace("\n", " ")
            self._record_log("communication", round_num, prompt, raw_text, msg, options)
            return msg
        except Exception as e:
            err_msg = f"[Communication error: {e}]"
            self._record_log("communication_error", round_num, prompt, str(e), err_msg, options)
            return err_msg

    def choose_effort(self, history, chat_log=None):
        """Chooses an integer effort between 1 and 7 using structured JSON output."""
        round_num = len(history) + 1
        history_text = self._format_history(history)
        chat_section = ""
        if chat_log is not None:
            chat_text = (
                "\n".join(chat_log) if chat_log else "No messages were sent."
            )
            chat_section = f"\nPRE-ROUND GROUP CHAT:\n{chat_text}\n"

        prompt = (
            f"RECENT HISTORY:\n{history_text}\n"
            f"{chat_section}\n"
            "Decide your effort level (an integer from 1 to 7) for this round.\n"
            'Respond ONLY in valid JSON with this exact format: {"reasoning": "brief reason", "effort": 7}'
        )

        options = self._build_options(temperature=0.3, num_predict=120)

        for attempt in range(3):
            raw_text = ""
            try:
                response = ollama.chat(
                    model=self.model,
                    format="json",
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    options=options,
                )
                raw_text = response["message"]["content"].strip()
                data = json.loads(raw_text)
                effort = int(data.get("effort"))
                if 1 <= effort <= 7:
                    self._record_log(
                        "decision",
                        round_num,
                        prompt,
                        raw_text,
                        {"effort": effort, "reasoning": data.get("reasoning", ""), "attempt": attempt + 1},
                        options,
                    )
                    return effort
            except Exception:
                match = re.search(r"\b([1-7])\b", raw_text)
                if match:
                    effort = int(match.group(1))
                    self._record_log(
                        "decision_regex_fallback",
                        round_num,
                        prompt,
                        raw_text,
                        {"effort": effort, "attempt": attempt + 1},
                        options,
                    )
                    return effort

        fallback_effort = history[-1]["min_effort"] if history else 4
        self._record_log(
            "decision_default_fallback",
            round_num,
            prompt,
            raw_text,
            {"effort": fallback_effort},
            options,
        )
        return fallback_effort