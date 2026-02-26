import subprocess
import json


class CaptionGenerator:
    def __init__(self, model="llama3"):
        self.model = model

    def _run_ollama(self, prompt):

        result = subprocess.run(
            ["ollama", "run", self.model],
            input=prompt,
            capture_output=True,
            encoding="utf-8",
            errors="ignore"
        )

        return result.stdout.strip()

    def compose_from_flags(self, timeline_flags):

        structured_text = json.dumps(timeline_flags, indent=2)

        prompt = f"""
You are describing human physical motion over time.

Each entry represents a 1-second window in chronological order.
Each window contains motion flags derived from pose data.

Timeline:
{structured_text}

Interpret the sequence chronologically.

Rules:
- strong_upward_motion → jumping upward
- strong_downward_motion → landing
- strong_horizontal_motion + strong_leg_activity → walking or running
- strong_arm_activity with low leg activity → arm gesture or raising hand
- low_motion → standing still

Compose ONE natural sentence describing the sequence of actions in order.
Do not hallucinate objects.
Do not invent context.
Do not use first person.
"""

        return self._run_ollama(prompt)
