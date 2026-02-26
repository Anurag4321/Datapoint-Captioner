# fusion_engine/llm_fusion.py

import json
import os
from openai import OpenAI


def build_prompt(caption_data, motion_data):
    return f"""
You are a strict laboratory compliance auditing system.

You are given structured perception data from CCTV footage.

VISUAL OBSERVATIONS:
{json.dumps(caption_data, indent=2)}

MOTION OBSERVATIONS:
{json.dumps(motion_data, indent=2)}

Evaluate compliance against the following Standard Operating Procedure (SOP):

RULE 1:
Person shall take cleaned utensils for analysis of sample.

RULE 2:
Person shall write analysis result in record.

RULE 3:
Person shall keep the lab and work bench neat and clean.

RULE 4:
After completion of analysis, utensil shall properly be kept at designated place.

For EACH rule:

- Output: COMPLIANT / NON-COMPLIANT / INSUFFICIENT EVIDENCE
- Provide clear supporting evidence from observations.
- Mention time ranges if available.
- Do NOT speculate beyond visible data.
- If evidence is unclear, choose INSUFFICIENT EVIDENCE.

Output STRICTLY in this JSON format:

{
  "rule_1": {
    "status": "",
    "evidence": "",
    "time_range": ""
  },
  "rule_2": {
    "status": "",
    "evidence": "",
    "time_range": ""
  },
  "rule_3": {
    "status": "",
    "evidence": "",
    "time_range": ""
  },
  "rule_4": {
    "status": "",
    "evidence": "",
    "time_range": ""
  }
}
"""


def generate_summary(caption_data, motion_data):
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise Exception("OPENAI_API_KEY not set in environment variables.")

    client = OpenAI(api_key=api_key)

    prompt = build_prompt(caption_data, motion_data)

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are an expert multimodal reasoning AI."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.15  # low = more factual, less hallucination
    )

    return response.choices[0].message.content.strip()