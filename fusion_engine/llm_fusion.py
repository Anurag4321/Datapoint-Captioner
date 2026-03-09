import json
import requests
import os
import re
from openai import OpenAI
import dotenv

dotenv.load_dotenv()

# ---------------------------------------------------------
# MOTION COMPRESSION (CRITICAL FOR LONG VIDEOS)
# ---------------------------------------------------------

def compress_motion_timeline(motion_data, min_duration=0.5):
    """
    Merge consecutive motion windows with same action.
    Remove extremely short segments.
    """

    if not motion_data:
        return []

    compressed = []
    current = motion_data[0].copy()

    for entry in motion_data[1:]:
        if entry["motion"] == current["motion"]:
            current["end"] = entry["end"]
        else:
            duration = current["end"] - current["start"]
            if duration >= min_duration:
                compressed.append(current)
            current = entry.copy()

    # append last
    duration = current["end"] - current["start"]
    if duration >= min_duration:
        compressed.append(current)

    return compressed

# ---------------------------------------------------------
# SAFE JSON EXTRACTION FROM LLM OUTPUT
# ---------------------------------------------------------

def extract_json_from_response(text):
    try:
        return json.loads(text)
    except:
        pass

    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except:
            pass

    raise ValueError("Could not parse JSON from LLM response.")


# ---------------------------------------------------------
# PROMPT BUILDER (NO F-STRING JSON BUGS)
# ---------------------------------------------------------

def build_prompt(caption_data, motion_data):
    caption_json = json.dumps(caption_data, indent=2, ensure_ascii=False)
    motion_json = json.dumps(motion_data, indent=2, ensure_ascii=False)

    json_format = """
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
""".strip()

    prompt = (
        "You are a strict laboratory compliance auditing system.\n\n"
        "You are given structured perception data extracted from CCTV footage.\n\n"

        "VISUAL OBSERVATIONS (CAPTIONS):\n"
        f"{caption_json}\n\n"

        "MOTION OBSERVATIONS:\n"
        f"{motion_json}\n\n"

        "Evaluate compliance against the following SOP:\n"
        "RULE 1: Person shall take cleaned utensils for analysis of sample.\n"
        "RULE 2: Person shall write analysis result in record.\n"
        "RULE 3: Person shall keep the lab and work bench neat and clean.\n"
        "RULE 4: After completion of analysis, utensil shall properly be kept at designated place.\n\n"

        "For EACH rule, output one of:\n"
        "COMPLIANT / NON-COMPLIANT / INSUFFICIENT EVIDENCE.\n\n"

        "Use evidence from observations and mention time ranges if possible.\n"
        "Do NOT speculate.\n\n"

        "Output STRICTLY in this JSON format:\n"
        f"{json_format}"
    )

    return prompt


# ---------------------------------------------------------
# MAIN SUMMARY GENERATOR
# ---------------------------------------------------------

# def generate_summary(caption_data, motion_data, video_path):
#     print(">>> Compressing motion timeline...")

#     compressed_motion = compress_motion_timeline(motion_data)

#     print(f">>> Motion windows: {len(motion_data)}")
#     print(f">>> Compressed segments: {len(compressed_motion)}")

#     MAX_SEGMENTS = 120
#     if len(compressed_motion) > MAX_SEGMENTS:
#         compressed_motion = compressed_motion[:MAX_SEGMENTS]
#         print(f">>> Motion segments truncated to {MAX_SEGMENTS}")

#     prompt = build_prompt(caption_data, compressed_motion)

#     print(">>> Sending to LLM...")

#     response = requests.post(
#         "http://localhost:11434/api/generate",
#         json={
#             "model": "llama3.2:latest",
#             "prompt": prompt,
#             "stream": False
#         }
#     )

#     if response.status_code != 200:
#         raise RuntimeError(f"LLM request failed: {response.text}")

#     result = response.json()
#     raw_text = result.get("response", "")

#     parsed_json = extract_json_from_response(raw_text)

#     # -----------------------------------
#     # SINGLE MASTER JSON FILE (APPEND)
#     # -----------------------------------
#     OUTPUT_DIR = "outputs"
#     os.makedirs(OUTPUT_DIR, exist_ok=True)

#     master_file = os.path.join(OUTPUT_DIR, "video_summaries.json")

#     video_name = os.path.splitext(os.path.basename(video_path))[0]

#     # Load existing data if file exists
#     if os.path.exists(master_file):
#         with open(master_file, "r", encoding="utf-8") as f:
#             try:
#                 all_data = json.load(f)
#             except:
#                 all_data = {}
#     else:
#         all_data = {}

#     # Add / overwrite entry for this video
#     all_data[video_name] = parsed_json

#     # Save updated master file
#     with open(master_file, "w", encoding="utf-8") as f:
#         json.dump(all_data, f, indent=2, ensure_ascii=False)

#     print(f">>> Updated master summary file: {master_file}")

#     return parsed_json

def generate_summary(caption_data, motion_data, video_path):
    print(">>> Compressing motion timeline...")

    compressed_motion = compress_motion_timeline(motion_data)

    print(f">>> Motion windows: {len(motion_data)}")
    print(f">>> Compressed segments: {len(compressed_motion)}")

    MAX_SEGMENTS = 120
    if len(compressed_motion) > MAX_SEGMENTS:
        compressed_motion = compressed_motion[:MAX_SEGMENTS]
        print(f">>> Motion segments truncated to {MAX_SEGMENTS}")

    prompt = build_prompt(caption_data, compressed_motion)

    print(">>> Sending to LLM...")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise Exception("OPENAI_API_KEY not set in environment variables.")

    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are an expert multimodal reasoning AI."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.15
    )

    # ✅ Correct extraction
    raw_text = response.choices[0].message.content

    parsed_json = extract_json_from_response(raw_text)

    # -----------------------------------
    # SINGLE MASTER JSON FILE (APPEND)
    # -----------------------------------
    OUTPUT_DIR = "outputs"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    master_file = os.path.join(OUTPUT_DIR, "video_summaries.json")
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    if os.path.exists(master_file):
        with open(master_file, "r", encoding="utf-8") as f:
            try:
                all_data = json.load(f)
            except:
                all_data = {}
    else:
        all_data = {}

    all_data[video_name] = parsed_json

    with open(master_file, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)

    print(f">>> Updated master summary file: {master_file}")

    return parsed_json




    