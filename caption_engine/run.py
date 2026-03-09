# caption_engine/run.py

import os
import yaml

from caption_engine.model.ppe_system.video_io import iter_sampled_frames
from caption_engine.model.ppe_system.gating import motion_filter_frames
from caption_engine.model.ppe_system.captioner_llava_ollama import OllamaLlavaCaptioner
from caption_engine.model.ppe_system.captioner_openai import OpenAIVideoCaptioner


def _load_config():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(base_dir, "model", "config.yaml")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_caption(video_path):
    """
    Runs the caption pipeline and returns structured timeline:
    [
        {"start": float, "end": float, "caption": str}
    ]
    """

    cfg = _load_config()

    # -----------------------------------
    # 1) Extract sampled frames
    # -----------------------------------
    timed_frames = []

    for t, frame in iter_sampled_frames(
        video_path,
        sample_fps=cfg["video"]["sample_fps"],
        resize_width=cfg["video"]["resize_width"],
        max_frames=cfg["video"]["max_frames"],
    ):
        timed_frames.append((t, frame))
    print("Total sampled frames:", len(timed_frames))

    if not timed_frames:
        return []

    # -----------------------------------
    # 2) Motion filter (removes useless frames)
    # -----------------------------------
    mf_cfg = cfg.get("motion_filter", {})

    if mf_cfg.get("enabled", True):
        filtered_frames = motion_filter_frames(
            timed_frames,
            thresh=mf_cfg.get("thresh", 0.02),
            pre_pad=mf_cfg.get("pre_pad", 1),
            post_pad=mf_cfg.get("post_pad", 1),
        )
    
    else:
        filtered_frames = timed_frames
    print("Frames after motion filter:", len(filtered_frames))
    if not filtered_frames:
        return []

    # -----------------------------------
    # 3) Captioning via Ollama
    # -----------------------------------
    # captioner = OllamaLlavaCaptioner(
    #     model="minicpm-v",                 # faster GPU model
    #     base_url="http://localhost:11434",
    #     # prompt=(
    #     #     "Describe only the main human action. "
    #     #     "Ignore background. "
    #     #     "Use short factual phrase."
    #     # ),
    #     resize_long_side=192,            # faster inference
    #     jpeg_quality=60,                 # smaller payload
    #     timeout_sec=120,
    #     batch_size=1                     # GPU batching
    # )
    captioner = OpenAIVideoCaptioner(
        model="gpt-4o-mini",
        resize_long_side=256,
        jpeg_quality=60,
        max_frames=6
    )

    clip_caption = captioner.caption(filtered_frames)

    # -----------------------------------
    # 4) Convert into structured timeline
    # -----------------------------------
    structured_output = [{
        "start": clip_caption.start_sec,
        "end": clip_caption.end_sec,
        "caption": clip_caption.caption
    }]

    return structured_output