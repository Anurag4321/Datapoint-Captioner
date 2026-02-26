# caption_engine/run.py

import yaml
from caption_engine.model.ppe_system.video_io import iter_sampled_frames
from caption_engine.model.ppe_system.gating import motion_filter_frames
from caption_engine.model.ppe_system.captioner_llava_ollama import OllamaLlavaCaptioner


def run_caption(video_path):
    """
    Runs the caption pipeline and returns structured timeline:
    [
        {"start": float, "end": float, "caption": str}
    ]
    """

    # Load config
    cfg = yaml.safe_load(
        open("caption_engine/model/config.yaml", "r", encoding="utf-8")
    )

    # 1) Extract sampled frames
    timed_frames = []
    for t, frame in iter_sampled_frames(
        video_path,
        sample_fps=cfg["video"]["sample_fps"],
        resize_width=cfg["video"]["resize_width"],
        max_frames=cfg["video"]["max_frames"],
    ):
        timed_frames.append((t, frame))

    if not timed_frames:
        return []

    # 2) Motion filter (optional but recommended)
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

    if not filtered_frames:
        return []

    # 3) Captioning via Ollama LLaVA
    captioner = OllamaLlavaCaptioner(
        model="minicpm-v",
        base_url="http://localhost:11434",
        prompt="Describe the frame in 6-10 words.",
        resize_long_side=320,
        jpeg_quality=85,
        timeout_sec=120
    )

    clip_caption = captioner.caption(filtered_frames)

    # 4) Convert clip caption into structured timeline
    # The returned object contains:
    # clip_caption.start_sec
    # clip_caption.end_sec
    # clip_caption.caption

    structured_output = [{
        "start": clip_caption.start_sec,
        "end": clip_caption.end_sec,
        "caption": clip_caption.caption
    }]

    return structured_output