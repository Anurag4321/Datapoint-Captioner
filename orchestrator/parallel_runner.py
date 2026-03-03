from caption_engine.run import run_caption
from motion_engine.run import run_motion

def run_parallel(video_path):
    motion_data = run_motion(video_path)      # GPU (YOLO pose)
    caption_data = run_caption(video_path)    # GPU (Ollama vision)
    return caption_data, motion_data