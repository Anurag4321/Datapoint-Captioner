import os
import sys
import yaml

# -------------------------------------------------
# Ensure project root is on PYTHONPATH
# -------------------------------------------------
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# -------------------------------------------------
# Imports AFTER path fix
# -------------------------------------------------
from preprocessing.frame_sampler import FrameSampler


def load_config(path: str):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    config = load_config("config/system_config.yaml")

    video_path = config["video"]["input_path"]
    target_fps = config["video"]["target_fps"]
    output_dir = config["output"]["debug_frame_dir"]
    max_frames = config["sampling"]["max_frames"]

    sampler = FrameSampler(
        video_path=video_path,
        target_fps=target_fps,
        output_dir=output_dir,
        max_frames=max_frames
    )

    sampled = sampler.sample_and_save()

    print("\n===== FRAME SAMPLING CHECK =====")
    print(f"Video path        : {video_path}")
    print(f"Target FPS        : {target_fps}")
    print(f"Source FPS        : {sampler.reader.fps:.2f}")
    print(f"Sample interval   : {sampler.sample_interval}")
    print(f"Frames extracted  : {len(sampled)}")
    print(f"Output directory  : {os.path.abspath(output_dir)}")

    if len(sampled) == 0:
        raise RuntimeError("❌ No frames were sampled!")

    print("✅ Frame sampling successful.")


if __name__ == "__main__":
    main()
