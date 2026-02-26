import os
import sys
import cv2
import yaml
import numpy as np

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from preprocessing.frame_sampler import FrameSampler
from motion_gate.motion_gate import MotionGate
from temporal_sampling.window_generator import WindowGenerator
from temporal_sampling.keyframe_selector import KeyframeSelector
from pose.pose_extractor import PoseExtractor
from pose_delta.pose_features import compute_pose_features


def load_config():
    with open("config/system_config.yaml", "r") as f:
        return yaml.safe_load(f)


def main():
    print("\n=== PHASE 5 CHECK: POSE FEATURE ENGINE ===\n")

    cfg = load_config()

    sampler = FrameSampler(
        video_path=cfg["video"]["input_path"],
        target_fps=cfg["video"]["target_fps"],
        output_dir=cfg["output"]["debug_frame_dir"],
        max_frames=300
    )

    frames = sampler.sample_and_save()

    if not frames:
        print("No frames sampled.")
        return

    frame_map = dict(frames)

    gate = MotionGate()
    motion_energies = {}
    frame_indices = []

    for idx, frame_path in frames:
        frame = cv2.imread(frame_path)
        if frame is None:
            continue

        result = gate.process_frame(frame)
        motion_energies[idx] = result["smoothed_energy"]
        frame_indices.append(idx)

    fps = sampler.reader.fps
    window_generator = WindowGenerator(fps=fps, window_duration=1.0)
    windows = window_generator.generate_windows(frame_indices)

    if not windows:
        print("No windows generated.")
        return

    extractor = PoseExtractor()
    selector = KeyframeSelector(pose_extractor=extractor)

    first_window = windows[0]

    selected = selector.select(
        first_window,
        motion_energies,
        frame_map
    )

    if len(selected) != 3:
        print("Insufficient valid pose frames in window.")
        return

    print("Selected pose-aware keyframes:", selected)

    poses = []

    for frame_idx in selected:
        frame = cv2.imread(frame_map[frame_idx])
        result = extractor.extract(frame)
        poses.append(result["keypoints"])

    features = compute_pose_features(
        poses[0], poses[1], poses[2]
    )

    print("\n=== Pose Feature Vector ===")
    for k, v in features.items():
        print(f"{k:25s}: {v:.6f}")

    values = np.array(list(features.values()))
    assert values.shape[0] == 6
    assert np.all(np.isfinite(values))
    assert not np.any(np.isnan(values))

    print("\nFeature validation PASSED.")


if __name__ == "__main__":
    main()
