import os
import sys
import cv2
import yaml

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
from pose.pose_utils import draw_pose   # <-- FIXED HERE
from pose_delta.pose_features import compute_pose_features
from action_logic.rule_engine import RuleEngine


def load_config():
    with open("config/system_config.yaml", "r") as f:
        return yaml.safe_load(f)


def main():

    print("\n=== ADVANCED ACTION ENGINE CHECK (WITH VISUAL DEBUG) ===\n")

    os.makedirs("outputs/window_debug", exist_ok=True)

    cfg = load_config()

    sampler = FrameSampler(
        video_path=cfg["video"]["input_path"],
        target_fps=cfg["video"]["target_fps"],
        output_dir=cfg["output"]["debug_frame_dir"],
        max_frames=300
    )

    frames = sampler.sample_and_save()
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

    extractor = PoseExtractor()
    selector = KeyframeSelector(pose_extractor=extractor)
    rule_engine = RuleEngine()

    for i, window in enumerate(windows[:3]):

        selected = selector.select(window, motion_energies, frame_map)
        if len(selected) != 3:
            continue

        poses = []
        frames_loaded = []

        for frame_idx in selected:
            frame = cv2.imread(frame_map[frame_idx])
            result = extractor.extract(frame)
            poses.append(result["keypoints"])
            frames_loaded.append(frame)

        features = compute_pose_features(
            poses[0], poses[1], poses[2]
        )

        action = rule_engine.predict(features)

        print(f"\nWindow {i}")
        print("Selected frames:", selected)
        print("Predicted action:", action)

        # Save visual debug frames
        for j in range(3):
            vis_frame = draw_pose(
                frames_loaded[j],
                poses[j]
            )

            cv2.putText(
                vis_frame,
                f"Window {i} - {action}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            output_path = f"outputs/window_debug/window_{i}_frame_{j}.jpg"
            cv2.imwrite(output_path, vis_frame)


if __name__ == "__main__":
    main()
