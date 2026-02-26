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


def load_config():
    with open("config/system_config.yaml", "r") as f:
        return yaml.safe_load(f)


def main():
    cfg = load_config()

    sampler = FrameSampler(
        video_path=cfg["video"]["input_path"],
        target_fps=cfg["video"]["target_fps"],
        output_dir=cfg["output"]["debug_frame_dir"],
        max_frames=300
    )

    frames = sampler.sample_and_save()

    gate = MotionGate()

    motion_energies = {}
    frame_indices = []

    print("\n===== PHASE 4: TEMPORAL SAMPLING CHECK =====")

    for idx, frame_path in frames:
        frame = cv2.imread(frame_path)
        if frame is None:
            continue

        result = gate.process_frame(frame)
        motion_energies[idx] = result["smoothed_energy"]
        frame_indices.append(idx)

    # Get actual FPS dynamically
    fps = sampler.reader.fps
    print(f"\nDetected FPS: {fps:.2f}")

    window_generator = WindowGenerator(
        fps=fps,
        window_duration=1.0
    )

    windows = window_generator.generate_windows(frame_indices)

    keyframe_selector = KeyframeSelector()

    for i, window in enumerate(windows):
        selected_frames = keyframe_selector.select(
            window,
            motion_energies
        )

        print(f"\nWindow {i}")
        print(f" All Frames: {window}")
        print(f" Selected Keyframes: {selected_frames}")

        for f in selected_frames:
            energy = motion_energies.get(f, 0.0)
            print(
                f"   Frame {f} | Motion Energy: {energy:.5f}"
            )


if __name__ == "__main__":
    main()
