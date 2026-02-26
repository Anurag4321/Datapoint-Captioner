import os
import sys
import cv2
import yaml

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
sys.path.insert(0, PROJECT_ROOT)

from preprocessing.frame_sampler import FrameSampler
from motion_gate.motion_gate import MotionGate


def load_config():
    with open("config/system_config.yaml", "r") as f:
        return yaml.safe_load(f)


def main():
    cfg = load_config()

    sampler = FrameSampler(
        video_path=cfg["video"]["input_path"],
        target_fps=cfg["video"]["target_fps"],
        output_dir=cfg["output"]["debug_frame_dir"],
        max_frames=200
    )

    frames = sampler.sample_and_save()

    gate = MotionGate(
        motion_threshold=0.5,
        smoothing_window=5
    )

    print("\n===== MOTION GATE CHECK =====")

    for idx, frame_path in frames:
        frame = cv2.imread(frame_path)
        result = gate.process_frame(frame)

        print(
            f"Frame {idx:06d} | "
            f"Energy: {result['motion_energy']:.4f} | "
            f"Smooth: {result['smoothed_energy']:.4f} | "
            f"State: {result['motion_state']}"
        )

        cv2.putText(
            frame,
            f"{result['motion_state']} | {result['smoothed_energy']:.3f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Motion Gate Debug", frame)
        if cv2.waitKey(30) & 0xFF == 27:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
