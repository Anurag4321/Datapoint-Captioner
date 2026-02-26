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
from pose.pose_extractor import PoseExtractor
from pose.pose_utils import draw_pose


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

    gate = MotionGate()
    pose_extractor = PoseExtractor()

    print("\n===== YOLOv8 POSE EXTRACTION CHECK =====")

    for idx, frame_path in frames:
        frame = cv2.imread(frame_path)
        if frame is None:
            continue

        motion = gate.process_frame(frame)
        pose = pose_extractor.extract(frame)

        overlay_text = motion["motion_state"]

        if pose["has_pose"]:
            draw_pose(frame, pose["keypoints"])
            overlay_text += " | pose detected"
        else:
            overlay_text += " | no pose"

        cv2.putText(
            frame,
            overlay_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            2
        )

        cv2.imshow("Pose Extraction Debug", frame)
        if cv2.waitKey(30) & 0xFF == 27:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
