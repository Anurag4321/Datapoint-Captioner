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
from pose.pose_extractor import PoseExtractor


# ==========================================================
# VISUAL POSE DRAWING (STRONG VISIBILITY)
# ==========================================================

YOLO_POSE_CONNECTIONS = [
    (0, 1), (0, 2),
    (1, 3), (2, 4),
    (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]


def draw_pose(frame, keypoints, conf_thresh=0.15):
    if keypoints is None:
        return

    # Draw joints (larger, bright cyan)
    for x, y, c in keypoints:
        if c < conf_thresh:
            continue
        cv2.circle(frame, (int(x), int(y)), 6, (255, 255, 0), -1)

    # Draw bones (thicker red)
    for i, j in YOLO_POSE_CONNECTIONS:
        if (
            keypoints[i, 2] > conf_thresh
            and keypoints[j, 2] > conf_thresh
        ):
            pt1 = tuple(keypoints[i, :2].astype(int))
            pt2 = tuple(keypoints[j, :2].astype(int))
            cv2.line(frame, pt1, pt2, (0, 0, 255), 3)


# ==========================================================
# TEXT WRAP
# ==========================================================

def draw_multiline_text(frame, text, position, font, scale, color, thickness, max_width):
    words = text.split(" ")
    lines = []
    current_line = ""

    for word in words:
        test_line = current_line + word + " "
        (w, _), _ = cv2.getTextSize(test_line, font, scale, thickness)

        if w <= max_width:
            current_line = test_line
        else:
            lines.append(current_line.strip())
            current_line = word + " "

    if current_line:
        lines.append(current_line.strip())

    x, y = position
    line_height = 35

    for i, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (x, y + i * line_height),
            font,
            scale,
            color,
            thickness
        )

    return frame


# ==========================================================
# AGGREGATED FEATURES
# ==========================================================

def compute_window_statistics(poses):
    centers = []
    arm_motions = []
    leg_motions = []

    for pose in poses:
        xy = pose[:, :2]

        hip_center = (xy[11] + xy[12]) / 2.0
        centers.append(hip_center)

        arm_motions.append(np.linalg.norm(xy[9] - xy[10]))
        leg_motions.append(np.linalg.norm(xy[15] - xy[16]))

    centers = np.array(centers)

    horizontal_disp = centers[-1][0] - centers[0][0]
    vertical_disp = centers[-1][1] - centers[0][1]
    vertical_var = np.var(centers[:, 1])
    mean_arm = np.mean(arm_motions)
    mean_leg = np.mean(leg_motions)
    velocity = np.mean(np.linalg.norm(np.diff(centers, axis=0), axis=1))

    return {
        "horizontal_disp": horizontal_disp,
        "vertical_disp": vertical_disp,
        "vertical_var": vertical_var,
        "mean_arm": mean_arm,
        "mean_leg": mean_leg,
        "velocity": velocity
    }


# ==========================================================
# CLASSIFIER
# ==========================================================

def classify_window(stats, prev_action=None):
    h = abs(stats["horizontal_disp"])
    v = stats["vertical_disp"]
    vvar = stats["vertical_var"]
    arm = stats["mean_arm"]
    leg = stats["mean_leg"]
    vel = stats["velocity"]

    if v < -40 and vvar > 200:
        return "jumping"

    if prev_action == "jumping" and v > 20:
        return "landing"

    if h > 35 and leg > arm:
        return "walking"

    if arm > leg * 1.3 and arm > 15:
        return "arm_gesture"

    if vel < 2:
        return "idle"

    return "dynamic_movement"


def compress_sequence(actions):
    compressed = []
    for a in actions:
        if not compressed or compressed[-1] != a:
            compressed.append(a)
    return compressed


def build_caption(actions):
    readable = {
        "jumping": "jumps",
        "landing": "lands",
        "walking": "walks",
        "arm_gesture": "makes an arm gesture",
        "idle": "stands still",
        "dynamic_movement": "moves dynamically"
    }

    phrases = [readable.get(a, a) for a in actions]

    if len(phrases) == 1:
        return f"The person {phrases[0]}."

    sentence = "The person "
    for i, p in enumerate(phrases):
        if i == 0:
            sentence += p
        elif i == len(phrases) - 1:
            sentence += f", and then {p}"
        else:
            sentence += f", then {p}"
    sentence += "."
    return sentence


# ==========================================================
# MAIN
# ==========================================================

def main():
    print("\n=== LIGHTWEIGHT AGGREGATED DEMO PIPELINE ===\n")

    with open("config/system_config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    sampler = FrameSampler(
        video_path=cfg["video"]["input_path"],
        target_fps=cfg["video"]["target_fps"],
        output_dir=cfg["output"]["debug_frame_dir"],
        max_frames=None
    )

    frames = sampler.sample_and_save()
    frame_map = dict(frames)

    gate = MotionGate()
    frame_indices = []

    for idx, path in frames:
        frame = cv2.imread(path)
        if frame is None:
            continue
        gate.process_frame(frame)
        frame_indices.append(idx)

    fps = sampler.reader.fps
    window_generator = WindowGenerator(fps=fps, window_duration=1.0)
    windows = window_generator.generate_windows(frame_indices)

    extractor = PoseExtractor()

    window_actions = []
    window_ranges = []

    for w_idx, window in enumerate(windows):

        indices = np.linspace(0, len(window) - 1, 7).astype(int)
        selected = [window[i] for i in indices]

        poses = []

        for idx in selected:
            frame = cv2.imread(frame_map[idx])
            result = extractor.extract(frame)
            if result["has_pose"]:
                poses.append(result["keypoints"])

        if len(poses) < 3:
            action = "idle"
        else:
            stats = compute_window_statistics(poses)
            prev = window_actions[-1] if window_actions else None
            action = classify_window(stats, prev)

        window_actions.append(action)
        window_ranges.append((window[0], window[-1]))

        print(f"Window {w_idx} classified as: {action}")

    compressed = compress_sequence(window_actions)
    final_caption = build_caption(compressed)

    cap = cv2.VideoCapture(cfg["video"]["input_path"])
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_video = cap.get(cv2.CAP_PROP_FPS)

    out = cv2.VideoWriter(
        "outputs/final_output.mp4",
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_video,
        (width, height)
    )

    current_window = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    for frame_idx in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        if current_window < len(window_ranges):
            start, end = window_ranges[current_window]
            if frame_idx > end and current_window < len(window_ranges) - 1:
                current_window += 1

        current_action = window_actions[current_window]

        result = extractor.extract(frame)
        if result["has_pose"]:
            draw_pose(frame, result["keypoints"])

        cv2.putText(
            frame,
            current_action,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

        frame = draw_multiline_text(
            frame,
            final_caption,
            (30, height - 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 200, 255),
            2,
            width - 60
        )

        out.write(frame)

    cap.release()
    out.release()

    print("\nFinal video saved to outputs/final_output.mp4")
    print("\nPipeline Complete.\n")


if __name__ == "__main__":
    main()
