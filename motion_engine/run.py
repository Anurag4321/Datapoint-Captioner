# motion_engine/run.py

import os
import yaml
import numpy as np
import cv2

try:
    import torch
except Exception:
    torch = None

from motion_engine.engine.motion_gate.motion_gate import MotionGate
from motion_engine.engine.pose.pose_extractor import PoseExtractor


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
        "velocity": velocity,
    }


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


def _pick_device() -> str:
    if torch is not None:
        try:
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
    return "cpu"


def _resize_keep_aspect(frame_bgr, long_side=640):
    """Downscale large frames early. Keeps aspect ratio."""
    if long_side is None or long_side <= 0:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    m = max(h, w)
    if m <= long_side:
        return frame_bgr

    scale = long_side / float(m)
    nh, nw = int(h * scale), int(w * scale)
    nh = max(1, nh)
    nw = max(1, nw)
    return cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)


def run_motion(video_path):
    print(">>> Motion engine started")

    # --------- Load config ----------
    base_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(base_dir, "engine", "config", "system_config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    target_fps = float(cfg.get("video", {}).get("target_fps", 2))
    window_duration = float(cfg.get("window", {}).get("duration_sec", 1.0))

    # Downscale for motion/pose stage (critical for high-res videos)
    motion_long_side = int(cfg.get("video", {}).get("motion_long_side", 640))

    # --------- Open video ----------
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0:
        src_fps = 25.0

    stride = max(1, int(round(src_fps / target_fps))) if target_fps > 0 else 1

    # Number of sampled frames per window
    window_len = max(1, int(round(target_fps * window_duration)))

    # --------- Initialize components ----------
    gate = MotionGate()

    device = _pick_device()
    try:
        extractor = PoseExtractor(device=device, use_fp16=True)
    except TypeError:
        extractor = PoseExtractor()

    # IMPORTANT: initialize these BEFORE loop
    motion_timeline = []
    prev_action = None

    # --------- Streaming window buffers ----------
    window_frames = []
    window_indices = []

    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if idx % stride == 0:
            # downscale early
            frame_small = _resize_keep_aspect(frame, long_side=motion_long_side)

            # motion gate update (kept for future use; doesn’t affect classification yet)
            gate.process_frame(frame_small)

            window_frames.append(frame_small)
            window_indices.append(idx)

            # when window is full → analyze immediately
            if len(window_frames) >= window_len:
                poses = []

                # sample only 5 frames from this window for pose (lighter & stable)
                sel = np.linspace(0, len(window_frames) - 1, 5).astype(int)

                for i in sel:
                    result = extractor.extract(window_frames[i])
                    if result.get("has_pose"):
                        poses.append(result["keypoints"])

                if len(poses) < 3:
                    action = "idle"
                else:
                    stats = compute_window_statistics(poses)
                    action = classify_window(stats, prev_action)

                prev_action = action

                start_time = window_indices[0] / src_fps
                end_time = window_indices[-1] / src_fps

                motion_timeline.append(
                    {"start": start_time, "end": end_time, "motion": action}
                )

                # clear for next window
                window_frames.clear()
                window_indices.clear()

        idx += 1

    cap.release()

    print(f">>> Generated {len(motion_timeline)} motion windows")
    return motion_timeline