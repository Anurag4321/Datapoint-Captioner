# motion_engine/run.py

import os
import sys
import yaml
import numpy as np
import cv2

# Add path to action_understanding_system
ACTION_SYS_PATH = r"D:\anurag\internship\action_understanding_system"
if ACTION_SYS_PATH not in sys.path:
    sys.path.insert(0, ACTION_SYS_PATH)

from preprocessing.frame_sampler import FrameSampler
from motion_gate.motion_gate import MotionGate
from temporal_sampling.window_generator import WindowGenerator
from pose.pose_extractor import PoseExtractor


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


def run_motion(video_path):
    print(">>> Motion engine started")

    with open(
        os.path.join(ACTION_SYS_PATH, "config/system_config.yaml"),
        "r"
    ) as f:
        cfg = yaml.safe_load(f)

    # Override video path
    cfg["video"]["input_path"] = video_path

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

    motion_timeline = []
    prev_action = None

    for window in windows:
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
            action = classify_window(stats, prev_action)

        prev_action = action

        start_time = window[0] / fps
        end_time = window[-1] / fps

        motion_timeline.append({
            "start": start_time,
            "end": end_time,
            "motion": action
        })

    print(f">>> Generated {len(motion_timeline)} motion windows")

    return motion_timeline