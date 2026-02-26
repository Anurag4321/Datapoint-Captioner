import cv2
import numpy as np


# YOLOv8 COCO-style pose connections (17 keypoints)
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


def draw_pose(frame_bgr, keypoints, conf_thresh=0.3):
    """
    Draw YOLOv8 pose skeleton on frame.

    Args:
        frame_bgr: OpenCV image (H, W, 3)
        keypoints: (17, 3) array -> [x, y, confidence]
        conf_thresh: minimum confidence to draw

    Returns:
        frame_with_skeleton (copy)
    """

    # Safety checks
    if frame_bgr is None:
        return None

    frame_out = frame_bgr.copy()

    if keypoints is None:
        return frame_out

    if not isinstance(keypoints, np.ndarray):
        return frame_out

    if keypoints.shape[0] != 17:
        return frame_out

    # ---------------------------
    # Draw joints
    # ---------------------------
    for x, y, c in keypoints:
        if c < conf_thresh:
            continue

        cv2.circle(
            frame_out,
            (int(x), int(y)),
            4,
            (0, 255, 0),
            -1
        )

    # ---------------------------
    # Draw bones
    # ---------------------------
    for i, j in YOLO_POSE_CONNECTIONS:
        if (
            keypoints[i, 2] > conf_thresh
            and keypoints[j, 2] > conf_thresh
        ):
            pt1 = tuple(keypoints[i, :2].astype(int))
            pt2 = tuple(keypoints[j, :2].astype(int))

            cv2.line(
                frame_out,
                pt1,
                pt2,
                (0, 0, 255),
                2
            )

    return frame_out
