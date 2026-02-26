import numpy as np


COCO_KEYPOINTS = {
    "nose": 0,
    "left_eye": 1,
    "right_eye": 2,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
}


def _midpoint(p1, p2):
    return (p1 + p2) / 2.0


def _euclidean(p1, p2):
    return np.linalg.norm(p1 - p2)


def normalize_pose(keypoints: np.ndarray) -> np.ndarray:
    """
    Normalize pose using:
    - Body-centered coordinates (hip midpoint)
    - Scale normalization (torso length)

    Input:
        keypoints: (17, 3)

    Output:
        normalized_xy: (17, 2)
    """

    if keypoints is None or keypoints.shape != (17, 3):
        raise ValueError("Invalid keypoint shape")

    xy = keypoints[:, :2].astype(np.float32)

    left_hip = xy[COCO_KEYPOINTS["left_hip"]]
    right_hip = xy[COCO_KEYPOINTS["right_hip"]]
    hip_center = _midpoint(left_hip, right_hip)

    left_shoulder = xy[COCO_KEYPOINTS["left_shoulder"]]
    right_shoulder = xy[COCO_KEYPOINTS["right_shoulder"]]
    shoulder_center = _midpoint(left_shoulder, right_shoulder)

    torso_length = _euclidean(hip_center, shoulder_center)

    if torso_length < 1e-6:
        torso_length = 1.0

    normalized_xy = (xy - hip_center) / torso_length

    return normalized_xy
