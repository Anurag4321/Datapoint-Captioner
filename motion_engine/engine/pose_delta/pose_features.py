import numpy as np
from pose_delta.pose_normalizer import normalize_pose, COCO_KEYPOINTS


def _euclidean(p1, p2):
    return np.linalg.norm(p1 - p2)


def _joint_motion(pose_a, pose_b, indices):
    motions = []
    for idx in indices:
        motions.append(_euclidean(pose_a[idx], pose_b[idx]))
    return float(np.mean(motions))


def compute_pose_features(pose_t0, pose_t1, pose_t2):
    """
    Upgraded feature vector with vertical reasoning.
    """

    norm_t0 = normalize_pose(pose_t0)
    norm_t1 = normalize_pose(pose_t1)
    norm_t2 = normalize_pose(pose_t2)

    # -------------------------
    # HIP CENTER (pixel space)
    # -------------------------
    hip_idx = [
        COCO_KEYPOINTS["left_hip"],
        COCO_KEYPOINTS["right_hip"],
    ]

    hip_center_t0 = np.mean(pose_t0[hip_idx, :2], axis=0)
    hip_center_t1 = np.mean(pose_t1[hip_idx, :2], axis=0)
    hip_center_t2 = np.mean(pose_t2[hip_idx, :2], axis=0)

    # -------------------------
    # COM SHIFT (magnitude)
    # -------------------------
    com_shift = float(_euclidean(hip_center_t0, hip_center_t2))

    # -------------------------
    # Horizontal vs Vertical Shift
    # -------------------------
    dx = float(hip_center_t2[0] - hip_center_t0[0])
    dy = float(hip_center_t2[1] - hip_center_t0[1])

    horizontal_shift = abs(dx)
    vertical_shift = dy  # signed
    abs_vertical_shift = abs(dy)

    # -------------------------
    # Average normalized velocity
    # -------------------------
    avg_joint_velocity = float(
        np.mean(np.linalg.norm(norm_t2 - norm_t0, axis=1))
    )

    # -------------------------
    # Leg motion
    # -------------------------
    leg_indices = [
        COCO_KEYPOINTS["left_knee"],
        COCO_KEYPOINTS["right_knee"],
        COCO_KEYPOINTS["left_ankle"],
        COCO_KEYPOINTS["right_ankle"],
    ]

    leg_motion = _joint_motion(norm_t0, norm_t2, leg_indices)

    # -------------------------
    # Arm motion
    # -------------------------
    arm_indices = [
        COCO_KEYPOINTS["left_wrist"],
        COCO_KEYPOINTS["right_wrist"],
    ]

    arm_extension = _joint_motion(norm_t0, norm_t2, arm_indices)

    # -------------------------
    # Motion consistency
    # -------------------------
    delta_01 = float(np.mean(np.linalg.norm(norm_t1 - norm_t0, axis=1)))
    delta_12 = float(np.mean(np.linalg.norm(norm_t2 - norm_t1, axis=1)))

    if delta_01 + delta_12 == 0:
        motion_consistency = 0.0
    else:
        motion_consistency = float(
            1.0 - abs(delta_01 - delta_12) / (delta_01 + delta_12)
        )

    # -------------------------
    # Confidence
    # -------------------------
    confidence_score = float(
        np.mean([
            np.mean(pose_t0[:, 2]),
            np.mean(pose_t1[:, 2]),
            np.mean(pose_t2[:, 2]),
        ])
    )

    return {
        "com_shift": com_shift,
        "horizontal_shift": horizontal_shift,
        "vertical_shift": vertical_shift,
        "abs_vertical_shift": abs_vertical_shift,
        "avg_joint_velocity": avg_joint_velocity,
        "leg_motion": leg_motion,
        "arm_extension": arm_extension,
        "motion_consistency": motion_consistency,
        "confidence_score": confidence_score,
    }
