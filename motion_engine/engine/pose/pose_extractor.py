import numpy as np
from ultralytics import YOLO


class PoseExtractor:
    """
    Pose extractor using YOLOv8-Pose.
    Single-person assumption (most confident person).
    """

    def __init__(
        self,
        model_path: str = "yolov8n-pose.pt",
        conf_threshold: float = 0.3
    ):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def extract(self, frame_bgr):
        """
        Returns:
            {
              has_pose: bool,
              keypoints: np.ndarray (K, 3) -> x, y, confidence (pixel coords),
            }
        """
        results = self.model(
            frame_bgr,
            conf=self.conf_threshold,
            verbose=False
        )

        if len(results) == 0:
            return {
                "has_pose": False,
                "keypoints": None
            }

        r = results[0]

        if r.keypoints is None or len(r.keypoints.xy) == 0:
            return {
                "has_pose": False,
                "keypoints": None
            }

        # Take the most confident detected person
        keypoints_xy = r.keypoints.xy[0].cpu().numpy()
        keypoints_conf = r.keypoints.conf[0].cpu().numpy()

        keypoints = np.concatenate(
            [keypoints_xy, keypoints_conf[:, None]],
            axis=1
        )

        return {
            "has_pose": True,
            "keypoints": keypoints
        }

    def close(self):
        pass
