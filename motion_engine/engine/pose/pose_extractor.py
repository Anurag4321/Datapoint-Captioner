import numpy as np
import torch
from ultralytics import YOLO


class PoseExtractor:
    """
    Optimized Pose extractor using YOLOv8-Pose.
    GPU-enabled + FP16 acceleration.
    Single-person assumption (most confident person).
    """

    def __init__(
        self,
        model_path: str = "yolov8n-pose.pt",
        conf_threshold: float = 0.3,
        device: str | None = None,
        use_fp16: bool = True,
    ):
        # -------------------------------
        # Device Selection
        # -------------------------------
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.conf_threshold = conf_threshold

        print(f">>> Loading YOLO Pose model on device: {self.device}")

        # Load model
        self.model = YOLO(model_path)

        # Move model to correct device
        self.model.to(self.device)

        # FP16 acceleration (only on CUDA)
        self.use_fp16 = use_fp16 and self.device == "cuda"

        # Optional warmup
        self._warmup()

    def _warmup(self):
        """
        Warm up model to avoid first-frame latency spike.
        """
        try:
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self.model(
                dummy,
                device=self.device,
                half=self.use_fp16,
                verbose=False
            )
            print(">>> Pose model warmup complete")
        except Exception:
            pass

    def extract(self, frame_bgr):
        """
        Returns:
            {
              has_pose: bool,
              keypoints: np.ndarray (K, 3) -> x, y, confidence
            }
        """

        results = self.model(
            frame_bgr,
            conf=self.conf_threshold,
            device=self.device,
            half=self.use_fp16,
            verbose=False
        )

        if not results:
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

        # Most confident detected person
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