import cv2
import numpy as np


class KeyframeSelector:
    def __init__(self, pose_extractor, min_valid_frames=3):
        self.pose_extractor = pose_extractor
        self.min_valid_frames = min_valid_frames

    def select(self, window_indices, motion_energies, frame_map):
        """
        Select 3 valid keyframes per window:
        - First valid pose frame
        - Peak motion valid pose frame
        - Last valid pose frame

        Returns:
            List of 3 frame indices OR empty list if insufficient valid frames
        """

        valid_frames = []

        for idx in window_indices:
            frame_path = frame_map.get(idx, None)
            if frame_path is None:
                continue

            frame = cv2.imread(frame_path)
            if frame is None:
                continue

            result = self.pose_extractor.extract(frame)

            if result["has_pose"]:
                valid_frames.append(idx)

        if len(valid_frames) < self.min_valid_frames:
            return []

        # First valid pose frame
        first_frame = valid_frames[0]

        # Last valid pose frame
        last_frame = valid_frames[-1]

        # Peak motion among valid frames
        peak_frame = max(
            valid_frames,
            key=lambda idx: motion_energies.get(idx, 0.0)
        )

        # Ensure uniqueness
        selected = [first_frame, peak_frame, last_frame]
        selected = list(dict.fromkeys(selected))  # remove duplicates

        # If duplicates removed and <3, fill from middle valid frames
        if len(selected) < 3:
            for idx in valid_frames:
                if idx not in selected:
                    selected.append(idx)
                if len(selected) == 3:
                    break

        if len(selected) < 3:
            return []

        return selected[:3]
