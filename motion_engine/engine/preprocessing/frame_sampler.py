import os
import cv2
import math
from typing import List, Tuple

from motion_engine.engine.preprocessing.video_reader import VideoReader


class FrameSampler:
    def __init__(
        self,
        video_path: str,
        target_fps: int,
        output_dir: str,
        max_frames: int | None = None
    ):
        self.video_path = video_path
        self.target_fps = target_fps
        self.output_dir = output_dir
        self.max_frames = max_frames

        os.makedirs(self.output_dir, exist_ok=True)

        self.reader = VideoReader(video_path)

        if self.reader.fps <= 0:
            raise ValueError("Invalid source FPS")

        self.sample_interval = max(
            1, math.floor(self.reader.fps / self.target_fps)
        )

    def sample_and_save(self) -> List[Tuple[int, str]]:
        """
        Samples frames and saves them to disk.

        Returns:
            List of (frame_index, saved_path)
        """
        saved = []
        saved_count = 0

        for idx, frame in self.reader.read_frames():
            if idx % self.sample_interval != 0:
                continue

            filename = f"frame_{idx:06d}.jpg"
            save_path = os.path.join(self.output_dir, filename)

            cv2.imwrite(save_path, frame)
            saved.append((idx, save_path))
            saved_count += 1

            if self.max_frames is not None and saved_count >= self.max_frames:
                break

        self.reader.release()
        return saved
