import cv2
import numpy as np

from motion_engine.engine.motion_gate.optical_flow import compute_dense_optical_flow, flow_magnitude
from motion_engine.engine.motion_gate.motion_energy import MotionEnergyBuffer


class MotionGate:
    def __init__(
        self,
        motion_threshold: float = 0.5,
        smoothing_window: int = 5
    ):
        self.motion_threshold = motion_threshold
        self.energy_buffer = MotionEnergyBuffer(smoothing_window)
        self.prev_gray = None

    def reset(self):
        self.prev_gray = None
        self.energy_buffer.buffer.clear()

    def process_frame(self, frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self.prev_gray = gray
            return {
                "motion_energy": 0.0,
                "smoothed_energy": 0.0,
                "motion_state": "no_activity"
            }

        flow = compute_dense_optical_flow(self.prev_gray, gray)
        mag = flow_magnitude(flow)

        mean_energy = float(np.mean(mag))
        smoothed = self.energy_buffer.update(mean_energy)

        if smoothed < self.motion_threshold * 0.2:
            state = "no_activity"
        elif smoothed < self.motion_threshold:
            state = "idle"
        else:
            state = "active"

        self.prev_gray = gray

        return {
            "motion_energy": mean_energy,
            "smoothed_energy": smoothed,
            "motion_state": state
        }
