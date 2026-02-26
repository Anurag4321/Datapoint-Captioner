class WindowGenerator:
    """
    Splits frames into time-based windows using dynamic FPS.
    """

    def __init__(self, fps: float, window_duration: float = 1.0):
        if fps <= 0:
            raise ValueError("FPS must be positive")

        self.fps = fps
        self.window_duration = window_duration
        self.frames_per_window = max(
            1, int(round(self.fps * self.window_duration))
        )

    def generate_windows(self, frame_indices):
        """
        frame_indices: list of frame indices (sorted)
        Returns: list of windows (each window is a list of frame indices)
        """
        windows = []
        current_window = []

        for idx in frame_indices:
            current_window.append(idx)

            if len(current_window) >= self.frames_per_window:
                windows.append(current_window)
                current_window = []

        if current_window:
            windows.append(current_window)

        return windows
