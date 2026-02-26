class WindowClassifier:
    """
    Deterministic per-window action classifier.
    Priority-based logic.
    """

    def __init__(self):

        # Tuned for stability
        self.vertical_threshold = 35
        self.horizontal_threshold = 30
        self.arm_threshold = 0.6
        self.leg_threshold = 0.6
        self.velocity_low_threshold = 0.2

    def classify(self, features):

        horizontal = features["horizontal_shift"]
        vertical = features["vertical_shift"]
        arm = features["arm_extension"]
        leg = features["leg_motion"]
        velocity = features["avg_joint_velocity"]

        # --------------------------
        # 1️⃣ Jump Detection
        # --------------------------
        if vertical < -self.vertical_threshold and velocity > 0.5:
            return "jumping"

        # --------------------------
        # 2️⃣ Landing Detection
        # --------------------------
        if vertical > self.vertical_threshold and velocity > 0.5:
            return "landing"

        # --------------------------
        # 3️⃣ Walking Detection
        # --------------------------
        if (
            abs(horizontal) > self.horizontal_threshold
            and leg > arm
            and leg > self.leg_threshold
        ):
            return "walking"

        # --------------------------
        # 4️⃣ Raising Hand Detection
        # --------------------------
        if arm > self.arm_threshold and arm > leg * 1.2:
            return "raising_hand"

        # --------------------------
        # 5️⃣ Idle Detection
        # --------------------------
        if velocity < self.velocity_low_threshold:
            return "idle"

        # --------------------------
        # 6️⃣ Default
        # --------------------------
        return "interacting"
