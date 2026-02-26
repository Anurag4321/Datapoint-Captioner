class EventExtractor:
    """
    Converts numeric pose features into symbolic motion flags.
    """

    def __init__(self):

        # These thresholds can be tuned
        self.vertical_threshold = 40
        self.horizontal_threshold = 40
        self.arm_threshold = 1.0
        self.leg_threshold = 1.0
        self.velocity_threshold = 0.4

    def extract(self, features):

        horizontal = features["horizontal_shift"]
        vertical = features["vertical_shift"]
        arm = features["arm_extension"]
        leg = features["leg_motion"]
        velocity = features["avg_joint_velocity"]

        flags = {
            "strong_upward_motion": vertical < -self.vertical_threshold,
            "strong_downward_motion": vertical > self.vertical_threshold,
            "strong_horizontal_motion": abs(horizontal) > self.horizontal_threshold,
            "strong_leg_activity": leg > self.leg_threshold,
            "strong_arm_activity": arm > self.arm_threshold,
            "low_motion": velocity < self.velocity_threshold,
        }

        return flags
