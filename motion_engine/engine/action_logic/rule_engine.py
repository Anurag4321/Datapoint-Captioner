class RuleEngine:

    def predict(self, f):

        # Quick rejection
        if f["confidence_score"] < 0.3:
            return "nothing_to_detect"

        # -------------------------
        # Idle
        # -------------------------
        if f["avg_joint_velocity"] < 0.15:
            return "idle"

        # -------------------------
        # Raising Hand
        # -------------------------
        if (
            f["arm_extension"] > 0.6 and
            f["leg_motion"] < 0.3 and
            abs(f["vertical_shift"]) < 20
        ):
            return "raising_hand"

        # -------------------------
        # Jumping (vertical spike)
        # -------------------------
        if (
            f["abs_vertical_shift"] > 40 and
            f["leg_motion"] > 0.5
        ):
            if f["vertical_shift"] < 0:
                return "jumping_up"
            else:
                return "landing"

        # -------------------------
        # Walking / Running
        # -------------------------
        if (
            f["horizontal_shift"] > 30 and
            f["leg_motion"] > 0.4
        ):
            if f["avg_joint_velocity"] > 1.0:
                return "running"
            else:
                return "walking"

        # -------------------------
        # Stepping Up / Down
        # -------------------------
        if (
            f["abs_vertical_shift"] > 20 and
            f["horizontal_shift"] > 15
        ):
            if f["vertical_shift"] < 0:
                return "stepping_up"
            else:
                return "stepping_down"

        # -------------------------
        # Generic interaction
        # -------------------------
        if f["avg_joint_velocity"] > 0.4:
            return "interacting"

        return "nothing_to_detect"
