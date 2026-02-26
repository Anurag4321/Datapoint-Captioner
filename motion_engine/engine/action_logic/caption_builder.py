class CaptionBuilder:
    """
    Builds final deterministic sentence from action sequence.
    """

    def build(self, actions):

        if not actions:
            return "No significant action detected."

        phrases = []

        for act in actions:

            if act == "jumping":
                phrases.append("jumps")

            elif act == "landing":
                phrases.append("lands")

            elif act == "walking":
                phrases.append("walks")

            elif act == "raising_hand":
                phrases.append("raises their hand")

            elif act == "idle":
                phrases.append("stands still")

            elif act == "interacting":
                phrases.append("interacts")

        if not phrases:
            return "No significant action detected."

        # Compose natural sentence
        if len(phrases) == 1:
            return f"The person {phrases[0]}."

        return "The person " + ", ".join(phrases[:-1]) + ", and " + phrases[-1] + "."
