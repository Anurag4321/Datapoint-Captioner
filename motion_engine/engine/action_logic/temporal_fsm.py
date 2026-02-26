class TemporalFSM:
    def __init__(self):
        pass

    def analyze(self, window_actions):
        """
        window_actions: list of action strings
        returns list of structured event dicts
        """

        if len(window_actions) < 2:
            return None

        events = []

        for i in range(len(window_actions) - 1):

            a1 = window_actions[i]
            a2 = window_actions[i + 1]

            # -----------------------------------------
            # Basic Jump Event
            # jumping_up -> landing
            # -----------------------------------------
            if a1 == "jumping_up" and a2 == "landing":
                events.append({
                    "event_type": "jump",
                    "start": i,
                    "end": i + 1
                })

        # -----------------------------------------
        # Extended Patterns (3-window patterns)
        # -----------------------------------------
        for i in range(len(window_actions) - 2):

            a1 = window_actions[i]
            a2 = window_actions[i + 1]
            a3 = window_actions[i + 2]

            # Walking -> Jump -> Landing
            if (
                a1 == "walking" and
                a2 == "jumping_up" and
                a3 == "landing"
            ):
                events.append({
                    "event_type": "vault_jump",
                    "start": i,
                    "end": i + 2
                })

            # Jump -> Landing -> Walking
            if (
                a1 == "jumping_up" and
                a2 == "landing" and
                a3 == "walking"
            ):
                events.append({
                    "event_type": "jump_and_continue",
                    "start": i,
                    "end": i + 2
                })

        return events if events else None
