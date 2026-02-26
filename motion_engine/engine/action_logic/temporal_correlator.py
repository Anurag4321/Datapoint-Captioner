class TemporalCorrelator:
    """
    Cleans and correlates window-level actions.
    """

    def compress(self, actions):

        if not actions:
            return []

        compressed = [actions[0]]

        for act in actions[1:]:
            if act != compressed[-1]:
                compressed.append(act)

        return compressed
