def synchronize(caption_data, motion_data):
    merged = []

    for cap in caption_data:
        for mot in motion_data:
            # Check time overlap
            if not (cap["end"] <= mot["start"] or cap["start"] >= mot["end"]):
                merged.append({
                    "start": cap["start"],
                    "end": cap["end"],
                    "caption": cap["caption"],
                    "motion": mot["motion"]
                })

    return merged