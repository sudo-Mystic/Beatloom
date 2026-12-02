"""Automation templates shared by the reference demo and the offline planner."""


def transition_plan(
    name: str, technique: str, outgoing: dict, incoming: dict, *,
    beats: int = 8, master_bpm: float = 120,
) -> dict:
    def lane(deck: str, parameter: str, curve: str, points: list[tuple]) -> dict:
        return {"deck": deck, "parameter": parameter, "interpolation": curve,
                "points": [{"beat": beat, "value": value} for beat, value in points]}

    if technique == "phrase_cut":
        half_width = 0.004 * master_bpm / 60
        begin, end = beats / 2 - half_width, beats / 2 + half_width
        automation = [
            lane("A", "gain_linear", "linear", [(0, 1), (begin, 1), (end, 0), (beats, 0)]),
            lane("B", "gain_linear", "linear", [(0, 0), (begin, 0), (end, 1), (beats, 1)]),
        ]
    else:
        automation = [
            lane("A", "gain_linear", "equal_power_out", [(0, 1), (beats, 0)]),
            lane("B", "gain_linear", "equal_power_in", [(0, 0), (beats, 1)]),
        ]
    if technique == "bass_swap":
        automation += [
            lane("A", "low_eq_db", "linear",
                 [(0, 0), (beats / 2, -24), (beats * 0.95, -24), (beats, 0)]),
            lane("B", "low_eq_db", "linear",
                 [(0, 0), (beats * 0.05, -24), (beats / 2, 0), (beats, 0)]),
        ]
    return {
        "version": 0, "plan_id": name, "technique": technique, "master_bpm": master_bpm,
        "duration_beats": beats, "decks": {"A": outgoing, "B": incoming},
        "automation": automation,
    }
