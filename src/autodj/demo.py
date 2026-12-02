"""Reproducible, rights-free inputs and an explicitly ordered reference mix."""

import json
import math
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from autodj import BeatloomError
from autodj.audio import RATE, FFmpeg
from autodj.library import analyze_track, library
from autodj.plans import load_session
from autodj.render import render_session

MASTER_BPM = 120


def generate_track(
    path: Path, bpm: float, beats: int, *, sample_rate: int = RATE, channels: int = 2,
    accented: bool = True, tone: float = 220,
) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, 2, sample_rate, 0, "NONE", "not compressed"))
        for beat in range(beats):
            start = round(beat * 60 * sample_rate / bpm)
            end = round((beat + 1) * 60 * sample_rate / bpm)
            t = np.arange(end - start) / sample_rate
            clock = t + start / sample_rate
            level = 0.52 if accented and beat % 4 == 0 else 0.23
            kick = level * np.sin(2 * np.pi * 72 * t) * np.exp(-t / 0.023)
            bed = 0.075 * np.sin(2 * np.pi * tone * clock)
            right = bed + 0.055 * np.sin(2 * np.pi * tone * 1.5 * clock) + kick * 0.92
            left = bed + 0.048 * np.cos(2 * np.pi * tone * 1.25 * clock) + kick
            samples = left if channels == 1 else np.stack((left, right), axis=1)
            wav.writeframesraw(np.rint(samples * 32767).astype("<i2").tobytes())


def transition_plan(
    name: str, technique: str, outgoing: dict, incoming: dict, *,
    bars: int = 2, master_bpm: float = MASTER_BPM,
) -> dict:
    duration = bars * 4

    def lane(deck: str, parameter: str, curve: str, points: list[tuple]) -> dict:
        return {"deck": deck, "parameter": parameter, "interpolation": curve,
                "points": [{"beat": beat, "value": value} for beat, value in points]}

    if technique == "phrase_cut":
        half_width = 0.004 * master_bpm / 60
        begin, end = duration / 2 - half_width, duration / 2 + half_width
        automation = [
            lane("A", "gain_linear", "linear", [(0, 1), (begin, 1), (end, 0), (duration, 0)]),
            lane("B", "gain_linear", "linear", [(0, 0), (begin, 0), (end, 1), (duration, 1)]),
        ]
    else:
        automation = [
            lane("A", "gain_linear", "equal_power_out", [(0, 1), (duration, 0)]),
            lane("B", "gain_linear", "equal_power_in", [(0, 0), (duration, 1)]),
        ]
    if technique == "bass_swap":
        automation += [
            lane("A", "low_eq_db", "linear",
                 [(0, 0), (duration / 2, -24), (duration * 0.95, -24), (duration, 0)]),
            lane("B", "low_eq_db", "linear",
                 [(0, 0), (duration * 0.05, -24), (duration / 2, 0), (duration, 0)]),
        ]
    return {
        "version": 0, "plan_id": name, "technique": technique, "master_bpm": master_bpm,
        "duration_beats": duration, "decks": {"A": outgoing, "B": incoming},
        "automation": automation,
    }


def _manifest(minutes: int, specs: tuple[tuple[str, float, int, float], ...]) -> dict:
    # Every source has 128 beats. Use its full duration for the final 120 BPM
    # track, and eight-beat multiples for the preceding cue-to-cue intervals.
    phrases = (minutes * 60 - 64) // 4
    steps = math.ceil(phrases / 14)
    base, extra = divmod(phrases, steps)
    order = [specs[i % len(specs)] for i in range(steps)] + [specs[0]]
    tracks = [{"asset_id": f"track-{i + 1:02d}", "path": f"generated/{spec[0]}"}
              for i, spec in enumerate(order)]

    def deck(i: int, beat: int) -> dict:
        _, bpm, rate, _ = order[i]
        return {"asset_id": tracks[i]["asset_id"], "source_rate": rate,
                "source_frame": round(beat * 60 * rate / bpm), "tempo_ratio": MASTER_BPM / bpm}

    styles = ("phrase_blend", "bass_swap", "phrase_cut")
    transitions = [
        transition_plan(f"transition-{i + 1:02d}", styles[i % len(styles)],
                        deck(i, 8 * (base + (i < extra))), deck(i + 1, 0))
        for i in range(steps)
    ]
    return {"version": 0, "tracks": tracks, "transitions": transitions}


def demo(output: Path, minutes: int) -> dict:
    if not 2 <= minutes <= 60:
        raise BeatloomError("Demo duration must be between 2 and 60 minutes")
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise BeatloomError(f"Output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    specs = (
        ("House A.wav", 120, RATE, 220),
        ("House B.wav", 135, 44_100, 261.626),
        ("House C.wav", 112.5, RATE, 329.628),
    )
    with TemporaryDirectory(prefix=".beatloom-demo-", dir=output.parent) as temp:
        stage = Path(temp) / "bundle"
        generated = stage / "generated"
        generated.mkdir(parents=True)
        cases = []
        adapter = FFmpeg()
        version = adapter.version()
        with library(Path(temp) / "demo.sqlite3") as db:
            for name, expected, rate, tone in specs:
                source = generated / name
                generate_track(source, expected, 128, sample_rate=rate, tone=tone)
                result = analyze_track(db, source, adapter, version)
                bpm = result["bpm"]
                if bpm is None or abs(bpm - expected) > 1 or not result["phrase_cue_source_frames"]:
                    raise BeatloomError(f"Generated analysis mismatch for {name}: {bpm}, expected {expected}")
                result["path"] = f"generated/{name}"
                cases.append({"expected_bpm": expected, **result})

        plan = stage / "session.json"
        plan.write_text(json.dumps(_manifest(minutes, specs), indent=2) + "\n", encoding="utf-8")
        (stage / "analysis.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
        result = render_session(load_session(plan), stage / "render")
        if result["duration_frames"] != minutes * 60 * RATE:
            raise BeatloomError(f"Reference duration differs from {minutes} minutes")
        if result["max_near_silent_frames"] > RATE / 100:
            raise BeatloomError("Unexpected gap in the generated reference render")
        if result["true_peak_dbtp"] is None or result["true_peak_dbtp"] >= 0:
            raise BeatloomError("Generated reference render lacks verified peak headroom")
        if output.exists() or output.is_symlink():
            raise BeatloomError(f"Output directory already exists: {output}")
        stage.rename(output)
        return {**result, "output": str(output / "render"), "session": str(output / "session.json")}
