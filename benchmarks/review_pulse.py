"""Audit kick timing in an automatically planned set, without judging downbeats."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage, signal

from autodj import BeatloomError
from autodj.audio import FRAME_BYTES, RATE, FFmpeg, read_frames
from autodj.plans import compile_session, load_session
from autodj.render import _prepare

REVIEW_RATE = 2_000
REVIEW_RADIUS = int(0.060 * REVIEW_RATE)


def attack_energy(samples: np.ndarray) -> np.ndarray:
    mono = signal.resample_poly(samples.mean(axis=1), 1, RATE // REVIEW_RATE)
    band = signal.butter(3, (36, 125), btype="bandpass", fs=REVIEW_RATE, output="sos")
    kick = signal.sosfiltfilt(band, mono)
    env = np.sqrt(ndimage.gaussian_filter1d(kick**2, REVIEW_RATE * 0.005))
    lag = round(REVIEW_RATE * 0.014)
    return np.maximum(0, env - np.r_[np.repeat(env[0], lag), env[:-lag]])


def marker(novelty: np.ndarray, seconds: float) -> tuple[float, bool, float]:
    center = round(seconds * REVIEW_RATE)
    start = max(0, center - REVIEW_RADIUS)
    stop = min(len(novelty), center + REVIEW_RADIUS + 1)
    if start >= stop:
        return seconds, False, 0.0
    peak = start + int(np.argmax(novelty[start:stop]))
    strength = float(novelty[peak])
    found = strength >= 0.005 and abs(peak - center) < REVIEW_RADIUS - 2
    return peak / REVIEW_RATE, found, strength


def review(plan: Path, scratch: Path) -> list[dict]:
    session = load_session(plan)
    decisions = json.loads(plan.with_name("decisions.json").read_text(encoding="utf-8"))
    if [d["plan_id"] for d in decisions["transitions"]] != [p["plan_id"] for p in session.transitions]:
        raise BeatloomError("Plan and decisions have different transitions")
    adapter = FFmpeg()
    cases = []
    with TemporaryDirectory(prefix="beatloom-review-", dir=scratch) as directory:
        work = Path(directory)
        decoded = {}
        for index, track in enumerate(session.tracks):
            if track.path not in decoded:
                decoded[track.path] = adapter.decode(track.path, work / f"{index}.raw")
        schedule = compile_session(session, decoded)
        prepared, _ = _prepare(schedule, adapter, work)
        for index, (move, timing, plan_move) in enumerate(
            zip(decisions["transitions"], schedule.transitions, session.transitions)
        ):
            if move["alignment"] == "unsynced":
                continue
            clip_a, clip_b = schedule.clips[index:index + 2]
            source_starts = (clip_a.source_exit, clip_b.source_start)
            offsets = (timing.start - clip_a.start, 0)
            tracks = []
            for clip, start, position, ready in zip(
                (clip_a, clip_b), source_starts, offsets, prepared[index:index + 2]
            ):
                assert start is not None
                length = min(clip.pcm.frames - start, round(timing.frames * clip.tempo_ratio))
                with clip.pcm.path.open("rb") as audio:
                    audio.seek(start * FRAME_BYTES)
                    raw = attack_energy(read_frames(audio, length))
                with ready.open_at(position) as audio:
                    warped = attack_energy(read_frames(audio, timing.frames))
                tracks.append((clip, start, raw, warped))
            records = []
            period = 60 / plan_move["master_bpm"]
            for beat in range(1, plan_move["duration_beats"]):
                markers = []
                for clip, start, raw, warped in tracks:
                    scheduled = beat * period * clip.tempo_ratio
                    cue, cue_ok, _ = marker(raw, scheduled)
                    actual, render_ok, strength = marker(warped, beat * period)
                    markers.append({
                        "source_frame_48k": start + round(cue * RATE),
                        "source_clock_error_ms": round(1000 * (cue - scheduled), 2),
                        "output_offset_frames": round(actual * RATE),
                        "kick_rise": round(strength, 5),
                        "supported_marker": bool(cue_ok and render_ok),
                    })
                measured = all(deck["supported_marker"] for deck in markers)
                a, b = (deck["output_offset_frames"] for deck in markers)
                records.append({"beat": beat, "decks": markers,
                                "pair_error_ms": round(abs(a - b) * 1000 / RATE, 2)
                                if measured else None})
            cases.append({"plan_id": timing.plan_id, "alignment": move["alignment"], "beats": records})
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.exit(1, "Output already exists\n")
    cases = review(args.plan, args.output.parent)
    report = {
        "method": "36–125 Hz transient rise, reviewed within ±60 ms of internal beats. "
                  "Missing or boundary peaks are not treated as observations. "
                  "This is waveform evidence, not a listening or downbeat annotation.",
        "cases": cases,
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    for case in cases:
        values = [point["pair_error_ms"] for point in case["beats"]
                  if point["pair_error_ms"] is not None]
        print(case["plan_id"], f"{len(values)}/{len(case['beats'])} supported markers;",
              f"max {max(values):g} ms" if values else "no measured pair")


if __name__ == "__main__":
    main()
