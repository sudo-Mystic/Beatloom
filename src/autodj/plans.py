"""Parse a local ordered session and compile its v0 transitions to frame positions."""

import json
import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from jsonschema import Draft202012Validator

from autodj import BeatloomError
from autodj.audio import FORMATS, RATE, PCM

GAIN = "gain_linear"
EQ = ("low_eq_db", "mid_eq_db", "high_eq_db")
MAX_WAV_FRAMES = (2**32 - 64) // 6  # Stereo 24-bit RIFF WAV.


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise BeatloomError("Plan JSON has duplicate object keys")
    return value


def _invalid_constant(value: str) -> None:
    raise BeatloomError(f"Plan JSON contains non-finite number: {value}")


@lru_cache(maxsize=1)
def validator() -> Draft202012Validator:
    name = "transition-plan.schema.json"
    installed = files("autodj").joinpath(name)
    text = installed.read_text(encoding="utf-8") if installed.is_file() else (
        Path(__file__).resolve().parents[2] / "schemas" / name
    ).read_text(encoding="utf-8")
    schema = json.loads(text)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


@dataclass(frozen=True)
class Transition:
    plan_id: str
    technique: str
    start: int
    frames: int
    # Each lane holds its curve and (relative output frame, value) points.
    lanes: dict[tuple[str, str], tuple[str, tuple[tuple[int, float], ...]]]


@dataclass(frozen=True)
class Track:
    asset_id: str
    path: Path


@dataclass(frozen=True)
class Session:
    tracks: tuple[Track, ...]
    transitions: tuple[dict, ...]


@dataclass(frozen=True)
class Clip:
    track: Track
    pcm: PCM
    source_start: int
    original_start: int
    source_exit: int | None
    start: int
    frames: int
    tempo_ratio: float


@dataclass(frozen=True)
class Schedule:
    clips: tuple[Clip, ...]
    transitions: tuple[Transition, ...]
    frames: int

    def cue_sheet(self) -> dict:
        return {
            "version": 0,
            "sample_rate": RATE,
            "duration_frames": self.frames,
            "tail_frames": 0,
            "tracks": [
                {"asset_id": clip.track.asset_id, "start_frame": clip.start,
                 "source_start_frame": clip.original_start,
                 "source_rate": clip.pcm.source_rate, "duration_frames": clip.frames,
                 "tempo_ratio": clip.tempo_ratio}
                for clip in self.clips
            ],
            "transitions": [
                {"plan_id": transition.plan_id, "technique": transition.technique,
                 "start_frame": transition.start, "duration_frames": transition.frames,
                 "automation_frames": {
                     f"{deck}.{parameter}": [transition.start + index for index, _ in points]
                     for (deck, parameter), (_, points) in transition.lanes.items()
                 }}
                for transition in self.transitions
            ],
        }


def load_session(path: Path) -> Session:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys,
                          parse_constant=_invalid_constant)
    except (UnicodeError, ValueError) as exc:
        raise BeatloomError(f"Invalid session JSON: {exc}") from exc
    if not isinstance(data, dict) or set(data) != {"version", "tracks", "transitions"}:
        raise BeatloomError("Session must contain exactly version, tracks and transitions")
    if type(data["version"]) is not int or data["version"] != 0:
        raise BeatloomError("Only session version 0 is supported")
    if not isinstance(data["tracks"], list) or not data["tracks"]:
        raise BeatloomError("Session must contain a non-empty ordered tracks list")
    plans = data["transitions"]
    if not isinstance(plans, list) or len(plans) != len(data["tracks"]) - 1:
        raise BeatloomError("Supply exactly one transition per adjacent track pair")

    tracks = []
    for index, entry in enumerate(data["tracks"]):
        if not isinstance(entry, dict) or set(entry) != {"asset_id", "path"}:
            raise BeatloomError(f"Track {index + 1} must contain asset_id and path")
        if not all(isinstance(value, str) and value.strip() for value in entry.values()):
            raise BeatloomError(f"Track {index + 1} must have a non-empty asset_id and path")
        source = (path.parent / entry["path"]).resolve()
        if source.suffix.lower() not in FORMATS or not source.is_file():
            raise BeatloomError(f"Track is not a local WAV, FLAC or MP3 file: {source}")
        tracks.append(Track(entry["asset_id"], source))
    if len({track.asset_id for track in tracks}) != len(tracks):
        raise BeatloomError("Asset IDs in the ordered session must be unique")

    ids = set()
    for i, plan in enumerate(plans):
        problem = next(validator().iter_errors(plan), None)
        if problem is not None:
            raise BeatloomError(f"Transition {i + 1} ({problem.json_path}): {problem.message}")
        if plan["plan_id"] in ids:
            raise BeatloomError(f"Duplicate transition plan ID: {plan['plan_id']}")
        ids.add(plan["plan_id"])
        decks = plan["decks"]
        if (decks["A"]["asset_id"], decks["B"]["asset_id"]) != (
            tracks[i].asset_id, tracks[i + 1].asset_id
        ):
            raise BeatloomError(f"{plan['plan_id']}: deck assets must match the ordered track pair")
        if i and plan["master_bpm"] != plans[0]["master_bpm"]:
            raise BeatloomError("A v0 session uses one constant master BPM")
    return Session(tuple(tracks), tuple(plans))


def canonical_frame(source_frame: int, source_rate: int) -> int:
    return round(Fraction(source_frame * RATE, source_rate))


def _cue(plan: dict, deck: str, pcm: PCM) -> tuple[int, float]:
    entry = plan["decks"][deck]
    if entry["source_rate"] != pcm.source_rate:
        raise BeatloomError(f"{plan['plan_id']}: deck {deck} source sample rate does not match file")
    frame = canonical_frame(entry["source_frame"], pcm.source_rate)
    if not 0 <= frame < pcm.frames:
        raise BeatloomError(f"{plan['plan_id']}: deck {deck} cue is outside the decoded audio")
    return frame, entry["tempo_ratio"]


def _transition(plan: dict, start: int) -> Transition:
    name = plan["plan_id"]
    frames_per_beat = RATE * 60 / plan["master_bpm"]
    duration = plan["duration_beats"]
    frames = round(duration * frames_per_beat)
    lanes = {}
    for lane in plan["automation"]:
        key = (lane["deck"], lane["parameter"])
        if key in lanes:
            raise BeatloomError(f"{name}: duplicate automation lane {key[0]}.{key[1]}")
        points = lane["points"]
        beats = [point["beat"] for point in points]
        if beats[0] != 0 or beats[-1] != duration or any(
            a >= b for a, b in zip(beats, beats[1:])
        ):
            raise BeatloomError(f"{name}: automation beats must strictly increase from 0 to {duration}")
        indices = [round(beat * frames_per_beat) for beat in beats]
        if len(set(indices)) != len(indices):
            raise BeatloomError(f"{name}: two automation points resolve to the same output frame")
        values = [point["value"] for point in points]
        if key[1] == GAIN:
            expected = (1, 0) if key[0] == "A" else (0, 1)
            if (values[0], values[-1]) != expected or not all(0 <= v <= 1 for v in values):
                raise BeatloomError(f"{name}: deck {key[0]} requires gain endpoints {expected} in [0, 1]")
            if any(a != b and right - left < RATE * 0.005 for a, b, left, right in
                   zip(values, values[1:], indices, indices[1:])):
                raise BeatloomError(f"{name}: changing gain requires a ramp of at least 5 ms")
        elif lane["interpolation"] != "linear" or values[0] != 0 or values[-1] != 0:
            raise BeatloomError(f"{name}: EQ lanes must be linear with neutral endpoints")
        lanes[key] = (lane["interpolation"], tuple(zip(indices, values)))
    if ("A", GAIN) not in lanes or ("B", GAIN) not in lanes:
        raise BeatloomError(f"{name}: both decks require a gain lane")
    return Transition(name, plan["technique"], start, frames, lanes)


def compile_session(session: Session, decoded: dict[Path, PCM]) -> Schedule:
    clips, transitions = [], []
    start = 0
    for i, track in enumerate(session.tracks):
        pcm = decoded[track.path]
        incoming = session.transitions[i - 1] if i else None
        outgoing = session.transitions[i] if i < len(session.transitions) else None
        entry, ratio = _cue(incoming, "B", pcm) if incoming else (0, 1)
        exit_frame = None
        if outgoing:
            exit_frame, outgoing_ratio = _cue(outgoing, "A", pcm)
            if incoming and not math.isclose(ratio, outgoing_ratio, rel_tol=0, abs_tol=1e-9):
                raise BeatloomError(f"{track.asset_id}: a track must use one tempo ratio")
            ratio = outgoing_ratio
            solo_end = round((exit_frame - entry) / ratio)
            if solo_end < (transitions[-1].frames if incoming else 0):
                raise BeatloomError(f"{track.asset_id}: outgoing cue overlaps its incoming transition")
            transition = _transition(outgoing, start + solo_end)
            if exit_frame + math.ceil(transition.frames * ratio) > pcm.frames:
                raise BeatloomError(f"{outgoing['plan_id']}: insufficient deck A audio after its cue")
            transitions.append(transition)
            length = solo_end + transition.frames
        else:
            length = math.floor((pcm.frames - entry) / ratio)
            if incoming and length < transitions[-1].frames:
                raise BeatloomError(f"{incoming['plan_id']}: insufficient deck B audio after its cue")
        if length <= 0:
            raise BeatloomError(f"{track.asset_id}: clip has no renderable frames")
        original_start = incoming["decks"]["B"]["source_frame"] if incoming else 0
        clips.append(Clip(track, pcm, entry, original_start, exit_frame, start, length, ratio))
        if outgoing:
            start = transitions[-1].start
    end = clips[-1].start + clips[-1].frames
    if end > MAX_WAV_FRAMES:
        raise BeatloomError("Session exceeds the stereo 24-bit RIFF WAV size limit")
    return Schedule(tuple(clips), tuple(transitions), end)
