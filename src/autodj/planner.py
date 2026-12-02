"""Deterministic selection and bounded transition search over analyzed local audio."""

import hashlib
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from autodj import BeatloomError
from autodj.analysis import NOTES
from autodj.audio import RATE, PCM
from autodj.library import analyze_sources, discover, fingerprint
from autodj.plans import Session, Track, canonical_frame, compile_session
from autodj.transitions import transition_plan

BEAM_WIDTH = 6
RETRIEVAL_LIMIT = 8
SET_TRACK_LIMIT = 64
BLEND_LENGTHS = (16, 32, 64, 128)
UNSYNCED_SECONDS = (6, 4, 2)


@dataclass(frozen=True)
class Cue:
    native: int
    canonical: int
    phrase: bool = False


START = Cue(0, 0)


@dataclass(frozen=True)
class Source:
    track: Track
    pcm: PCM
    rms: float
    energy: float
    bass: float
    ratio: float
    bpm: float | None
    key: int | None
    cues: tuple[Cue, ...]
    audible_spans: tuple[tuple[int, int], ...]
    pulse_spans: tuple[tuple[int, int], ...]
    beat_confidence: float
    downbeat_confidence: float

    def deck(self, cue: Cue) -> dict:
        return {"asset_id": self.track.asset_id, "source_frame": cue.native,
                "source_rate": self.pcm.source_rate, "tempo_ratio": self.ratio}

    def audible(self, cue: Cue, frames: int) -> bool:
        end = cue.canonical + math.ceil(frames * self.ratio)
        return any(start <= cue.canonical and end <= stop for start, stop in self.audible_spans)

    def aligned(self, cue: Cue, frames: int) -> bool:
        end = cue.canonical + math.ceil(frames * self.ratio)
        return self.audible(cue, frames) and (
            not self.pulse_spans
            or any(start <= cue.canonical and end <= stop for start, stop in self.pulse_spans)
        )


@dataclass(frozen=True)
class Choice:
    outgoing: Cue
    incoming: Cue
    technique: str
    beats: int
    frames: int
    start: int
    terms: dict[str, float]
    alignment: str
    fallback: str | None

    @property
    def cost(self) -> float:
        return sum(self.terms.values())


@dataclass(frozen=True)
class State:
    sources: tuple[Source, ...]
    choices: tuple[Choice, ...]
    start: int
    entry: Cue
    end: int
    cost: float

    @property
    def current(self) -> Source:
        return self.sources[-1]

    @property
    def incoming_frames(self) -> int:
        return self.choices[-1].frames if self.choices else 0


def _sound_key(report: dict) -> int | None:
    candidate = report["key_candidate"]
    if not candidate:
        return None
    note, mode = candidate["name"].split()
    return (NOTES.index(note) + (3 if mode == "minor" else 0)) % 12


def _trusted_tempo(report: dict) -> bool:
    return bool(report["bpm"]) and (
        bool(report["pulse_spans_canonical_frames"])
        or (report["abstention"] is None and report["beat_confidence"] >= 0.65
            and bool(report["downbeat_source_frames"]))
    )


def _source(report: dict, master_bpm: float, rms_floor: float, span: float) -> Source:
    path = Path(report["path"])
    pcm = PCM(path, report["canonical_frames"], report["source_rate"], report["source_channels"])
    bpm = report["bpm"]
    confidence = report["beat_confidence"]
    ratio = master_bpm / bpm if bpm else 1.0
    sync = _trusted_tempo(report) and 0.8 <= ratio <= 1.25
    pulse_spans = tuple(tuple(pair) for pair in report["pulse_spans_canonical_frames"]) if sync else ()
    phrases = set(report["phrase_cue_source_frames"])
    positions = report["beat_source_frames"] if pulse_spans else report["downbeat_source_frames"]
    cues = tuple(
        Cue(native, canonical_frame(native, pcm.source_rate), native in phrases)
        for native in positions
    ) if sync else ()
    return Source(
        Track(f"sha256:{report['sha256']}", path), pcm, report["rms_dbfs"],
        (report["rms_dbfs"] - rms_floor) / span if span else 0.5,
        report["low_band_share"], ratio if sync else 1.0, bpm, _sound_key(report), cues,
        tuple(tuple(pair) for pair in report["audible_spans_canonical_frames"]), pulse_spans,
        confidence, report["downbeat_confidence"],
    )


def _energy_target(progress: float) -> float:
    # Start lower, build through the first three quarters, then release.
    progress = max(0.0, min(progress, 1.0))
    return 0.25 + 0.60 * min(progress / 0.75, (1.35 - progress) / 0.60)


def _track_terms(left: Source, right: Source, progress: float) -> dict[str, float]:
    key_distance = 0
    if left.key is not None and right.key is not None:
        fifths = (7 * (left.key - right.key)) % 12
        key_distance = min(fifths, 12 - fifths)
    return {
        "energy_target": 0.28 * abs(right.energy - _energy_target(progress)),
        "level_discontinuity": min(0.25, abs(left.rms - right.rms) / 48),
        "tempo_stretch": 0.55 * (abs(math.log2(left.ratio)) + abs(math.log2(right.ratio))),
        "key_distance": 0.025 * key_distance,
        "grid_confidence": 0.12 * (2 - left.beat_confidence - right.beat_confidence),
    }


def _advance(state: State, cue: Cue) -> int:
    return round((cue.canonical - state.entry.canonical) / state.current.ratio)


def _tail(source: Source, entry: Cue) -> int:
    return math.floor((source.pcm.frames - entry.canonical) / source.ratio)


def _fits(state: State, cue: Cue, frames: int, minimum: int) -> bool:
    return (
        state.entry.canonical <= cue.canonical
        and _advance(state, cue) >= minimum
        and cue.canonical + math.ceil(frames * state.current.ratio) <= state.current.pcm.frames
    )


def _choice(
    state: State, right: Source, left_cue: Cue, right_cue: Cue, technique: str,
    beats: int, frames: int, target: int, fallback: str | None,
) -> Choice:
    start = state.start + _advance(state, left_cue)
    terms = _track_terms(state.current, right, start / target)
    collision = min(state.current.bass, right.bass)
    terms["cue_position"] = 0.06 * (2 - left_cue.phrase - right_cue.phrase)
    terms["beat_length"] = 0.045 * abs(math.log2(beats / 16))
    terms["low_band_overlap"] = {
        "phrase_blend": 0.30 * collision,
        "bass_swap": 0.06 + 0.08 * collision,
    }[technique]
    terms["technique_repetition"] = (
        0.08 if state.choices and state.choices[-1].technique == technique else 0.0
    )
    terms["unsynced_overlap"] = 0.9 if fallback else 0.0
    alignment = "pulse_grid" if state.current.pulse_spans or right.pulse_spans else "beat_grid"
    if fallback:
        alignment = "unsynced"
    return Choice(left_cue, right_cue, technique, beats, frames, start, terms, alignment, fallback)


def _aligned(state: State, right: Source, target: int, beat_frames: float) -> list[Choice]:
    left = state.current
    if not (left.cues and right.cues):
        return []
    minimum = max(round(8 * beat_frames), state.incoming_frames)
    lengths = (4, 8) if left.pulse_spans or right.pulse_spans else BLEND_LENGTHS
    styles = [(beats, technique) for beats in lengths
              for technique in ("phrase_blend", "bass_swap")]
    offers = []
    for beats, technique in styles:
        frames = round(beats * beat_frames)
        inbound = [cue for cue in right.cues if _tail(right, cue) >= frames
                   and right.aligned(cue, frames)]
        # Keep early entry candidates and one phrase landmark without silently
        # seeking into the last half of the incoming track.
        first_phrase = next((cue for cue in inbound[2:]
                             if cue.phrase and cue.canonical < right.pcm.frames // 2), None)
        if first_phrase:
            inbound = [*inbound[:2], first_phrase]
        else:
            inbound = inbound[:2]
        outbound = [cue for cue in left.cues if _fits(state, cue, frames, minimum)
                    and left.aligned(cue, frames)]
        for cue_in in inbound:
            goal = target - state.start - _tail(right, cue_in)
            near = sorted(outbound, key=lambda cue: (
                abs(_advance(state, cue) - goal) + (0 if cue.phrase else 2 * RATE),
                cue.native,
            ))[:2]
            if outbound and outbound[-1] not in near:
                near.append(outbound[-1])
            offers.extend(_choice(state, right, cue_out, cue_in, technique, beats, frames,
                                  target, None) for cue_out in near)
    return offers


def _native_cue(source: Source, frame: int) -> Cue:
    rate = source.pcm.source_rate
    native = round(frame * rate / RATE)
    return Cue(native, canonical_frame(native, rate))


def _safe_overlap(state: State, right: Source, target: int, beat_frames: float) -> list[Choice]:
    """Choose an energy-supported overlap without making a beat-phase claim."""
    left = state.current
    failure = "no_feasible_phrase_overlap" if left.cues and right.cues else "unqualified_grid_or_tempo"
    offers = []
    for seconds in UNSYNCED_SECONDS:
        beats = max(1, round(seconds * RATE / beat_frames))
        frames = round(beats * beat_frames)
        minimum = state.incoming_frames + frames
        first = state.entry.canonical + math.ceil(minimum * left.ratio)
        required = math.ceil(frames * left.ratio)
        inbound = []
        for start, stop in right.audible_spans:
            # Leave a one-source-sample margin only when position rounding
            # would otherwise put the entry just before the audible span.
            cue = _native_cue(right, start)
            if cue.canonical < start:
                cue = Cue(cue.native + 1, canonical_frame(cue.native + 1, right.pcm.source_rate))
            if cue.canonical + math.ceil(frames * right.ratio) <= stop:
                inbound.append(cue)
            if len(inbound) == 2:
                break
        for cue_in in inbound:
            wanted = state.entry.canonical + round(
                (target - state.start - _tail(right, cue_in)) * left.ratio
            )
            candidates = set()
            for start, stop in left.audible_spans:
                lo, hi = max(first, start), stop - required
                if lo <= hi:
                    fitted = min(hi, max(lo, wanted))
                    candidates.update((_native_cue(left, fitted), _native_cue(left, (lo + hi) // 2)))
            feasible = [cue for cue in candidates if _fits(state, cue, frames, minimum)
                        and left.audible(cue, frames)]
            feasible.sort(key=lambda cue: (abs(cue.canonical - wanted), cue.native))
            short = feasible[:2]
            if feasible:
                latest = max(feasible, key=lambda cue: cue.native)
                if latest not in short:
                    short.append(latest)
            for cue in short:
                for technique in ("phrase_blend", "bass_swap"):
                    offers.append(_choice(state, right, cue, cue_in, technique, beats, frames,
                                          target, failure))
    return offers


def _extend(state: State, source: Source, choice: Choice) -> State:
    return State(
        (*state.sources, source), (*state.choices, choice), choice.start, choice.incoming,
        choice.start + _tail(source, choice.incoming), state.cost + choice.cost,
    )


def _tie(seed: int, state: State) -> str:
    ids = [source.track.asset_id for source in state.sources]
    moves = [(c.outgoing.native, c.incoming.native, c.beats, c.technique) for c in state.choices]
    return hashlib.sha256(repr((seed, ids, moves)).encode()).hexdigest()


def _rank(state: State, target: int, seed: int) -> tuple[float, int, str]:
    duration_error = abs(state.end - target)
    mean_cost = state.cost / len(state.choices) if state.choices else 0.8
    return duration_error / RATE + 8 * mean_cost, duration_error, _tie(seed, state)


def _search(sources: list[Source], target: int, bpm: float, seed: int, min_tracks: int) -> State:
    beat_frames = RATE * 60 / bpm
    starters = [
        State((source,), (), 0, START, source.pcm.frames, 0.0) for source in sources
    ]
    beam = sorted(starters, key=lambda state: _rank(state, target, seed))[:BEAM_WIDTH]
    best = beam[0] if min_tracks == 1 else None
    largest = 1
    for _ in range(min(len(sources), SET_TRACK_LIMIT) - 1):
        successors = []
        for state in beam:
            if len(state.sources) >= min_tracks and state.start + state.incoming_frames >= target:
                continue  # An extension here cannot get closer to the requested end.
            used = {source.track.asset_id for source in state.sources}
            pool = sorted(
                (source for source in sources if source.track.asset_id not in used),
                key=lambda source: (
                    not (state.current.cues and source.cues),
                    sum(_track_terms(state.current, source, state.start / target).values()),
                    source.track.asset_id,
                ),
            )
            retrieved = 0
            for source in pool:
                offers = _aligned(state, source, target, beat_frames)
                if not offers:
                    offers = _safe_overlap(state, source, target, beat_frames)
                if offers:
                    retrieved += 1
                    successors.extend(_extend(state, source, offer) for offer in offers)
                if retrieved == RETRIEVAL_LIMIT:
                    break
        if not successors:
            break
        ranked = sorted(successors, key=lambda state: _rank(state, target, seed))
        largest = len(ranked[0].sources)
        if largest >= min_tracks and (best is None
                                      or _rank(ranked[0], target, seed) < _rank(best, target, seed)):
            best = ranked[0]
        # Keep paths ending on different tracks or time regions so that a single
        # attractive cue pair does not crowd out viable continuations.
        beam = []
        seen = set()
        for state in ranked:
            key = (state.current.track.asset_id, state.start // (8 * RATE))
            if key not in seen:
                beam.append(state)
                seen.add(key)
                if len(beam) == BEAM_WIDTH:
                    break
    if best is None:
        raise BeatloomError(f"No safe set with {min_tracks} tracks; search could fit {largest}. "
                            "Add compatible audio or lower --min-tracks.")
    return best


def _collect(
    inputs: list[Path], excludes: list[Path], database: Path,
) -> tuple[list[dict], list[dict]]:
    files = discover(inputs)
    banned = set(discover(excludes)) if excludes else set()
    banned_hashes = {fingerprint(path)[0] for path in banned}
    reports, skipped = [], []
    allowed = []
    for path in files:
        if path in banned:
            skipped.append({"path": str(path), "reason": "excluded"})
        else:
            allowed.append(path)
    analyzed, failed = analyze_sources(allowed, database) if allowed else ([], [])
    skipped.extend({**error, "reason": "analysis_failed"} for error in failed)
    seen = set()
    for report in analyzed:
        digest = report["sha256"]
        if digest in banned_hashes:
            reason = "matches_excluded_audio"
        elif digest in seen:
            reason = "duplicate_audio"
        elif report["rms_dbfs"] is None:
            reason = "silent_audio"
        else:
            reports.append(report)
            seen.add(digest)
            continue
        skipped.append({"path": report["path"], "reason": reason})
    if not reports:
        explanation = "; ".join(row.get("error", row["reason"]) for row in skipped[:3])
        raise BeatloomError(f"No usable audio remains for planning: {explanation}")
    return reports, sorted(skipped, key=lambda row: row["path"])


def create_plan(
    inputs: list[Path], database: Path, duration_seconds: float, *, seed: int = 0,
    master_bpm: float | None = None, excludes: list[Path] | None = None, min_tracks: int = 1,
) -> tuple[dict, dict]:
    if not math.isfinite(duration_seconds) or not 1 <= duration_seconds <= 3_600:
        raise BeatloomError("Plan duration must be between 1 second and 60 minutes")
    if master_bpm is not None and not 40 <= master_bpm <= 240:
        raise BeatloomError("Master BPM must be between 40 and 240")
    if not 1 <= min_tracks <= SET_TRACK_LIMIT:
        raise BeatloomError(f"Minimum tracks must be between 1 and {SET_TRACK_LIMIT}")
    reports, skipped = _collect(inputs, excludes or [], database)
    if len(reports) < min_tracks:
        raise BeatloomError(f"Need {min_tracks} distinct tracks; {len(reports)} are usable")
    bpms = [float(report["bpm"]) for report in reports if _trusted_tempo(report)]
    default_bpm = round(statistics.median(bpms), 3) if bpms else 120.0
    bpm = master_bpm if master_bpm is not None else default_bpm
    rms = [report["rms_dbfs"] for report in reports]
    floor = min(rms)
    sources = [_source(report, bpm, floor, max(rms) - floor) for report in reports]
    target = round(duration_seconds * RATE)
    selected = _search(sources, target, bpm, seed, min_tracks)
    transitions = [
        transition_plan(
            f"transition-{i + 1:03d}", choice.technique,
            selected.sources[i].deck(choice.outgoing), selected.sources[i + 1].deck(choice.incoming),
            beats=choice.beats, master_bpm=bpm,
        )
        for i, choice in enumerate(selected.choices)
    ]
    tracks = tuple(source.track for source in selected.sources)
    decoded = {source.track.path: source.pcm for source in selected.sources}
    schedule = compile_session(Session(tracks, tuple(transitions)), decoded)
    if schedule.frames != selected.end or any(
        transition.start != choice.start for transition, choice in
        zip(schedule.transitions, selected.choices)
    ):
        raise BeatloomError("Planner frame estimates disagree with the v0 compiler")
    manifest = {
        "version": 0,
        "tracks": [{"asset_id": track.asset_id, "path": str(track.path)} for track in tracks],
        "transitions": transitions,
    }
    decision = {
        "planner_version": "steady-offline@2",
        "seed": seed,
        "master_bpm": bpm,
        "target_seconds": duration_seconds,
        "duration_frames": schedule.frames,
        "duration_seconds": schedule.frames / RATE,
        "duration_delta_seconds": (schedule.frames - target) / RATE,
        "eligible_tracks": len(sources),
        "minimum_tracks": min_tracks,
        "skipped_inputs": skipped,
        "last_track_behavior": "play_to_end_with_fade",
        "search": {"beam_width": BEAM_WIDTH, "retrieval_limit": RETRIEVAL_LIMIT,
                   "max_tracks": SET_TRACK_LIMIT},
        "tracks": [
            {"asset_id": source.track.asset_id, "path": str(source.track.path),
             "bpm": source.bpm, "aligned_cues_eligible": bool(source.cues),
             "supported_pulse_sections": len(source.pulse_spans),
             "beat_confidence": source.beat_confidence, "downbeat_confidence": source.downbeat_confidence}
            for source in selected.sources
        ],
        "transitions": [
            {"plan_id": transition.plan_id, "technique": transition.technique,
             "start_frame": transition.start, "duration_frames": transition.frames,
             "score_penalties": {key: round(value, 6) for key, value in choice.terms.items()},
             "alignment": choice.alignment,
             "fallback": choice.fallback}
            for transition, choice in zip(schedule.transitions, selected.choices)
        ],
    }
    return manifest, decision


def publish_plan(output: Path, manifest: dict, decision: dict) -> dict:
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise BeatloomError(f"Output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".beatloom-plan-", dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        for name, content in (("session.json", manifest), ("decisions.json", decision)):
            (bundle / name).write_text(
                json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        if output.exists() or output.is_symlink():
            raise BeatloomError(f"Output directory already exists: {output}")
        bundle.rename(output)
    return {"plan": str(output / "session.json"), "decisions": str(output / "decisions.json"),
            "duration_seconds": decision["duration_seconds"],
            "duration_delta_seconds": decision["duration_delta_seconds"],
            "tracks": len(manifest["tracks"]), "transitions": len(manifest["transitions"])}
