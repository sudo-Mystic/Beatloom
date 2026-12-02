"""Bounded-memory stereo reference rendering into a WAV and JSON handoff."""

import hashlib
import json
import math
import wave
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, Iterator

import numpy as np
from scipy import signal

from autodj import BeatloomError
from autodj.analysis import dbfs
from autodj.audio import BLOCK, CHANNELS, FRAME_BYTES, RATE, FFmpeg, read_frames
from autodj.plans import EQ, GAIN, Clip, Schedule, Session, Transition, compile_session

FADE = RATE // 200  # 5 ms; used at session edges and stretched cue seams.
SAMPLE_CEILING = 10 ** (-1 / 20)
SILENCE_THRESHOLD = 1e-5  # -100 dBFS per sample, for observation only.
EQ_LOOKAHEAD = 512
LOW_KERNEL = signal.firwin(2 * EQ_LOOKAHEAD + 1, 200, fs=RATE)[:, None]
HIGH_KERNEL = signal.firwin(2 * EQ_LOOKAHEAD + 1, 2_000, fs=RATE, pass_zero=False)[:, None]
OVERLAP_WINDOW = RATE // 50
OVERLAP_FLOOR_DBFS = -45


@dataclass(frozen=True)
class Prepared:
    path: Path
    offset: int

    @contextmanager
    def open_at(self, frame: int) -> Iterator[BinaryIO]:
        with self.path.open("rb") as stream:
            stream.seek((self.offset + frame) * FRAME_BYTES)
            yield stream


def _copy(source: BinaryIO, dest: BinaryIO, frames: int) -> None:
    for offset in range(0, frames, BLOCK):
        dest.write(read_frames(source, min(BLOCK, frames - offset)).tobytes())


def _stretch_span(
    adapter: FFmpeg, clip: Clip, start: int, source_frames: int, target: int, dest: Path
) -> int:
    # Right-hand context lets atempo finish a cut without zero-padding. Only the
    # scheduled output interval is kept; the next span starts at the exact cue.
    context = min(source_frames + RATE // 10, clip.pcm.frames - start)
    available = adapter.stretch(clip.pcm, start, context, clip.tempo_ratio, dest)
    shortfall = max(target - available, 0)
    if shortfall > min(RATE // 20, available - 1):
        raise BeatloomError(f"{clip.track.asset_id}: tempo adapter could not fill the planned span")
    if shortfall:
        # At the physical end of a track, extend the actual audio by at most
        # 50 ms without inserting a silent buffer or changing scheduled time.
        with dest.open("r+b") as raw:
            raw.seek((available - shortfall - 1) * FRAME_BYTES)
            edge = read_frames(raw, shortfall + 1)
            raw.write(edge[-2::-1].tobytes())
    return shortfall


def _prepare(
    schedule: Schedule, adapter: FFmpeg, work: Path
) -> tuple[list[Prepared], int]:
    cache = {}
    inputs = []
    corrections = 0
    for i, clip in enumerate(schedule.clips):
        if clip.tempo_ratio == 1:
            inputs.append(Prepared(clip.pcm.path, clip.source_start))
            continue
        key = (clip.pcm.path, clip.source_start, clip.source_exit, clip.frames, clip.tempo_ratio)
        if key not in cache:
            dest = work / f"stretched-{i}.raw"
            if clip.source_exit is None:
                source_frames = min(clip.pcm.frames - clip.source_start,
                                    math.ceil(clip.frames * clip.tempo_ratio))
                fill = _stretch_span(adapter, clip, clip.source_start,
                                     source_frames, clip.frames, dest)
            else:
                overlap = schedule.transitions[i].frames
                before = clip.frames - overlap
                seam = min(FADE, overlap) if before else 0
                after_path = work / "tempo-after.raw"
                fill = _stretch_span(
                    adapter, clip, clip.source_exit, math.ceil(overlap * clip.tempo_ratio),
                    overlap, after_path,
                )
                if before:
                    before_path = work / "tempo-before.raw"
                    fill += _stretch_span(adapter, clip, clip.source_start,
                                          clip.source_exit - clip.source_start,
                                          before + seam, before_path)
                    with dest.open("wb") as target, before_path.open("rb") as left, \
                            after_path.open("rb") as right:
                        _copy(left, target, before)
                        progress = np.arange(seam, dtype=np.float32)[:, None] / seam
                        blend = (1 - progress) * read_frames(left, seam)
                        blend += progress * read_frames(right, seam)
                        target.write(blend.astype("<f4", copy=False).tobytes())
                        _copy(right, target, overlap - seam)
                else:
                    with dest.open("wb") as target, after_path.open("rb") as right:
                        _copy(right, target, overlap)
            cache[key] = (Prepared(dest, 0), fill)
        prepared, fill = cache[key]
        inputs.append(prepared)
        corrections += fill
    return inputs, corrections


def _curve(lane: tuple[str, tuple[tuple[int, float], ...]], frames: np.ndarray) -> np.ndarray:
    mode, points = lane
    knots, values = np.asarray(points).T
    segment = np.searchsorted(knots, frames, side="right") - 1
    delta = values[segment + 1] - values[segment]
    t = (frames - knots[segment]) / (knots[segment + 1] - knots[segment])
    if mode == "equal_power_in":
        t = np.sin(t * np.pi / 2)
    elif mode == "equal_power_out":
        t = 1 - np.cos(t * np.pi / 2)
    return (values[segment] + delta * t)[:, None]


class _Deck:
    def __init__(self, transition: Transition, deck: str, stream: BinaryIO) -> None:
        self.gain = transition.lanes[deck, GAIN]
        self.eq = {name: transition.lanes[deck, name] for name in EQ
                   if (deck, name) in transition.lanes}
        self.stream = stream
        if self.eq:
            initial = min(transition.frames, EQ_LOOKAHEAD)
            self.remaining = transition.frames - initial
            self.context = np.pad(read_frames(stream, initial),
                                  ((EQ_LOOKAHEAD, EQ_LOOKAHEAD - initial), (0, 0)))

    def mix_block(self, position: np.ndarray) -> np.ndarray:
        count = len(position)
        if not self.eq:
            return read_frames(self.stream, count) * _curve(self.gain, position)
        # Centered linear-phase bands avoid a phase mismatch between the dry and
        # cut signals. Keep context across blocks without delaying the mix.
        count_to_read = min(count, self.remaining)
        self.remaining -= count_to_read
        ahead = np.pad(read_frames(self.stream, count_to_read), ((0, count - count_to_read), (0, 0)))
        padded = np.concatenate((self.context, ahead))
        self.context = padded[count:]
        audio = padded[EQ_LOOKAHEAD:EQ_LOOKAHEAD + count]
        low = signal.oaconvolve(padded, LOW_KERNEL, mode="valid", axes=0)
        high = signal.oaconvolve(padded, HIGH_KERNEL, mode="valid", axes=0)
        base = audio.astype(np.float64)
        for name, band in zip(EQ, (low, audio - low - high, high)):
            if name in self.eq:
                base += band * (10 ** (_curve(self.eq[name], position) / 20) - 1)
        return base * _curve(self.gain, position)


class _OverlapMeter:
    """Measure the actual post-envelope deck signals, before they are summed."""

    def __init__(self, transition: Transition) -> None:
        self.transition = transition
        self.edges = np.append(np.arange(0, transition.frames, OVERLAP_WINDOW), transition.frames)
        self.power = np.zeros((2, len(self.edges) - 1))

    def observe(self, position: np.ndarray, left: np.ndarray, right: np.ndarray) -> None:
        bins = position // OVERLAP_WINDOW
        start, end = bins[0], bins[-1] + 1
        for deck, samples in enumerate((left, right)):
            energy = np.einsum("ij,ij->i", samples, samples, dtype=np.float64) / CHANNELS
            self.power[deck, start:end] += np.bincount(bins - start, weights=energy)

    def report(self, master_scale: float) -> dict:
        frames = np.diff(self.edges)
        floor = 10 ** (OVERLAP_FLOOR_DBFS / 10)
        audible = self.power * master_scale**2 / frames >= floor
        both = audible.all(axis=0)
        changes = np.flatnonzero(np.diff(both.astype(np.int8), prepend=0, append=0))
        starts, stops = changes[::2], changes[1::2]
        longest = int((self.edges[stops] - self.edges[starts]).max(initial=0))
        return {
            "plan_id": self.transition.plan_id,
            "scheduled_frames": self.transition.frames,
            "both_active_frames": int(frames[both].sum()),
            "longest_both_active_frames": longest,
        }


def _solo(prepared: Prepared, start: int, count: int) -> Iterator[np.ndarray]:
    with prepared.open_at(start) as source:
        for offset in range(0, count, BLOCK):
            yield read_frames(source, min(BLOCK, count - offset))


def _mix(
    schedule: Schedule, prepared: list[Prepared], meters: list[_OverlapMeter]
) -> Iterator[np.ndarray]:
    cursor = 0
    for i, transition in enumerate(schedule.transitions):
        left_clip = schedule.clips[i]
        yield from _solo(prepared[i], cursor - left_clip.start, transition.start - cursor)
        with prepared[i].open_at(transition.start - left_clip.start) as left, \
                prepared[i + 1].open_at(0) as right:
            left_deck, right_deck = _Deck(transition, "A", left), _Deck(transition, "B", right)
            for offset in range(0, transition.frames, BLOCK):
                count = min(BLOCK, transition.frames - offset)
                position = np.arange(offset, offset + count)
                outgoing = left_deck.mix_block(position)
                incoming = right_deck.mix_block(position)
                meters[i].observe(position, outgoing, incoming)
                yield outgoing + incoming
        cursor = transition.start + transition.frames
    yield from _solo(prepared[-1], cursor - schedule.clips[-1].start, schedule.frames - cursor)


def _measure_mix(
    schedule: Schedule, prepared: list[Prepared], meters: list[_OverlapMeter], raw: Path
) -> float:
    peak, cursor = 0.0, 0
    fade = min(FADE, schedule.frames // 2)
    with raw.open("wb") as output:
        for block in _mix(schedule, prepared, meters):
            samples = block.astype("<f4", copy=True)
            if fade:
                # Most blocks are interior and do not need an envelope.
                if cursor < fade:
                    n = min(fade - cursor, len(samples))
                    samples[:n] *= (np.arange(cursor, cursor + n) / fade)[:, None]
                if cursor + len(samples) > schedule.frames - fade:
                    n = min(cursor + len(samples) - (schedule.frames - fade), len(samples))
                    remaining = schedule.frames - cursor - len(samples)
                    samples[-n:] *= (np.arange(remaining + n - 1, remaining - 1, -1) / fade)[:, None]
            if not np.isfinite(samples).all():
                raise BeatloomError("Mix produced non-finite samples")
            peak = max(peak, float(np.max(np.abs(samples))))
            output.write(samples.tobytes())
            cursor += len(samples)
    if cursor != schedule.frames:
        raise BeatloomError(f"Mixer produced {cursor} frames; expected {schedule.frames}")
    return peak


def _write_wave(raw: Path, path: Path, frames: int, scale: float) -> int:
    longest = trailing = 0
    with raw.open("rb") as mix, wave.open(str(path), "wb") as wav:
        wav.setparams((CHANNELS, 3, RATE, frames, "NONE", "not compressed"))
        for offset in range(0, frames, BLOCK):
            samples = read_frames(mix, min(BLOCK, frames - offset)) * scale
            quiet = (np.max(np.abs(samples), axis=1) <= SILENCE_THRESHOLD).astype(np.int8)
            run_edges = np.flatnonzero(np.diff(quiet, prepend=0, append=0)).reshape(-1, 2)
            if run_edges.size:
                lengths = run_edges[:, 1] - run_edges[:, 0]
                if run_edges[0, 0] == 0:
                    lengths[0] += trailing
                longest = max(longest, int(lengths.max()))
                trailing = int(lengths[-1]) if run_edges[-1, 1] == len(samples) else 0
            else:
                trailing = 0
            pcm24 = np.rint(samples * 8_388_607).astype("<i4").view(np.uint8)
            wav.writeframesraw(pcm24.reshape(-1, 4)[:, :3].tobytes())
    return longest


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _overlap_only(schedule: Schedule, plan: dict) -> Schedule:
    outgoing, incoming = schedule.clips
    transition = schedule.transitions[0]
    assert outgoing.source_exit is not None
    deck_a = replace(outgoing, source_start=outgoing.source_exit,
                     original_start=plan["decks"]["A"]["source_frame"], frames=transition.frames)
    deck_b = replace(incoming, start=0, frames=transition.frames)
    return Schedule((deck_a, deck_b), (replace(transition, start=0),), transition.frames)


def render_session(session: Session, output: Path | None, *, preview: int | None = None) -> dict:
    """Validate and optionally render. A completed bundle is published in one rename."""
    if preview is not None:
        transitions = len(session.transitions)
        if transitions == 0:
            raise BeatloomError("This session has no transition to preview")
        if not 1 <= preview <= transitions:
            raise BeatloomError(f"Transition number must be between 1 and {transitions}")
        index = preview - 1
        session = Session(session.tracks[index:index + 2], (session.transitions[index],))
    if output is not None:
        output = output.absolute()
        if output.exists() or output.is_symlink():
            raise BeatloomError(f"Output directory already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
    adapter = FFmpeg()
    with TemporaryDirectory(prefix=".beatloom-", dir=output.parent if output else None) as temp:
        work = Path(temp)
        decoded = {}
        for i, track in enumerate(session.tracks):
            if track.path not in decoded:
                decoded[track.path] = adapter.decode(track.path, work / f"decoded-{i}.raw")
        schedule = compile_session(session, decoded)
        if preview is not None:
            schedule = _overlap_only(schedule, session.transitions[0])
        cues = schedule.cue_sheet()
        if preview is not None:
            cues["preview_of_transition"] = preview
        if output is None:
            return cues
        prepared, correction = _prepare(schedule, adapter, work)
        mix = work / "mix.raw"
        meters = [_OverlapMeter(transition) for transition in schedule.transitions]
        peak = _measure_mix(schedule, prepared, meters, mix)
        scale = min(1.0, SAMPLE_CEILING / peak) if peak else 1.0
        bundle = work / "bundle"
        bundle.mkdir()
        wav = bundle / "mix.wav"
        quiet = _write_wave(mix, wav, schedule.frames, scale)
        loudness = adapter.loudness(wav)
        true_peak = loudness["true_peak_dbtp"]
        if true_peak is not None and true_peak > -1:
            scale *= 10 ** ((-1.1 - true_peak) / 20)
            quiet = _write_wave(mix, wav, schedule.frames, scale)
            loudness = adapter.loudness(wav)
        with wav.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        metrics = {
            "sample_rate": RATE,
            "channels": CHANNELS,
            "duration_frames": schedule.frames,
            "duration_seconds": schedule.frames / RATE,
            "peak_dbfs": dbfs(peak * scale),
            **loudness,
            "applied_gain_db": dbfs(scale),
            "max_near_silent_frames": quiet,
            "near_silence_threshold_dbfs": dbfs(SILENCE_THRESHOLD),
            "deck_activity_window_frames": OVERLAP_WINDOW,
            "deck_activity_floor_dbfs": OVERLAP_FLOOR_DBFS,
            "deck_overlap": [meter.report(scale) for meter in meters],
            "tempo_shortfall_reflection_frames": correction,
            "wav_sha256": digest,
            "adapter": adapter.version(),
        }
        _write_json(bundle / "cues.json", cues)
        _write_json(bundle / "metrics.json", metrics)
        if output.exists() or output.is_symlink():
            raise BeatloomError(f"Output directory already exists: {output}")
        bundle.rename(output)
        return {"output": str(output), **metrics}
