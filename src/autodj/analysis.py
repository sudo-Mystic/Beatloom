"""Deterministic steady-tempo analysis with separate beat and meter confidence."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import fft, signal

from autodj.audio import RATE, PCM, read_frames

EXTRACTOR = "steady-4-4@2"
HOP = 480
WINDOW = 2_048
TICK_RATE = RATE / HOP
BANDS = (35, 180, 600, 2_000, 8_000)
NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
KEY_PROFILES = {
    "major": (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
    "minor": (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17),
}


def dbfs(amplitude: float) -> float | None:
    return round(20 * math.log10(amplitude), 3) if amplitude > 0 else None


def _key(chroma: np.ndarray) -> dict | None:
    if chroma.sum() == 0 or chroma.std() == 0:
        return None
    matches = sorted(
        (float(np.corrcoef(chroma, np.roll(profile, note))[0, 1]), note, mode)
        for mode, profile in KEY_PROFILES.items()
        for note in range(12)
    )
    score, note, mode = matches[-1]
    margin = score - matches[-2][0]
    return {"name": f"{NOTES[note]} {mode}", "margin": round(margin, 3)} if margin >= 0.05 else None


def _features(pcm: PCM) -> tuple[np.ndarray, np.ndarray, float, float]:
    bands = []
    peak = power = 0.0
    spectrum = np.zeros(WINDOW // 2 + 1)
    carry = np.zeros(WINDOW - HOP, dtype=np.float32)
    window = signal.windows.hann(WINDOW, sym=False).astype(np.float32)
    frequencies = fft.rfftfreq(WINDOW, 1 / RATE)
    edges = np.searchsorted(frequencies, BANDS)
    with pcm.path.open("rb") as source:
        for offset in range(0, pcm.frames, HOP * 256):
            block = read_frames(source, min(HOP * 256, pcm.frames - offset))
            peak = max(peak, float(np.max(np.abs(block))))
            power += float(np.einsum("ij,ij->", block, block, dtype=np.float64))
            mono = block.mean(axis=1)
            # Preserve onset evidence for strongly anti-phase stereo.
            if np.linalg.norm(mono) < 0.1 * np.linalg.norm(block[:, 0]):
                mono = block[:, 0]
            padded = np.concatenate((carry, np.pad(mono, (0, (-len(mono)) % HOP))))
            views = sliding_window_view(padded, WINDOW)[::HOP]
            magnitudes = np.abs(fft.rfft(views * window, axis=1))
            spectrum += magnitudes.sum(axis=0, dtype=np.float64)
            bands.append(np.stack([
                magnitudes[:, lo:hi].mean(axis=1) for lo, hi in zip(edges[:-1], edges[1:])
            ], axis=1))
            carry = padded[-(WINDOW - HOP):]

    pitched = (frequencies >= 115) & (frequencies <= 4_000)
    notes = np.rint(69 + 12 * np.log2(frequencies[pitched] / 440)).astype(int)
    chroma = np.bincount(notes % 12, weights=spectrum[pitched], minlength=12)
    return np.concatenate(bands), chroma, peak, math.sqrt(power / (2 * pcm.frames))


@dataclass(frozen=True)
class Grid:
    ticks: np.ndarray
    bpm: float
    confidence: float
    downbeat_offset: int | None
    downbeat_confidence: float


def _beat_grid(bands: np.ndarray) -> tuple[Grid | None, str | None]:
    if len(bands) < 8 * TICK_RATE:
        return None, "too_short_for_steady_grid"
    noise = np.maximum(np.percentile(bands, 50, axis=0), bands.max(axis=0) * 0.02)
    envelope = np.log1p(bands / np.maximum(noise, 1e-8))
    flux = np.maximum(0, np.diff(envelope, axis=0, prepend=envelope[:1]))
    onset = flux @ np.array([0.45, 0.25, 0.20, 0.10])
    if onset.max() < 0.04 or bands.max() < 1e-5:
        return None, "insufficient_onsets"
    peaks, _ = signal.find_peaks(onset, distance=8, prominence=onset.max() * 0.09)
    if len(peaks) < 9:
        return None, "insufficient_onsets"

    centered = onset - onset.mean()
    corr = signal.fftconvolve(centered, centered[::-1], mode="full")[len(onset) - 1:]
    corr /= corr[0]
    lags = np.arange(round(60 * TICK_RATE / 180), round(60 * TICK_RATE / 70) + 1)
    scores = corr[lags] + 0.25 * corr[lags * 2] - 0.15 * np.maximum(corr[lags // 2], 0)
    lag = lags[np.argmax(scores)]
    if corr[lag] < 0.22:
        return None, "unstable_or_unsupported_tempo"

    gaps = np.diff(peaks)
    steps = np.rint(gaps / lag).astype(int)
    plausible = (steps >= 1) & (steps <= 4) & (np.abs(gaps - steps * lag) <= 0.12 * lag)
    if plausible.sum() < 7:
        return None, "unstable_or_unsupported_tempo"
    period = float(gaps[plausible].sum() / steps[plausible].sum())
    phases = np.arange(round(period))
    distance = np.abs((peaks[:, None] - phases + period / 2) % period - period / 2)
    weights = onset[peaks]
    anchor = phases[np.argmax(weights @ np.exp(-0.5 * (distance / 2) ** 2))]
    numbers = np.rint((peaks - anchor) / period)
    on_grid = np.abs(peaks - (anchor + numbers * period)) <= min(5, period * 0.13)
    if on_grid.sum() < 8:
        return None, "unstable_or_unsupported_tempo"
    period, anchor = np.polyfit(numbers[on_grid], peaks[on_grid], 1, w=weights[on_grid] ** 0.5)
    residual = np.abs(peaks - (anchor + numbers * period))
    on_grid = residual <= min(5, period * 0.13)
    first = math.ceil(-anchor / period)
    last = math.floor((len(onset) - 1 - anchor) / period)
    if last - first < 7:
        return None, "unstable_or_unsupported_tempo"
    coverage = np.unique(numbers[on_grid]).size / (last - first + 1)
    salience = weights[on_grid].sum() / weights.sum()
    confidence = float(np.clip(min(coverage, salience) * (0.70 + 0.30 * corr[lag]), 0, 1))
    if confidence < 0.58:
        return None, "unstable_or_unsupported_tempo"

    ticks = anchor + np.arange(first, last + 1) * period
    nearest = np.rint(ticks).astype(int)
    accents = np.array([bands[max(0, i - 2):i + 4, 0].max() for i in nearest])
    positions = np.array([np.median(accents[n::4]) for n in range(4)])
    order = np.argsort(positions)
    margin = float((positions[order[-1]] - positions[order[-2]]) /
                   max(positions[order[-1]], 1e-8))
    downbeat = int(order[-1]) if margin >= 0.16 else None
    return Grid(ticks, 60 * TICK_RATE / period, confidence, downbeat, margin), None


def analyze_pcm(pcm: PCM, source: Path) -> dict:
    bands, chroma, peak, rms = _features(pcm)
    grid, reason = _beat_grid(bands)
    band_power = np.mean(np.square(bands, dtype=np.float64), axis=0)
    total_band_power = float(band_power.sum())
    report = {
        "format": source.suffix.lower().lstrip("."),
        "source_rate": pcm.source_rate,
        "source_channels": pcm.source_channels,
        "canonical_rate": RATE,
        "canonical_frames": pcm.frames,
        "duration_seconds": pcm.frames / RATE,
        "peak_dbfs": dbfs(peak),
        "rms_dbfs": dbfs(rms),
        "low_band_share": round(float(band_power[0]) / total_band_power, 4)
        if total_band_power else 0.0,
        "key_candidate": _key(chroma),
        "bpm": None,
        "beat_confidence": 0.0,
        "downbeat_confidence": 0.0,
        "beat_source_frames": [],
        "downbeat_source_frames": [],
        "phrase_cue_source_frames": [],
        "abstention": reason,
    }
    if grid is None:
        return report
    beats = np.rint(grid.ticks * pcm.source_rate / TICK_RATE).astype(int).tolist()
    downbeats = beats[grid.downbeat_offset::4] if grid.downbeat_offset is not None else []
    report.update(
        bpm=round(float(grid.bpm), 3),
        beat_confidence=round(grid.confidence, 3),
        downbeat_confidence=round(grid.downbeat_confidence, 3),
        beat_source_frames=beats,
        downbeat_source_frames=downbeats,
        phrase_cue_source_frames=downbeats[:-4:8],
        abstention=None if downbeats else "ambiguous_4_4_downbeat",
    )
    return report
