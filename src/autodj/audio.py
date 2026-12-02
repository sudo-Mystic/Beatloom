"""Native FFmpeg subprocess adapter and the canonical PCM representation."""

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from autodj import BeatloomError

RATE = 48_000
CHANNELS = 2
FRAME_BYTES = CHANNELS * 4
BLOCK = 65_536
FORMATS = {".wav": "wav", ".flac": "flac", ".mp3": "mp3"}


@dataclass(frozen=True)
class PCM:
    path: Path
    frames: int
    source_rate: int
    source_channels: int


def read_frames(stream: BinaryIO, frames: int) -> np.ndarray:
    data = stream.read(frames * FRAME_BYTES)
    if len(data) != frames * FRAME_BYTES:
        raise BeatloomError("Unexpected end of canonical PCM")
    samples = np.frombuffer(data, dtype="<f4").reshape(-1, CHANNELS)
    if not np.isfinite(samples).all():
        raise BeatloomError("Audio contains non-finite samples")
    return samples


class FFmpeg:
    def __init__(self) -> None:
        self.ffmpeg = self._executable("ffmpeg")
        self.ffprobe = self._executable("ffprobe")

    @staticmethod
    def _executable(name: str) -> str:
        configured = os.environ.get(f"BEATLOOM_{name.upper()}", name)
        path = shutil.which(configured)
        if path is None:
            raise BeatloomError(f"{name} was not found; install FFmpeg and put both tools on PATH")
        return path

    @staticmethod
    def _run(command: list[str], *, label: str) -> subprocess.CompletedProcess[str]:
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, encoding="utf-8", errors="replace"
            )
        except OSError as exc:
            raise BeatloomError(f"{label}: {exc}") from exc
        if result.returncode:
            # FFmpeg's diagnostic prefixes can include a process-local address.
            diagnostic = re.sub(r" @ (?:0x)?[0-9a-fA-F]+(?=\])", "", result.stderr)
            detail = diagnostic.strip()[-1800:] or f"exit code {result.returncode}"
            raise BeatloomError(f"{label}: {detail}")
        return result

    def version(self) -> str:
        return self._run([self.ffmpeg, "-version"], label="FFmpeg version").stdout.splitlines()[0]

    def decode(self, source: Path, dest: Path) -> PCM:
        audio_format = FORMATS.get(source.suffix.lower())
        if audio_format is None:
            raise BeatloomError(f"Unsupported audio format: {source.name} (expected WAV, FLAC or MP3)")
        source = source.resolve()
        input_args = ["-protocol_whitelist", "file,pipe", "-f", audio_format, "-i", str(source)]
        info = self._run(
            [self.ffprobe, "-v", "error", *input_args, "-select_streams", "a:0",
             "-show_entries", "stream=sample_rate,channels", "-of", "json"],
            label=f"Cannot probe {source.name}",
        )
        try:
            stream = json.loads(info.stdout)["streams"][0]
            source_rate = int(stream["sample_rate"])
            channels = int(stream["channels"])
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            raise BeatloomError(f"No usable audio stream in {source.name}") from exc
        if source_rate <= 0 or channels <= 0:
            raise BeatloomError(f"No usable audio stream in {source.name}")

        self._run(
            [self.ffmpeg, "-nostdin", "-v", "error", "-xerror", "-threads", "1",
             *input_args, "-map", "0:a:0", "-filter_threads", "1", "-ac", str(CHANNELS),
             "-ar", str(RATE), "-c:a", "pcm_f32le", "-f", "f32le", "-y", str(dest)],
            label=f"Cannot decode {source.name}",
        )
        size = dest.stat().st_size
        if size == 0 or size % FRAME_BYTES:
            raise BeatloomError(f"Decoded audio is empty or incomplete: {source.name}")
        return PCM(dest, size // FRAME_BYTES, source_rate, channels)

    def stretch(
        self, pcm: PCM, start: int, frames: int, ratio: float, dest: Path
    ) -> int:
        """Stretch a cued span at constant tempo while retaining its pitch."""
        self._run(
            [self.ffmpeg, "-nostdin", "-v", "error", "-xerror", "-filter_threads", "1",
             "-f", "f32le", "-ar", str(RATE), "-ac", str(CHANNELS),
             "-skip_initial_bytes", str(start * FRAME_BYTES), "-i", str(pcm.path),
             "-af", f"atrim=end_sample={frames},atempo={ratio:.17g}",
             "-c:a", "pcm_f32le", "-f", "f32le", "-y", str(dest)],
            label="Cannot stretch audio",
        )
        size = dest.stat().st_size
        if size == 0 or size % FRAME_BYTES:
            raise BeatloomError("Tempo adapter returned empty or incomplete audio")
        return size // FRAME_BYTES

    def loudness(self, wav: Path) -> dict[str, float | None]:
        result = self._run(
            [self.ffmpeg, "-nostdin", "-hide_banner", "-nostats", "-loglevel", "info",
             "-i", str(wav), "-af", "ebur128=framelog=verbose:peak=true", "-f", "null", "-"],
            label="Cannot measure render loudness",
        )
        summary = result.stderr.rsplit("Summary:", 1)[-1]
        return {
            "integrated_lufs": self._measurement(summary, "I:", "LUFS"),
            "true_peak_dbtp": self._measurement(summary, "Peak:", "dBFS"),
        }

    @staticmethod
    def _measurement(summary: str, label: str, unit: str) -> float | None:
        for line in summary.splitlines():
            text = line.strip()
            if text.startswith(label) and text.endswith(unit):
                value = float(text[len(label):-len(unit)].strip())
                return value if np.isfinite(value) else None
        raise BeatloomError(f"FFmpeg loudness summary did not contain {label}")
