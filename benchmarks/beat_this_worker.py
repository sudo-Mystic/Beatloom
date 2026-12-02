"""Run pinned Beat This! weights on local audio in an optional CPU environment."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

MODEL = "Beat This! final0"
PACKAGE_VERSION = "1.1.0"
CHECKPOINT_SHA256 = "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331"
SOURCE = "https://github.com/CPJKU/beat_this"
RATE = 22_050
FORMATS = {".wav": "wav", ".mp3": "mp3", ".flac": "flac"}


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def decode(path: Path) -> np.ndarray:
    ffmpeg = os.environ.get("BEATLOOM_FFMPEG", "ffmpeg")
    return np.frombuffer(subprocess.check_output([
        ffmpeg, "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file,pipe",
        "-f", FORMATS[path.suffix.lower()], "-i", str(path), "-map", "0:a:0", "-ac", "1",
        "-ar", str(RATE), "-f", "f32le", "-c:a", "pcm_f32le", "-",
    ]), dtype="<f4")


def run(inputs: list[Path], checkpoint: Path, threads: int) -> dict:
    if digest(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint does not match the pinned final0 SHA-256")
    if version("beat-this") != PACKAGE_VERSION:
        raise ValueError(f"Expected beat-this=={PACKAGE_VERSION}")
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    import torch
    from beat_this.inference import Audio2Beats

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    detector = Audio2Beats(checkpoint_path=str(checkpoint.resolve()), device="cpu", dbn=False)
    tracks = {}
    for path in inputs:
        path = path.resolve()
        if not path.is_file() or path.suffix.lower() not in FORMATS:
            raise ValueError(f"Expected a local WAV, MP3 or FLAC: {path}")
        before = digest(path)
        if before in tracks:
            continue
        start = time.perf_counter()
        waveform = decode(path)
        if not len(waveform) or not np.isfinite(waveform).all():
            raise ValueError(f"Audio is empty or invalid: {path}")
        beats, downbeats = detector(waveform, RATE)
        if digest(path) != before:
            raise ValueError(f"Recording changed during analysis: {path}")
        elapsed = round(time.perf_counter() - start, 3)
        duration = len(waveform) / RATE
        tracks[before] = {
            "title": path.name,
            "duration_seconds": duration,
            "beats": [float(value) for value in beats if 0 <= value < duration],
            "downbeats": [float(value) for value in downbeats if 0 <= value < duration],
            "cpu_seconds_including_decode": elapsed,
        }
        print(f"{path.name}: {len(beats)} beats, {len(downbeats)} downbeats in {elapsed:g}s", flush=True)
    return {
        "version": 1,
        "model": MODEL,
        "package_version": PACKAGE_VERSION,
        "source": SOURCE,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "device": "cpu",
        "tracks": tracks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    report = run(args.paths, args.checkpoint, args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
