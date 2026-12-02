"""Export equal-length, level-matched excerpts from two local Beatloom renders."""

import argparse
import hashlib
import json
import subprocess
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from autodj import BeatloomError
from autodj.audio import BLOCK, RATE, FFmpeg
from autodj.library import fingerprint
from autodj.plans import load_session


def inspect(plan_path: Path, render: Path, index: int) -> dict:
    session = load_session(plan_path)
    if not 1 <= index <= len(session.transitions):
        raise BeatloomError(f"{plan_path}: transition {index} does not exist")
    cues = json.loads((render / "cues.json").read_text(encoding="utf-8"))
    track_ids = [track.asset_id for track in session.tracks]
    expected = [plan["plan_id"] for plan in session.transitions]
    if (cues["sample_rate"] != RATE or expected != [t["plan_id"] for t in cues["transitions"]]
            or track_ids != [track["asset_id"] for track in cues["tracks"]]):
        raise BeatloomError(f"{render}: cue sheet does not match the supplied plan")
    move = cues["transitions"][index - 1]
    sources = [fingerprint(track.path)[0] for track in session.tracks[index - 1:index + 1]]
    wav = render / "mix.wav"
    metrics = json.loads((render / "metrics.json").read_text(encoding="utf-8"))
    with wav.open("rb") as audio:
        if hashlib.file_digest(audio, "sha256").hexdigest() != metrics["wav_sha256"]:
            raise BeatloomError(f"{wav}: checksum disagrees with the render metrics")
    with wave.open(str(wav), "rb") as audio:
        if audio.getframerate() != RATE or audio.getnframes() != cues["duration_frames"]:
            raise BeatloomError(f"{wav}: output duration or sample rate disagrees with cue sheet")
    return {"wav": wav, "sources": sources, "move": move, "length": cues["duration_frames"]}


def excerpt(source: Path, destination: Path, start: int, count: int) -> None:
    with wave.open(str(source), "rb") as audio, wave.open(str(destination), "wb") as output:
        audio.setpos(start)
        output.setparams(audio.getparams()._replace(nframes=count))
        for offset in range(0, count, BLOCK):
            output.writeframesraw(audio.readframes(min(BLOCK, count - offset)))


def compare(before: dict, after: dict, output: Path) -> dict:
    if before["sources"] != after["sources"]:
        raise BeatloomError("Before and after must transition between the same recordings in order")
    if output.exists() or output.is_symlink():
        raise BeatloomError(f"Output directory already exists: {output}")
    takes = (before, after)
    starts = [take["move"]["start_frame"] for take in takes]
    lead = min(4 * RATE, *starts)
    overlap = max(take["move"]["duration_frames"] for take in takes)
    tail = min(overlap + 4 * RATE, *(take["length"] - start for take, start in zip(takes, starts)))
    if tail < overlap:
        raise BeatloomError("One render is too short for a comparison covering both transitions")

    output.parent.mkdir(parents=True, exist_ok=True)
    adapter = FFmpeg()
    with TemporaryDirectory(prefix=".beatloom-compare-", dir=output.parent) as temp:
        work = Path(temp)
        bundle = work / "bundle"
        bundle.mkdir()
        names = ("before", "after")
        raw = [work / f"{name}.wav" for name in names]
        for take, start, path in zip(takes, starts, raw):
            excerpt(take["wav"], path, start - lead, lead + tail)
        original = [adapter.loudness(path)["integrated_lufs"] for path in raw]
        if any(value is None or value <= -70 for value in original):
            raise BeatloomError("Cannot level-match a silent excerpt")
        target = min(original)
        measured = []
        for name, path, level in zip(names, raw, original):
            dest = bundle / f"{name}.wav"
            subprocess.run(
                [adapter.ffmpeg, "-nostdin", "-v", "error", "-i", str(path),
                 "-af", f"volume={target - level:.3f}dB", "-c:a", "pcm_s24le", str(dest)],
                check=True,
            )
            measured.append(adapter.loudness(dest)["integrated_lufs"])
        if any(value is None or abs(value - target) > 0.3 for value in measured):
            raise BeatloomError("Measured excerpt loudness does not match within 0.3 LU")
        report = {
            "source_sha256_in_order": before["sources"],
            "frames": lead + tail,
            "sample_rate": RATE,
            "transition_starts_at_excerpt_frame": lead,
            "before": {"move": before["move"], "integrated_lufs": measured[0]},
            "after": {"move": after["move"], "integrated_lufs": measured[1]},
            "comparison": "same source order; aligned to transition start; no listener ratings",
        }
        (bundle / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise BeatloomError(f"Output directory already exists: {output}")
        bundle.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for take in ("before", "after"):
        parser.add_argument(f"--{take}-plan", type=Path, required=True)
        parser.add_argument(f"--{take}-render", type=Path, required=True)
        parser.add_argument(f"--{take}-transition", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        before = inspect(args.before_plan, args.before_render, args.before_transition)
        after = inspect(args.after_plan, args.after_render, args.after_transition)
        report = compare(before, after, args.output_dir)
    except (BeatloomError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"compare_transitions: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
