import hashlib
import json
import subprocess
import wave
from pathlib import Path

import pytest
import numpy as np

from autodj.analysis import _periodic_grid
from autodj.audio import RATE, FFmpeg
from autodj.cli import main
from autodj.demo import generate_track
from autodj.library import analyze_track, library


def test_periodic_kicks_keep_beat_support_without_inventing_downbeats():
    flux = np.zeros((4_800, 4))
    flux[12::50, :] = [1.0, .3, .1, .1]
    flux[37::50, 2:] = .8  # Loud subdivisions do not move the low-band clock.
    grid = _periodic_grid(flux)
    assert grid is not None
    assert grid.bpm == pytest.approx(120, abs=.1)
    assert grid.supported_spans
    assert grid.downbeat_offset is None

    # Change both tempo and phase at every window. One steady grid cannot
    # explain enough of this file even though each section is periodic.
    irregular = np.zeros_like(flux)
    for offset, period in zip(range(0, 4_800, 1_200), (41, 47, 53, 61)):
        irregular[offset + 7:offset + 1_200:period, :] = 1
    assert _periodic_grid(irregular) is None


@pytest.fixture
def ffmpeg():
    return FFmpeg()


@pytest.mark.parametrize("suffix", ["wav", "flac", "mp3"])
def test_native_decode(tmp_path, ffmpeg, suffix):
    wav = tmp_path / "tést input.wav"
    generate_track(wav, 120, 8, sample_rate=44_100, channels=1)
    source = wav.with_suffix(f".{suffix}")
    if suffix != "wav":
        subprocess.run(
            [ffmpeg.ffmpeg, "-v", "error", "-i", str(wav), str(source)], check=True
        )
    original = hashlib.sha256(source.read_bytes()).hexdigest()
    pcm = ffmpeg.decode(source, tmp_path / "audio.raw")
    assert (pcm.source_rate, pcm.source_channels, pcm.frames) == (44_100, 1, 4 * RATE)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original


def test_scan_analysis_cache_invalidates_on_change(tmp_path, ffmpeg, capsys):
    source = tmp_path / "local track.wav"
    generate_track(source, 120, 64, sample_rate=44_100)
    database = tmp_path / "library.sqlite3"
    assert main(["scan", "--db", str(database), str(tmp_path)]) == 0
    inventory = json.loads(capsys.readouterr().out)
    version = ffmpeg.version()
    with library(database) as db:
        result = analyze_track(db, source, ffmpeg, version)
        copy = tmp_path / "copy.wav"
        copy.write_bytes(source.read_bytes())
        assert analyze_track(db, copy, ffmpeg, version)["cache_hit"]
        assert analyze_track(db, source, ffmpeg, version)["cache_hit"]
        generate_track(source, 135, 64, sample_rate=44_100)
        changed = analyze_track(db, source, ffmpeg, version)
    assert result["sha256"] == inventory["tracks"][0]["sha256"]
    assert not result["cache_hit"] and not changed["cache_hit"]
    assert result["sha256"] != changed["sha256"]
    assert result["bpm"] == pytest.approx(120, abs=0.2)
    assert changed["bpm"] == pytest.approx(135, abs=0.2)
    assert len(result["beat_source_frames"]) >= 63
    assert len(result["downbeat_source_frames"]) == 16
    assert all(abs(actual - i * 88_200) <= 3_087  # 70 ms at 44.1 kHz
               for i, actual in enumerate(result["downbeat_source_frames"]))
    assert result["phrase_cue_source_frames"]


def test_abstention_and_corrupt_input(tmp_path, ffmpeg, capsys):
    ambiguous = tmp_path / "no accents.wav"
    generate_track(ambiguous, 120, 32, accented=False)
    silence = tmp_path / "silence.wav"
    with wave.open(str(silence), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * RATE * 8)
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"not audio")
    status = main(["analyze", "--db", str(tmp_path / "a.db"), str(tmp_path)])
    result = json.loads(capsys.readouterr().out)
    assert status == 1
    assert Path(result["errors"][0]["path"]) == corrupt
    assert "Cannot probe" in result["errors"][0]["error"]
    reports = {Path(report["path"]).name: report for report in result["tracks"]}
    assert reports[ambiguous.name]["bpm"] == pytest.approx(120, abs=0.2)
    assert reports[ambiguous.name]["abstention"] == "ambiguous_4_4_downbeat"
    assert not reports[ambiguous.name]["phrase_cue_source_frames"]
    assert reports[silence.name]["bpm"] is None
    assert reports[silence.name]["abstention"] == "insufficient_onsets"
