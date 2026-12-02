import json
import shutil
import wave
from pathlib import Path

import pytest

from autodj import BeatloomError
from autodj.audio import RATE
from autodj.cli import main
from autodj.demo import generate_track
from autodj.planner import create_plan
from autodj.plans import load_session


def test_plan_preview_render_and_exclusions(tmp_path, capsys):
    tracks = tmp_path / "local music"
    tracks.mkdir()
    for name, bpm, frequency, rate in (
        ("a.wav", 120, 220, RATE),
        ("b.wav", 135, 250, 44_100),
        ("c.wav", 112.5, 310, RATE),
        ("exclude.wav", 126, 440, RATE),
    ):
        generate_track(tracks / name, bpm, 80, sample_rate=rate, tone=frequency)
    excluded = tracks / "exclude.wav"
    shutil.copyfile(excluded, tracks / "exclude copy.wav")
    shutil.copyfile(tracks / "a.wav", tracks / "z copy.wav")
    (tracks / "broken.mp3").write_bytes(b"not an MP3")

    common = ["--duration", "100s", "--seed", "12", "--exclude", str(excluded),
              "--db", str(tmp_path / "library.sqlite3")]
    output = tmp_path / "plan"
    assert main(["plan", str(tracks), *common, "--output-dir", str(output)]) == 0
    result = json.loads(capsys.readouterr().out)
    plan, decisions = (Path(result[key]) for key in ("plan", "decisions"))
    manifest = json.loads(plan.read_text(encoding="utf-8"))
    report = json.loads(decisions.read_text(encoding="utf-8"))
    session = load_session(plan)
    assert {track.path.name for track in session.tracks} == {"a.wav", "b.wav", "c.wav"}
    assert len(session.transitions) == 2
    assert abs(report["duration_delta_seconds"]) < 4
    assert all(move["fallback"] is None and move["score_penalties"] for move in report["transitions"])
    assert {Path(entry["path"]).name: entry["reason"] for entry in report["skipped_inputs"]} == {
        "exclude.wav": "excluded", "exclude copy.wav": "matches_excluded_audio",
        "z copy.wav": "duplicate_audio", "broken.mp3": "analysis_failed",
    }

    reversed_inputs = [str(p) for p in sorted(tracks.glob("*"), reverse=True)]
    assert main(["plan", *reversed_inputs, *common, "--dry-run"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry == {"session": manifest, "decisions": report}

    preview = tmp_path / "overlap"
    assert main(["preview", "--plan", str(plan), "--transition", "2",
                 "--output-dir", str(preview)]) == 0
    preview_result = json.loads(capsys.readouterr().out)
    assert preview_result["duration_frames"] == report["transitions"][1]["duration_frames"]
    preview_cues = json.loads((preview / "cues.json").read_text(encoding="utf-8"))
    assert preview_cues["preview_of_transition"] == 2
    assert len(preview_cues["tracks"]) == 2
    assert preview_cues["transitions"][0]["start_frame"] == 0

    render = tmp_path / "render"
    assert main(["render", "--plan", str(plan), "--output-dir", str(render)]) == 0
    metrics = json.loads(capsys.readouterr().out)
    with wave.open(str(render / "mix.wav")) as output_wav:
        assert output_wav.getnframes() == metrics["duration_frames"] == report["duration_frames"]
    assert metrics["true_peak_dbtp"] < 0
    assert metrics["max_near_silent_frames"] < RATE // 100
    assert all(overlap["longest_both_active_frames"] >= RATE
               for overlap in metrics["deck_overlap"])

    bad_preview = tmp_path / "not-created"
    assert main(["preview", "--plan", str(plan), "--transition", "3",
                 "--output-dir", str(bad_preview)]) == 1
    assert "between 1 and 2" in capsys.readouterr().err
    assert not bad_preview.exists()


@pytest.mark.parametrize("weak_grid", [True, False])
def test_unsafe_sync_only_offers_an_unsynced_overlap(tmp_path, weak_grid):
    left, right = tmp_path / "left.wav", tmp_path / "right.wav"
    generate_track(left, 120, 40, accented=not weak_grid)
    generate_track(right, 120, 40, accented=not weak_grid, tone=300)
    master_bpm = 120 if weak_grid else 240
    manifest, report = create_plan([left, right], tmp_path / "cache.db", 35,
                                   master_bpm=master_bpm)
    assert len(manifest["transitions"]) == 1
    move, = manifest["transitions"]
    assert move["technique"] in {"phrase_blend", "bass_swap"}
    assert move["duration_beats"] * 60 / master_bpm == 4
    assert [deck["tempo_ratio"] for deck in move["decks"].values()] == [1, 1]
    assert report["transitions"][0]["fallback"] == "unqualified_grid_or_tempo"
    assert report["transitions"][0]["alignment"] == "unsynced"
    assert report["duration_seconds"] == pytest.approx(35, abs=1 / RATE)


def test_single_usable_track_finishes_without_inventing_a_successor(tmp_path):
    asset = tmp_path / "only.wav"
    generate_track(asset, 120, 40)
    manifest, report = create_plan([asset], tmp_path / "cache.db", 60)
    assert len(manifest["tracks"]) == 1
    assert manifest["transitions"] == []
    assert report["duration_delta_seconds"] == -40
    assert report["last_track_behavior"] == "play_to_end_with_fade"
    with pytest.raises(BeatloomError, match="Need 2 distinct tracks"):
        create_plan([asset], tmp_path / "cache.db", 60, min_tracks=2)


def test_median_master_bpm_matches_before_and_after_cache_serialization(tmp_path):
    first, second = tmp_path / "first.wav", tmp_path / "second.wav"
    generate_track(first, 120, 128, sample_rate=44_100, tone=281)
    generate_track(second, 124, 128, tone=313)
    database = tmp_path / "cache.db"
    cold = create_plan([first, second], database, 110)
    warm = create_plan([second, first], database, 110)
    assert cold == warm
