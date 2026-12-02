import json
import wave
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from autodj import BeatloomError
from autodj.audio import RATE, PCM
from autodj.cli import main
from autodj.plans import compile_session, load_session, validator
from autodj.render import render_session
from autodj.transitions import transition_plan


def _deck(asset, source_frame, ratio=1):
    return {"asset_id": asset, "source_frame": source_frame, "source_rate": RATE,
            "tempo_ratio": ratio}


def _plan(tmp_path, plans, tracks=("a", "b")):
    path = tmp_path / "session.json"
    data = {
        "version": 0,
        "tracks": [{"asset_id": track, "path": f"{track}.wav"} for track in tracks],
        "transitions": plans,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_v0_example_schedule(tmp_path):
    example = Path(__file__).resolve().parents[1] / "examples" / "phrase-blend.json"
    plan = json.loads(example.read_text(encoding="utf-8"))
    validator().validate(plan)
    assets = ("fixture-a", "fixture-b")
    decoded = {}
    for asset in assets:
        path = tmp_path / f"{asset}.wav"
        path.touch()
        decoded[path.resolve()] = PCM(path, 100 * RATE, RATE, 2)
    schedule = compile_session(load_session(_plan(tmp_path, [plan], assets)), decoded)
    transition = schedule.cue_sheet()["transitions"][0]
    assert transition["start_frame"] == 60 * RATE
    assert transition["duration_frames"] == 32 * RATE
    assert transition["automation_frames"]["B.gain_linear"] == [60 * RATE, 92 * RATE]
    assert schedule.frames == 160 * RATE


def test_automation_frame_rounding_and_cut_ramp(tmp_path):
    for name in ("a", "b"):
        (tmp_path / f"{name}.wav").touch()
    decoded = {p.resolve(): PCM(p, 40 * RATE, RATE, 2) for p in tmp_path.glob("*.wav")}
    plan = transition_plan("cut", "phrase_cut", _deck("a", 2 * RATE), _deck("b", 0),
                           master_bpm=123)
    schedule = compile_session(load_session(_plan(tmp_path, [plan])), decoded)
    cue = schedule.cue_sheet()["transitions"][0]
    points = plan["automation"][0]["points"]
    expected = [round(2 * RATE + point["beat"] * 60 * RATE / 123) for point in points]
    assert cue["automation_frames"]["A.gain_linear"] == expected
    start, end = expected[1:3]
    assert end - start == pytest.approx(0.008 * RATE, abs=1)


@pytest.mark.parametrize("kind", ["wrong_deck", "unsorted", "duplicate", "source_rate", "too_short"])
def test_invalid_plan_never_publishes_a_bundle(tmp_path, kind, capsys):
    for name in ("a", "b"):
        wavfile.write(tmp_path / f"{name}.wav", RATE, np.zeros(5 * RATE, dtype=np.int16))
    plan = transition_plan("x", "phrase_blend", _deck("a", RATE // 2), _deck("b", 0))
    if kind == "wrong_deck":
        plan["decks"]["A"]["asset_id"] = "unknown"
    elif kind == "unsorted":
        plan["automation"][0]["points"].reverse()
    elif kind == "duplicate":
        plan["automation"].append(plan["automation"][0])
    elif kind == "source_rate":
        plan["decks"]["B"]["source_rate"] = 44_100
    else:
        plan["decks"]["B"]["source_frame"] = 3 * RATE
    path = _plan(tmp_path, [plan])
    output = tmp_path / "bad"
    assert main(["render", "--plan", str(path), "--output-dir", str(output)]) == 1
    assert capsys.readouterr().err.startswith("autodj: ")
    assert not output.exists()
    assert not list(tmp_path.glob(".beatloom-*"))


def test_no_third_deck_overlap(tmp_path):
    for name in ("a", "b", "c"):
        (tmp_path / f"{name}.wav").touch()
    decoded = {p.resolve(): PCM(p, 20 * RATE, RATE, 2) for p in tmp_path.glob("*.wav")}
    plans = [
        transition_plan("first", "phrase_blend", _deck("a", RATE), _deck("b", 0)),
        transition_plan("second", "phrase_cut", _deck("b", 2 * RATE), _deck("c", 0)),
    ]
    with pytest.raises(BeatloomError, match="overlaps"):
        compile_session(load_session(_plan(tmp_path, plans, ("a", "b", "c"))), decoded)


def test_bass_exchange_and_cut_take_effect_at_scheduled_frames(tmp_path):
    n = 16 * RATE
    t = np.arange(n) / RATE
    for i, name in enumerate(("a", "b", "c")):
        audio = np.zeros((n, 2), dtype=np.int16)
        if name == "a":
            audio[:, 0] = np.rint(
                4000 * (np.sin(t * 2 * np.pi * 80) + np.sin(t * 2 * np.pi * 3000))
            ).astype(np.int16)
        else:
            audio[:, i - 1] = 3000
        wavfile.write(tmp_path / f"{name}.wav", RATE, audio)

    plans = [
        transition_plan("exchange", "bass_swap", _deck("a", RATE), _deck("b", 0)),
        transition_plan("cut", "phrase_cut", _deck("b", 8 * RATE), _deck("c", 0)),
    ]
    session = load_session(_plan(tmp_path, plans, ("a", "b", "c")))
    output = tmp_path / "render"
    result = render_session(session, output)
    exchange, cut = result["deck_overlap"]
    assert exchange["longest_both_active_frames"] > 2 * RATE
    assert cut["both_active_frames"] <= RATE // 25
    cues = json.loads((output / "cues.json").read_text(encoding="utf-8"))
    _, samples = wavfile.read(output / "mix.wav")
    at_exchange = samples[3 * RATE:3 * RATE + RATE // 4, 0].astype(np.float64)
    spectrum = np.abs(np.fft.rfft(at_exchange * np.hanning(len(at_exchange))))
    assert spectrum[80 // 4] < spectrum[3000 // 4] * 0.4

    _, start, end, _ = cues["transitions"][1]["automation_frames"]["B.gain_linear"]
    assert samples[start, 1] == 0 < samples[start + 1, 1]
    assert samples[end - 1, 0] > samples[end, 0] == 0
    assert np.all(np.diff(samples[start:end + 1, 1]) >= 0)


def _pulse_file(path, beat_frames, channel):
    n = 20 * beat_frames
    bed = 0.08 * np.sin(2 * np.pi * 440 * np.arange(n) / RATE)
    for onset in range(0, n, beat_frames):
        bed[onset:onset + 250] += 0.8 * np.hanning(250)
    data = np.zeros((n, 2), dtype=np.int16)
    data[:, channel] = np.rint(bed * 32_767).astype(np.int16)
    wavfile.write(path, RATE, data)


def test_render_stretches_pitch_and_aligns_beats_within_10ms(tmp_path):
    _pulse_file(tmp_path / "a.wav", RATE // 2, 0)
    _pulse_file(tmp_path / "b.wav", 27_000, 1)
    plan = transition_plan("blend", "phrase_blend", _deck("a", 2 * RATE), _deck("b", 0, 1.125))
    session = load_session(_plan(tmp_path, [plan]))
    output = tmp_path / "take"
    result = render_session(session, output)
    second = render_session(session, tmp_path / "repeat")
    assert result["wav_sha256"] == second["wav_sha256"]
    assert result["duration_frames"] == 12 * RATE
    assert result["max_near_silent_frames"] < RATE * 0.01
    assert result["peak_dbfs"] <= -1 and result["true_peak_dbtp"] < 0
    assert np.isfinite(result["integrated_lufs"])
    with wave.open(str(output / "mix.wav")) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getnframes()) == (RATE, 2, 12 * RATE)
    rate, samples = wavfile.read(output / "mix.wav")
    assert rate == RATE
    assert not np.any(samples == np.iinfo(np.int32).min)
    for beat in range(1, 8):
        expected = 2 * RATE + beat * RATE // 2 + 124
        maxima = np.argmax(samples[expected - 2_000:expected + 2_000], axis=0) - 2_000
        assert abs(int(maxima[0]) - int(maxima[1])) <= RATE * 0.01
    tone = samples[6 * RATE + RATE // 8:6 * RATE + 3 * RATE // 8, 1].astype(np.float64)
    frequency = np.argmax(np.abs(np.fft.rfft(tone * np.hanning(len(tone))))) * RATE / len(tone)
    assert frequency == pytest.approx(440, abs=4)
    with pytest.raises(BeatloomError, match="already exists"):
        render_session(session, output)
