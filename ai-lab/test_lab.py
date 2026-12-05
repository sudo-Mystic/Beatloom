"""Exercise the same HTTP entry point as the local UI, without CUDA or external audio."""
import csv
import io
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import wave

import numpy as np
import soundfile as sf

import lab_core as core
from beat_grid import estimate


class LabHTTPTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="Beatloom Lab test ")
        self.addCleanup(self.cleanup_workspace)
        self.root = Path(self.temp.name)
        self.manifest = self.root / "music_manifest.csv"
        source = Path(__file__).with_name("lab.py")
        self.proc = subprocess.Popen(
            [sys.executable, str(source), "--workspace", str(self.root), "--port", "0", "--no-browser"],
            stdout=subprocess.PIPE, text=True,
        )
        self.addCleanup(self.stop_server)
        self.url = self.proc.stdout.readline().strip().split()[-1]
        self.token = re.search(r"const token='([^']+)'", self.request("/").decode())[1]

    def cleanup_workspace(self):
        # A finished Windows subprocess can leave a short-lived sharing lock
        # during filesystem cleanup. Retry only that error, within one second.
        for attempt in range(11):
            try:
                self.temp.cleanup()
                return
            except OSError as exc:
                if getattr(exc, 'winerror', None) != 32 or attempt == 10:
                    raise
                time.sleep(.1)

    def stop_server(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()

    def request(self, route, data=None):
        headers = {"X-Lab-Token": self.token} if data is not None else {}
        req = Request(self.url + route, None if data is None else json.dumps(data).encode(), headers)
        with urlopen(req, timeout=8) as response:
            return response.read()

    def api(self, path, data=None):
        return json.loads(self.request("/api/" + path, data))

    def write_fixture(self):
        t = np.arange(core.RATE * 22) / core.RATE
        with self.manifest.open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, core.FIELDS)
            writer.writeheader()
            for n in range(6):
                p = self.root / f"tone {n}.wav"
                sf.write(p, .1 * np.sin(t * 2 * np.pi * (100 + n * 17)), core.RATE)
                writer.writerow(dict(path=p.name, family=f"track {n}", artist=f"artist {n}", rights="Generated fixture"))

    def test_metadata_changes_are_versioned_and_cannot_edit_paths(self):
        self.write_fixture()
        with self.manifest.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        rows[0]["rights"] = ""
        with self.manifest.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, core.FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        page = self.api("manifest-page", {"page": 0, "incomplete_only": True})
        self.assertEqual(page["count"], 1)
        row = {k: v for k, v in page["rows"][0].items() if k != "file"}
        row["rights"] = "Verified license"
        req = {"revision": page["revision"], "edits": [row]}
        with self.assertRaises(HTTPError) as invalid:
            self.api("save-metadata", {**req, "edits": [{**row, "path": "changed.wav"}]})
        self.assertEqual(invalid.exception.code, 400)
        self.assertEqual(self.api("save-metadata", req), {"saved": 1})
        self.assertEqual(core.load_tracks(self.root)[0]["rights"], "Verified license")
        self.assertEqual(core.load_tracks(self.root)[0]["path"].name, "tone 0.wav")
        self.assertEqual(self.api("manifest-page", {"incomplete_only": True})["count"], 0)
        with self.assertRaises(HTTPError) as stale:
            self.api("save-metadata", req)
        self.assertEqual(stale.exception.code, 409)
        (self.root / "dataset.json").write_text("{}")
        updated = self.api("manifest-page", {})
        self.assertTrue(updated["frozen"])
        with self.assertRaises(HTTPError) as frozen:
            self.api("save-metadata", {**req, "revision": updated["revision"]})
        self.assertEqual(frozen.exception.code, 409)

    def test_sync_check_reports_coverage_and_does_not_freeze(self):
        self.write_fixture()
        self.api("check-sync", {})
        report=self.wait_for_job()["job"]["result"]
        self.assertFalse(report["ready"])
        self.assertTrue(all(d["needs_grid"]==2 for d in report["splits"].values()))
        self.assertFalse((self.root/"dataset.json").exists())
        self.assertFalse((self.root/"clips").exists())
        page=self.api("manifest-page", {})
        edits=[{**{k:v for k,v in row.items() if k!="file"},"bpm":"120","anchor_seconds":"1.0"}
               for row in page["rows"]]
        self.api("save-metadata", {"revision":page["revision"],"edits":edits})
        self.api("check-sync", {})
        ready=self.wait_for_job()["job"]["result"]
        self.assertTrue(ready["ready"])
        self.assertTrue(all(d["manual"]==2 and len(d["example_pair"])==2 for d in ready["splits"].values()))
        self.assertFalse((self.root/"dataset.json").exists())
        self.assertFalse((self.root/"clips").exists())

    def test_silent_manual_grid_does_not_freeze_dataset(self):
        self.write_fixture()
        page=self.api("manifest-page", {})
        edits=[{**{k:v for k,v in row.items() if k!="file"},"bpm":"120","anchor_seconds":"1.0"}
               for row in page["rows"]]
        self.api("save-metadata", {"revision":page["revision"],"edits":edits})
        sf.write(self.root/"tone 0.wav",np.zeros(core.RATE*22),core.RATE)
        self.api("generate", {"pairs":3,"sync":True})
        state=self.wait_for_job()
        self.assertIn("No usable pair",state["job"]["error"])
        self.assertFalse((self.root/"dataset.json").exists())
        self.assertFalse((self.root/"clips").exists())

    def test_sync_locks_mode_and_uses_manual_grids(self):
        self.write_fixture()
        rejected=self.api("generate", {"pairs": 3, "sync": True})
        self.assertTrue(rejected["started"])
        state=self.wait_for_job()
        self.assertIn("Not enough reliable beat grids",state["job"]["error"])
        self.assertFalse((self.root/"dataset.json").exists())
        page=self.api("manifest-page", {})
        edits=[{**{k:v for k,v in row.items() if k!="file"},"bpm":"120","anchor_seconds":"1.0"}
               for row in page["rows"]]
        bad={**edits[0],"anchor_seconds":""}
        with self.assertRaises(HTTPError) as invalid:
            self.api("save-metadata", {"revision":page["revision"],"edits":[bad]})
        self.assertEqual(invalid.exception.code,400)
        self.api("save-metadata", {"revision":page["revision"],"edits":edits})
        self.api("generate", {"pairs":3,"sync":True})
        state=self.wait_for_job()
        self.assertIsNone(state["job"]["error"])
        self.assertEqual(state["dataset_mode"],"sync")
        self.assertEqual(state["job"]["result"],{"train":1,"val":1,"test":1})
        manifest=json.loads((self.root/"dataset.json").read_text(encoding="utf-8"))
        self.assertTrue(all(g["grid_source"]=="manual" for rows in manifest["grids"].values() for g in rows))
        self.api("generate", {"pairs":3,"sync":False})
        self.assertIn("Dataset changed",self.wait_for_job()["job"]["error"])

    def wait_for_job(self):
        for _ in range(160):
            state=self.api("status")
            if not state["job"]["running"]:
                return state
            time.sleep(.1)
        self.fail("Lab job timed out")

    def test_generate_play_and_vote(self):
        with self.assertRaises(HTTPError) as caught:
            self.api("check-manifest", {})
        self.assertEqual(caught.exception.code, 400)
        self.write_fixture()
        report = self.api("check-manifest", {})
        self.assertEqual(report["splits"], {"train": 2, "val": 2, "test": 2})
        self.assertTrue(self.api("generate", {"pairs": 3})["started"])
        for _ in range(120):
            state = self.api("status")
            if not state["job"]["running"]:
                break
            time.sleep(.1)
        self.assertIsNone(state["job"]["error"])
        self.assertEqual(state["job"]["result"], {"train": 1, "val": 1, "test": 1})
        item = self.api("next")
        for clip in item["clips"]:
            with wave.open(io.BytesIO(self.request("/audio/" + clip))) as audio:
                self.assertEqual(audio.getnframes(), 480000)
        self.assertTrue(self.api("rate", {"id": item["id"], "first": item["clips"][0], "preference": "a"})["saved"])
        self.assertEqual(sum(s["rated"] for s in self.api("status")["stats"].values()), 1)


class BeatGridTest(unittest.TestCase):
    def write_kicks(self, path, bpm, phase):
        duration=44
        x=np.zeros(core.RATE*duration)
        tt=np.arange(1200)/core.RATE
        pulse=.65*np.sin(2*np.pi*70*tt)*np.exp(-tt*85)
        for pos in np.arange(phase,duration-.08,60/bpm):
            idx=int(pos*core.RATE)
            x[idx:idx+len(pulse)]+=pulse
        sf.write(path,x,core.RATE)

    def test_fixed_tempo_and_phase(self):
        with tempfile.TemporaryDirectory() as d:
            for n, bpm in enumerate((116,124)):
                path=Path(d)/f"{n}.wav"
                phase=.23+n*.04
                self.write_kicks(path,bpm,phase)
                g=estimate(path)
                self.assertAlmostEqual(g.bpm,bpm,delta=.15)
                period=60/bpm
                self.assertLess(abs((g.anchor-phase+period/2)%period-period/2),.02)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is needed for unequal tempos")
    def test_unequal_tempo_excerpts_align_at_handover(self):
        with tempfile.TemporaryDirectory() as d:
            tracks=[]
            for n,bpm in enumerate((116,124)):
                path=Path(d)/f"kick-{n}.wav"
                self.write_kicks(path,bpm,.23+n*.04)
                grid=estimate(path)
                tracks.append({"path":path,"bpm":grid.bpm,"anchor":grid.anchor})
            cues,ratios,target=core.pair_cues(*tracks)
            self.assertAlmostEqual(target,120,delta=.15)
            peaks=[]
            center=core.RATE*core.CENTER
            span=int(.055*core.RATE)
            for track,cue,ratio in zip(tracks,cues,ratios):
                excerpt=core.read_excerpt(track,cue,ratio)
                self.assertEqual(excerpt.shape,(core.RATE*core.DURATION,2))
                peaks.append(np.argmax(np.abs(excerpt[center-span:center+span,0]))-span)
            self.assertLess(abs(peaks[0]-peaks[1])/core.RATE,.025)


class PairSearchTest(unittest.TestCase):
    def test_silent_first_track_does_not_exhaust_the_pair_budget(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            t = np.arange(core.RATE * 22) / core.RATE
            tracks = []
            for i in range(26):
                path = root / f'track-{i:02}.wav'
                samples = np.zeros_like(t) if i == 0 else .1 * np.sin(2 * np.pi * (100 + i) * t)
                sf.write(path, samples, core.RATE)
                tracks.append({'path': path, 'bpm': 120., 'anchor': 1.})
            pair, note = core.find_sync_pair(tracks, False, lambda _: None, max_decode=1)
            self.assertIsNone(pair)
            self.assertIn('inconclusive', note)
            pair, note = core.find_sync_pair(tracks, False, lambda _: None)
            self.assertIsNone(note)
            self.assertTrue(pair)
            self.assertNotIn(tracks[0], pair)


class DatabaseLifetimeTest(unittest.TestCase):
    def test_database_commits_or_rolls_back_and_closes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with core.database(root) as committed:
                committed.execute("CREATE TABLE test_items(value TEXT)")
                committed.execute("INSERT INTO test_items VALUES ('kept')")
            with self.assertRaises(sqlite3.ProgrammingError):
                committed.execute("SELECT 1")

            with self.assertRaisesRegex(RuntimeError, 'rollback'):
                with core.database(root) as rolled_back:
                    rolled_back.execute("INSERT INTO test_items VALUES ('discarded')")
                    raise RuntimeError('rollback')
            with self.assertRaises(sqlite3.ProgrammingError):
                rolled_back.execute("SELECT 1")
            with core.database(root) as readback:
                self.assertEqual([r[0] for r in readback.execute("SELECT value FROM test_items")], ['kept'])


if __name__ == "__main__":
    unittest.main()
