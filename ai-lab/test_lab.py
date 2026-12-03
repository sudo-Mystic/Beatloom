"""Exercise the same HTTP entry point as the local UI, without CUDA or external audio."""
import csv
import io
import json
from pathlib import Path
import re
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


class LabHTTPTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="Beatloom Lab test ")
        self.addCleanup(self.temp.cleanup)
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


if __name__ == "__main__":
    unittest.main()
