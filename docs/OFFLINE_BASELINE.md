# Beatloom offline baseline

## Setup and smoke test

On native Windows 11 x64, install [uv](https://docs.astral.sh/uv/) and put `ffmpeg.exe` and
`ffprobe.exe` from a reviewed Windows x64 build on `PATH`. The verified build is the
[FFmpeg 7.1.1 Gyan essentials archive](https://github.com/GyanD/codexffmpeg/releases/tag/7.1.1)
listed in the Windows workflow. Beatloom does not install or bundle it. To use explicit
paths, set `BEATLOOM_FFMPEG` and `BEATLOOM_FFPROBE`.

```powershell
# Run from the repository root to keep the private workspace on this drive.
$env:BEATLOOM_HOME = Join-Path $PWD 'data\beatloom'
$env:UV_CACHE_DIR = Join-Path $PWD 'data\uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $PWD 'data\python'
$env:TEMP = Join-Path $PWD 'outputs\work'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
uv python install 3.11.9
uv sync --locked --python 3.11.9
uv run --locked autodj --help
uv run --locked pytest -q --basetemp outputs\work\pytest
uv build --no-build-isolation
uv run --locked autodj demo --minutes 30 --output-dir outputs/reference-30
```

The demo needs approximately 2 GB of free working disk space. It creates three original
click-and-tone tracks (120, 135 and 112.5 BPM), analyzes them, and renders a fixed sequence
of 32 clip placements with all three transition styles. It does not need a GPU or download
audio. Choose a fresh output directory for each run. The outputs include:

- `generated/`, `analysis.json`, `session.json`: inputs, estimates, and the ordered plan.
- `render/mix.wav`: stereo 48 kHz, 24-bit PCM. The renderer applies 5 ms edge fades
  **inside** the scheduled interval; it adds no tail frames.
- `render/cues.json`: track entries, transition starts, and automation knots in output frames.
- `render/metrics.json`: sample peak, true peak, integrated LUFS, any applied headroom
  attenuation, longest near-silence run, and WAV SHA-256. Near-silence is a measurement,
  not a judgment about deliberate musical silence.

To work with an existing local library and an explicit plan:

```powershell
uv run --locked autodj scan "D:\Music\House"
uv run --locked autodj analyze "D:\Music\House"
uv run --locked autodj render --plan .\session.json --dry-run
uv run --locked autodj render --plan .\session.json --output-dir outputs\my-set
```

`scan` and `analyze` accept local files and directories. `--db` overrides the SQLite
database. If set, `BEATLOOM_HOME` determines its directory; otherwise the installed
CLI uses `%LOCALAPPDATA%\Beatloom\library.sqlite3`. Cache identity is content SHA-256,
extractor version, FFmpeg version, and input format. Changing the source bytes selects a
new result; identical files reuse an analysis. Corrupt files are reported individually and
return a nonzero exit code. Analysis is read-only on the source and reports estimated BPM,
source-frame beat/downbeat/cue positions, confidence, key candidate, and RMS/peak levels.
It abstains from an unstable grid or suppresses phrase cues when the 4/4 accent is ambiguous.
The baseline detects periodic onsets and accent patterns; its confidence scores are heuristics,
and an eight-bar cue grid is not evidence of musical structure.

An ordered manifest contains `version: 0`, `tracks` (ordered `{asset_id, path}` entries),
and `transitions` (one [v0 transition](../examples/phrase-blend.json) per adjacent pair).
Paths are relative to the manifest or absolute local paths. Each placement has a distinct ID;
a source file may appear more than once. Deck A's source cue starts an overlap, and deck B
starts at its incoming cue at the same output frame. Use the file's original sample rate
for source coordinates. A session uses a constant master BPM, and each placement uses a
single tempo ratio (master BPM / source BPM). The last track runs from its entry to its
decoded end at that tempo. Explicit user-supplied cues are allowed even when analysis abstains.

The compiler rejects missing assets, mismatched rates, insufficient source audio, overlapping
handovers, unsorted/duplicate automation, out-of-domain gain, and gain jumps shorter than a
5 ms ramp. EQ lanes are linear with neutral endpoints; the renderer follows the supplied
automation rather than inferring moves from the technique label. See the generated manifest
for a phrase blend, bass exchange, and an 8 ms phrase cut. A render publishes all three
files together in a new directory only after validation and rendering succeed.

## Dependency and adapter decisions

- Python 3.11 x64, `uv.lock`, and separately installed CPU dependencies are the baseline.
  NumPy 2.2.6 and SciPy 1.15.3 use BSD terms; their wheels include third-party notices
  for bundled components. JSON Schema validation uses jsonschema 4.25.1 and its MIT-licensed
  dependencies attrs, jsonschema-specifications, referencing and rpds-py; typing_extensions
  uses PSF-2.0 where installed. `uv.lock` records the exact versions and artifact hashes.
- Hatchling 1.27.0, pytest 8.4.2, and Ruff 0.13.3 are MIT-licensed build/test tools.
  Their locked supporting tools include Colorama and Pygments (BSD), iniconfig and pluggy
  (MIT), packaging (Apache-2.0 or BSD-2-Clause), pathspec (MPL-2.0), and
  trove-classifiers (Apache). The Beatloom wheel does not repackage these tools,
  third-party wheels, native binaries, model weights, or audio.
- Decode uses `ffprobe` and `ffmpeg` subprocesses restricted to local inputs. The qualified
  [Gyan 7.1.1 x64 essentials ZIP](https://github.com/GyanD/codexffmpeg/releases/download/7.1.1/ffmpeg-7.1.1-essentials_build.zip)
  has SHA-256 `04861d3339c5ebe38b56c19a15cf2c0cc97f5de4fa8910e4d47e5e6404e4a2d4`.
  Its build configuration includes `--enable-gpl --enable-version3 --enable-static`
  and links third-party codecs, including Rubber Band support. This is a separately
  installed executable, not a library linked by Beatloom or an artifact shipped with it.
- Stretch uses FFmpeg's built-in `atempo` at v0 ratios 0.8–1.25. A generated pulse/tone
  comparison favored it over the tested Rubber Band defaults for the phase tolerance
  at the ratio limits. It uses pitch-preserving overlap instead of resampling for beat
  alignment. The compiler anchors the output at each cue and the renderer crossfades
  any stretched cue seam; bounded end corrections are reported in metrics. This is
  engineering evidence only, not a blind listening result or a claim about other builds.
- No Beatloom outbound license or third-party redistribution approval is asserted here.
  Review exact linked artifacts, upstream terms, and notices before bundling anything.

## Verification report

On native Windows 11 Pro x64 (build 26300), a clean source snapshot passed
`uv sync --locked`, Ruff, all 15 tests, and the sdist/wheel build. A separate
environment installed that wheel and ran `autodj --help` and `autodj demo` from
outside the source tree. The two 30-minute runs produced identical WAV and cue-sheet hashes.

The 30-minute generated reference rendered 31 transitions
(11 phrase blends, 10 bass exchanges, 10 phrase cuts) in exactly **86,400,000 frames**.
It measured **−4.5 dBTP** and **−21.0 LUFS**, with no non-finite samples, no hard clipping,
and a longest near-silence run of one frame at −100 dBFS. WAV SHA-256:
`ed02f72953e4729e820066200e02c8aad4616a7b41bd2e965f1713eb89781e2b`.
The analyzer reported 120.001, 135.001 and 112.500 BPM and accepted phrase cues for all
three generated sources. The rendered synthetic overlap measured **6.479 ms** maximum
phase error against a 10 ms limit. Tests also check event-frame placement, 440 Hz pitch
retention, invalid plans, corrupt audio, and safe abstention.

The [hosted Windows x64 CPU check](https://github.com/sudo-Mystic/Beatloom/actions/runs/46897981811/job/143519464367)
passed the install/build, fixture tests, and installed-wheel demo. GitHub requires this
check for `main`. The hosted runner is Windows Server x64; the Windows 11 evidence is
from the separate native run above.

The 100-track analysis evaluation and 20-pair listening checks are **pending**.
The separate [private MVP pilot](OFFLINE_MVP.md) supplies limited real-music evidence
without covering all of M1 or M2, other genres, or variable tempo.
