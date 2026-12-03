# Beatloom AI Lab

A local research workbench for generating transition previews, collecting blind A/B labels, and training a small pairwise critic. It is separate from the production renderer and needs no account or network access once dependencies are installed. Your music and experiment outputs are not versioned.

**Windows, existing Beatloom AI environment** (from repository root):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\ai-lab\Start-Lab.ps1
```

The launcher defaults to Python in `D:\Codes\Beatloom-AI\.venv-ai` or `venv-ai`. Pass `-LabRoot` for another existing installation. The default workspace is the ignored `ai-lab\workspace`; pass `-Workspace` to choose an existing starter-crate folder or another local experiment. Do not open the same experiment in two Lab processes. If port 8765 is busy, pass `-Port 8766`.

**Manual start:** Python 3.11+ with NumPy, SciPy and soundfile. Training also needs scikit-learn and a CPU or CUDA-compatible PyTorch installation. FFmpeg is only needed for unequal annotated BPMs. Run `python ai-lab/lab.py --workspace ai-lab/workspace` and open the loopback URL.

## First run

1. Use a fresh workspace with music you have permission to use. Use a prepared manifest or choose **Scan music** and use **Edit metadata** to fill artist, family and rights in the Lab. Save each page before changing filters or pages. You can still edit the CSV manually while the dataset is unfrozen. Artist and remix-family groups never cross splits. Use at least six independent groups. Supply both BPM and a verified beat anchor time in seconds, or leave both blank.
2. Click **Check manifest** to verify source paths, duplicates, metadata, and split coverage. Start with six candidate pairs, then **Load / refresh comparison** and vote after listening to both clips.
3. Training needs usable ratings in every split. That is a plumbing check, not evidence that the critic generalizes. The preview renderer is not the production mixer; unannotated clips are not beat-synced.
4. Keep each generated dataset together. The Lab freezes input provenance, so use a new workspace if you change your source set. Keep audio, manifests, labels and weights out of Git.

## Smoke test

Run `python ai-lab/test_lab.py`. It uses generated signals and temporary local files, starts the real HTTP server, and checks manifest preflight, generation across all splits, audio decoding and a saved vote. No external music, FFmpeg, or PyTorch is needed for this test.

## Beat-synced previews (pilot)

In a **fresh** workspace, choose **Require beat sync (pilot)** before generating.
Click **Check beat coverage** first to see manual grids, estimates and an
example usable pair for each split. This dry run checks actual excerpt decoding
and writes neither clips nor dataset metadata. A clean synced run now checks
for a usable pair in every split before locking the manifest.
For each track the Lab uses your verified BPM and beat anchor first, or estimates
a fixed kick grid near the excerpt. In **Edit metadata**, uncheck **Only incomplete
tracks** to enter verified beat values for existing tracks. An anchor is the
timestamp in seconds of a known beat on the steady grid near the preview, not
necessarily a bar downbeat.

The automatic estimator targets steady 95–155 BPM electronic material and
rejects uncertain or drifting grids. A synced run does not silently produce
unsynced comparisons. Each split needs at least two compatible tracks, so add
more tracks or verify grids manually if a split comes up short. Put FFmpeg on
PATH for pitch-preserving stretch between different tempos. This aligns a
preview beat grid, not song structure or the downbeat, and is not a replacement
for listening to a real mix. Existing labels and renderer mode are preserved.

Initial starter-crate check: the estimator accepted three of 16 recordings.
Those estimates are not ground-truth annotations, and the unannotated crate
cannot supply a synced pair in every split. Use verified annotations or a
more suitable crate for a full listening run.
