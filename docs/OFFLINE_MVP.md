# Private offline DJ MVP

Beatloom now renders real two-deck overlaps. The planner uses short beat-sync only
where it finds supported source attacks; otherwise it can crossfade without sync
or skip a pairing. Existing v0 plans, including explicitly authored cuts, still
render. The [engine and development plan](AI_AND_TRAINING.md#offline-mvp-engine-and-decision-path)
describes what the deterministic system does and when learned components would help.

## Run locally

Use the project-local environment in [Windows setup](OFFLINE_BASELINE.md#setup-and-smoke-test).
Put authorized files in an ignored `data\` subdirectory. The following example uses
the eight recordings from the earlier [Incompetech](https://incompetech.com/) pilot.
Choose fresh output paths; there is no need to copy tracks, generate caches, or place
temporary files outside the repository.

```powershell
$env:BEATLOOM_HOME = Join-Path $PWD 'data\offline-mvp'
uv run --locked autodj analyze data\real-track-pilot\tracks
uv run --locked autodj plan data\real-track-pilot\tracks --duration 12m --min-tracks 4 --seed 42 --output-dir outputs\my-mvp\plan
uv run --locked autodj preview --plan outputs\my-mvp\plan\session.json --transition 2 --output-dir outputs\my-mvp\preview
uv run --locked autodj render --plan outputs\my-mvp\plan\session.json --output-dir outputs\my-mvp\render
uv run --locked python benchmarks/review_pulse.py --plan outputs\my-mvp\plan\session.json --output outputs\my-mvp\kick-timing-review.json
```

The renderer exports stereo 48 kHz, 24-bit WAV plus `cues.json` and `metrics.json`.
`deck_overlap` measures both prepared decks **after** gain automation and EQ,
adjusted by final master gain. It counts 20 ms windows where each deck exceeds
−45 dBFS RMS and reports total and longest consecutive activity. This demonstrates
simultaneous signal contribution; it does not tell you whether the overlap sounds good.

To compare existing renders, supply their v0 plans, render directories, and matching
transition ordinals to `benchmarks/compare_transitions.py`. It verifies source digests
and WAV identity, then exports equal-length before and after excerpts aligned to
transition start. Loudness is matched by attenuation and measured again.

```powershell
uv run --locked python benchmarks/compare_transitions.py `
  --before-plan outputs\mvp-baseline\plan\session.json `
  --before-render outputs\mvp-comparison\cut-render `
  --after-plan outputs\mvp-comparison\same-cues-overlap.json `
  --after-render outputs\mvp-comparison\overlap-render `
  --output-dir outputs\my-mvp-comparison
```

## Evidence

- **Native Windows build:** the locked CPU environment passed Ruff and all **21**
  tests. A wheel installed in a fresh project-local environment exported the
  same 12-minute plan, decisions, and WAV byte for byte.
- **Baseline reproduced:** the old 12-minute plan, decisions, and WAV matched the
  previous pilot byte for byte. It declined all eight grids and switched from
  *The Lift* to *EDM Detection Mode* with an 8 ms ramp. The new activity meter
  measured zero jointly active 20 ms windows during that transition.
- **Same tracks and cues:** with a six-second bass exchange at exactly the old
  source cues, both decks contributed in windows totaling **3.42 s**. The before
  and after excerpts are each 14 s and measured **−16.3 LUFS**. They are stored in
  `outputs/mvp-comparison/listen/`.
- **Automatic cleared-music set:** `outputs/offline-mvp/cleared/` contains a
  **12:00** set of five tracks and four overlaps. Both decks were active for
  **3.78, 1.78, 1.68, and 5.24 s** across the four moves. The set had two
  pulse-synced and two unsynced moves, a **−1.0 dBTP** peak, and a longest
  near-silent run of **38 ms** at the renderer's −100 dBFS diagnostic floor.
  An independent silence scan found that run at the file tail and no run
  of at least 20 ms within a handover.
  WAV length, cue sheet, and plan agree at **34,560,000 frames**.
- **Timing iteration:** the first real pulse selections included weak attacks
  and a strong-kick pair separated by up to 66 ms. Narrowing eligibility to
  contiguous, corroborated low-band attacks and refining local phase moved
  the chosen cues to supported portions. The final review of both synced moves
  found all six internal beat pairs and measured maxima of **20.5 ms** and
  **11.5 ms**, respectively, before gain/EQ. The review uses a separate band,
  smoothing and pulse threshold. It is not a human downbeat annotation.
- **Private commercial-artist test:** `outputs/offline-mvp/commercial/` is a
  **9:00** test using *Echoplex*, *Head Down*, and *1,000,000* by Nine Inch Nails.
  The two unsynced handovers had both decks active for **5.38 s** and **5.48 s**,
  respectively. Peak was **−1.0 dBTP** and the longest near-silent run was **0.19 ms**.
  The *Echoplex → Head Down* before/after excerpts use the same source cues and
  measure **−11.6 LUFS** each; they are under `outputs/offline-mvp/commercial/listen/`.
  The [Free Music Archive copy of *The Slip*](https://archive.org/details/The_Slip-2640)
  carries [CC BY-NC-SA 3.0 US](https://creativecommons.org/licenses/by-nc-sa/3.0/us/)
  remix permission. Original source digests, credits, mixes and comparison excerpts
  are kept under ignored project paths for private noncommercial testing.

The tests establish that the pipeline plans and produces real overlaps; they do not
establish listener preference or general commercial-music beatmatching. None of
the selected Nine Inch Nails recordings qualified for sync on this run. The
100-track analysis gate, extended real reference set, and blinded listening gates
remain open. The next evidence gap is labeled beat/downbeat and transition examples
across artists and production styles.
