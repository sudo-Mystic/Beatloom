# Automatic offline planning

`autodj plan` takes explicitly supplied local audio and writes a v0 `session.json`
plus a `decisions.json` report. The same renderer accepts planned and hand-authored
sessions. On Windows, use the [offline setup](OFFLINE_BASELINE.md) first.

## Generate and render a planned set

```powershell
uv run --locked autodj demo --minutes 2 --output-dir outputs\planner-source
uv run --locked autodj plan outputs\planner-source\generated --duration 165s --seed 42 --db outputs\planner.sqlite3 --output-dir outputs\planner-plan
uv run --locked autodj preview --plan outputs\planner-plan\session.json --transition 1 --output-dir outputs\planner-preview
uv run --locked autodj render --plan outputs\planner-plan\session.json --output-dir outputs\planner-render
```

Replace the generated library with local audio files or directories to plan from
your own library. `--exclude` can be repeated for files or directories; byte-identical
copies of excluded audio are excluded too. `--dry-run` prints the manifest and
decisions without writing a plan bundle; analysis can still update the SQLite cache.
Each bundle must be written to a new directory. Manifests and reports contain local
paths; the commands do not transfer paths or media over the network.

## How the planner chooses

- The planner reuses cached analysis for unchanged audio. It skips corrupt and silent
  inputs and uses a recording at most once by content hash. The updated analysis
  version records a low-band energy proxy; old cache rows remain readable, but are
  not reused as if they contained the new measurement.
- The master BPM is the median of qualified beat grids, or 120 BPM if none qualifies.
  Use `--master-bpm` to set it explicitly. The planner compares tempo stretch, rough
  harmonic compatibility, relative RMS against an evolving energy target, cue
  positions, bass overlap, and repeated techniques. These are engineering heuristics.
- A bounded beam compares feasible downbeat cue pairs, phrase blends, bass exchanges
  and cuts. An uncertain grid, unsupported tempo ratio, or lack of room for a phrase
  overlap prevents a long synchronized blend. If possible, the planner uses a one-beat
  fallback with an 8 ms cut ramp and records why. Tracks with unqualified grids or
  ratios are not tempo-stretched.
- The target duration is approximate: the last track plays to its decoded end and
  fades within the scheduled interval. The report records the compiled frame count
  and duration delta. When the library cannot safely extend the set, the planner never
  invents or repeats a track to fill the target. For the same inputs, analysis and seed,
  the selected plan and decisions are reproducible.
- `preview` decodes the selected pair and renders just the scheduled overlap with
  the normal automation and independent edge fades and headroom. It is an audition
  of the chosen move, not a loudness-matched candidate reranker or a blind A/B test.

## Verification and limits

A generated three-track library produced a 165.999-second set for a 165-second
target. The native Windows run rendered both transitions and exported a separate
8-second audition of the first one. The mix measured −5.0 dBTP and had no
near-silence run longer than one frame at −100 dBFS. Tests verify reproducible
selection across different input order, hard exclusions, corrupt input handling,
frame-exact agreement with the renderer, and safe cuts for uncertain or incompatible grids.

An eight-track generated library yielded a 300.979-second set for a five-minute target,
using seven tracks and six transitions. On the same Windows machine, planning took
4.93 seconds with an empty cache and 1.60 seconds with a warm cache, producing identical
plans and decisions. Rendering took 8.25 seconds and peaked at −4.9 dBTP. Those are
single-machine fixture measurements, not real-library performance targets.

The techniques and confidence thresholds have not been tuned or validated on
real music. The blind A/B comparison against the phrase-aware reference and full
M3 preference sign-off remain open. The planner does not handle variable-tempo
beat grids, live playback, or train any models.
