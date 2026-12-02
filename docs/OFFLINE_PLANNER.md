# Automatic offline planning

`autodj plan` takes explicitly supplied local audio and writes a v0 `session.json`
plus a `decisions.json` report. The same renderer accepts planned and hand-authored
sessions. On Windows, use the [offline setup](OFFLINE_BASELINE.md) first.

## Generate and render a planned set

```powershell
uv run --locked autodj demo --minutes 2 --output-dir outputs\planner-source
uv run --locked autodj plan outputs\planner-source\generated --duration 165s --min-tracks 3 --seed 42 --db outputs\planner.sqlite3 --output-dir outputs\planner-plan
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
- A bounded beam chooses phrase blends and bass exchanges only where both tracks
  have usable source audio. Reliable downbeats permit phrase overlaps; a corroborated
  pulse without a known downbeat permits only a short sync in the supported section.
  Otherwise the planner considers unsynced overlaps of roughly 2–6 seconds. It skips
  pairings that lack room or activity, rather than generating an abrupt cut. Manual
  v0 cut plans remain valid. Unqualified tempo estimates do not drive stretching.
- The target duration is approximate: the last track plays to its decoded end and
  fades within the scheduled interval. The report records the compiled frame count
  and duration delta. When the library cannot safely extend the set, the planner never
  invents or repeats a track to fill the target. Use `--min-tracks` to require multiple
  handovers; the CLI reports a failure if it cannot make that many safely. For the same inputs, analysis and seed,
  the selected plan and decisions are reproducible.
- `preview` decodes the selected pair and renders just the scheduled overlap with
  the normal automation and independent edge fades and headroom. It is an audition
  of the chosen move, not a loudness-matched candidate reranker or a blind A/B test.

## Verification and limits

In the earlier M3 synthetic pilot, a generated three-track library produced a 165.999-second set for a 165-second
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

The [offline MVP report](OFFLINE_MVP.md) records the subsequent real-music pilot,
its measured overlaps and cue review. The blind preference comparison and full M3
sign-off remain open. Variable-tempo mapping, live playback and model training are
outside this planner.
