# Ordered engineering backlog

Status: see [Offline baseline](OFFLINE_BASELINE.md) for M0–M2 and [Offline planner](OFFLINE_PLANNER.md) for the implemented M3 planner and outstanding listening evaluation. Estimates are rough focused engineering effort and exclude external data/rights procurement. Progression is gated, not calendar-driven; research may take much longer.

| Milestone | Rough effort | Work and deliverable | Exit condition |
|---|---|---|---|
| M0 foundation | 2–5 days | Python package, pinned dependencies, generated fixtures, CLI help, CI; select compatible licenses and audio adapter | Fresh native Windows 11 x64 environment builds and tests without copyrighted audio or GPU; Windows CI required |
| M1 analysis | 1–3 weeks | Scan, content hashes, SQLite, beat detector, key/loudness/cue candidates, confidence and cache | 100-track analysis evaluation with error categories; safe abstention |
| M2 offline mixing | 2–4 weeks | Decode, stretch, two-deck mixer, plan compiler, fade/EQ/cut techniques, WAV export and metrics | Synthetic timing tests, 20 cleared pairs, no unintended gaps/clips, 30–60 min reference set |
| M3 optimization | 2–4 weeks | Retrieval, energy planner, technique search, preview, human A/B tool | Blind preference improvement over baseline on held-out pairs; latency measured |
| M4 live prototype | 2–5 weeks | Native Windows Mixxx/WASAPI bridge spike, event scheduler, ack/recovery, prefetch and manual override | 60 min zero observed xruns under documented load; safe injected failures; if bridge fails choose native backend |
| M5 stem mixing | 2–4 weeks | Rights-reviewed separator worker, cache budget, stem quality flags, percussion/vocal bridges | Quality/throughput report; full-mix fallback; no audio artifacts judged unacceptable |
| M6 learned critic/ranker | 4–10+ weeks | Collect rights-cleared labels/logs, grouped splits, train ranker and critic, evaluate/ablate, model registry | Improvement over tuned search with confidence intervals, practical latency and resource use |
| M7 desktop and genre expansion | 4–8+ weeks | UI/manual takeover, edit grid, set settings, export, Windows installer and upgrade testing; Bollywood/Punjabi corpus and evaluation | Tested manual workflows, cross-genre coverage and documented unsupported cases |
| M8 advanced R&D | Open-ended | Learned automation, set policy, four-deck performance, personalization | Measured benefit per feature; no human-equivalence claims without evidence |

## First sprint: actionable issues

- **P0-01** Project skeleton and CI: create Python package, lock environment, pytest, generated click/tone fixtures; document setup. Acceptance: clean native Windows checkout `pytest` succeeds CPU-only; hosted Windows CI required.
- **P0-02** Rights inventory: schema for asset/checkpoint source, permitted uses, attribution and expiry; mark unknown as blocked for training. Acceptance: unauthorized fixture rejected by data export.
- **P0-03** Canonical audio decoder: implement source-frame mapping and conversion to canonical 48 kHz float32 stereo; handle mono, bad inputs and resampling. Acceptance: known fixture duration/rate/channel tests.
- **P0-04** Beat detection spike: run Beat This! on cleared corpus, compare Librosa baseline; write beat/downbeat JSON with confidence and versions. Acceptance: reproducible score and latency report, half/double tempo cases.
- **P0-05** Cache and DB: track content hashing, analysis version keys, atomic publish, stale invalidation and size quota. Acceptance: repeated scan reuses results; changed file invalidates analysis.
- **P0-06** Plan compiler: validate JSON schema plus cross-field timing, sorted knots, parameter ranges and source duration. Acceptance: reject invalid/overlapping plans; sample mapping within one output frame.
- **P0-07** Offline renderer: reference gain curves, pitch-preserving stretch adapter, equal-power blend and EQ, limiter and measurement. Acceptance: exact synthetic tests and clean reference render.
- **P0-08** Candidate generator: cue pairs and technique eligibility with confidence thresholds; deterministic selection and fallback. Acceptance: no invalid plan for missing cues or unstable tempo.
- **P0-09** Evaluation harness: render blinded matched A/B, track ratings and export split-safe manifest. Acceptance: repeatable randomized ordering, no filenames exposing treatment.
- **P0-10** Engine integration spike: measure virtual MIDI/controller control and readback against pinned Windows Mixxx with WASAPI; document unsupported capabilities and latency. Acceptance: explicit go/no-go ADR with measured timing, not assumed headless compatibility.

## Decisions to record as ADRs

- ADR-001 Offline-first versus real-time-first: accepted in specification; validate.
- ADR-002 Live engine integration or native fork: pending spike.
- ADR-003 Dependency and distribution license: pending owner choice and rights review.
- ADR-004 Default beat/structure/embedding checkpoints: pending benchmark.
- ADR-005 Learned critic adoption: pending blind comparison.
- ADR-006 Target genre expansion: pending corpus access.
- ADR-007 Windows-first platform: accepted; WASAPI default, ASIO optional, Linux secondary. See [Windows platform plan](WINDOWS.md).
