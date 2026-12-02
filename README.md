# Autonomous DJ

A local-first research and engineering project for an autonomous DJ that selects tracks, plans musical phrases, composes transitions and performs continuous sets using real audio controls. Working title; not a released application.

**Status:** the offline CLI can analyze, plan, preview, and render continuous sets with measured two-deck overlaps. See the [private offline MVP verification](docs/OFFLINE_MVP.md) for real-music results and the remaining listening and genre limits.

## Start here

- [Offline CLI setup, demo, and verification](docs/OFFLINE_BASELINE.md)
- [Automatic offline planning and transition previews](docs/OFFLINE_PLANNER.md)
- [Real-music MVP workflow and results](docs/OFFLINE_MVP.md)
- [Implementation plan](docs/IMPLEMENTATION.md) — architecture, interfaces, sequencing and delivery gates.
- [AI and training](docs/AI_AND_TRAINING.md) — model design, datasets, supervision, experiments, costs and evaluation.
- [Research and feasibility](docs/RESEARCH.md) — primary sources, dependency decisions, limitations and licensing.
- [Windows platform plan](docs/WINDOWS.md) — native audio, CUDA, development setup, CI and installer gates.
- [Engineering backlog](docs/BACKLOG.md) — ordered implementation tasks and acceptance tests.
- [Transition plan contract](schemas/transition-plan.schema.json) and [example](examples/phrase-blend.json) — the v0 transition format used by the offline renderer.

## Product direction

Start with a headless offline mixer using local music and a reliable two-deck, phrase-aware baseline. Add deterministic technique search, then real-time performance, stem-aware mixing, learned ranking and automation only when evidence shows improvement. An LLM is optional and never in the audio callback. Windows 11 x64 is the primary development, test and release platform from M0; Linux is secondary. Native Windows operation must not require WSL or Docker. First genre: steady-tempo 4/4 dance music; expand to open-format, Bollywood and Punjabi with dedicated validation rather than assuming EDM results generalize.

## Non-goals for the first release

Streaming service ingestion, arbitrary online music downloading, full turntablism, camera-based crowd surveillance, an end-to-end music foundation model, and professional-grade claims before blind listening and reliability tests.

## Rights and distribution

Do not commit audio, checkpoints, personal libraries, credentials or third-party datasets. No outbound license has been selected yet. Review dependencies and model/data rights before any distribution. Private development does not remove copyright obligations.
