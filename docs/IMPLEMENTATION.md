# Implementation specification

Version 0.3 | 2026-12-02 | Offline MVP and future roadmap

## 1. Goal and scope

Build a local autonomous DJ that turns a user-provided library into a continuous, musically intentional set. It should choose tracks and portions, align musical timing, operate deck/FX automation, and accept human overrides. The primary success metric is listener preference over a well-engineered automix baseline, not amount of AI. Target 60-minute sets with 20–40 tracks available for selection, no playback interruptions, and diverse appropriate transitions. Initial tests: steady 4/4 house/EDM, then multi-genre dance; Bollywood/Punjabi and variable-tempo music are explicit next-stage targets. Windows 11 x64 workstation first, Linux secondary; all core gates must pass natively on Windows. See [Windows platform plan](WINDOWS.md). Use local files only (MP3, WAV, FLAC); no streaming dependencies.

## 2. Architecture and responsibility boundaries

```mermaid
flowchart TD
    UI[CLI / later desktop UI] --> D[Set director and session state]
    LIB[Local music] --> A[Analysis workers]
    A --> DB[(SQLite + versioned asset cache)]
    DB --> R[Candidate retrieval]
    D --> R
    R --> P[Policy and bounded plan search]
    P --> C[Compile and validate plan]
    C --> O[Offline preview renderer]
    O --> Q[Technical metrics and learned critic]
    Q --> P
    C --> S[Deadline-aware scheduler]
    S --> E[Live engine adapter / native audio thread]
    E --> M[Master / monitor / recorder]
    E --> D
    UI --> S
    D --> LOG[(Session and decision log)]
    S --> LOG
    LOG --> T[Consent-gated training pipeline]
```

Three timing domains: musical set decisions (seconds to minutes); control scheduling (beats and audio frame counters); audio processing (bounded callbacks). Intelligence and analysis can share a Python process for offline v0; split into processes for live operation. GPU jobs run in a background worker with explicit memory/CPU limits. No network, locks that can block, DB queries, model inference, logging, allocation, disk decoding or UI operations in the native real-time callback. Use fixed-capacity queues and preallocated buffers. Store event provenance and model versions; never use wall-clock scheduling for beat precision.

### Engine strategy

1. Offline Python reference renderer (NumPy/SciPy, FFmpeg, approved stretcher) first; a single canonical plan compiler so offline and live share semantics. Chunk long WAV/FLAC renders; maintain filter state across blocks.
2. Mixxx external controller spike on native Windows: verified virtual MIDI loopback, controller JS and control readback, pinned stable release. Measure jitter and ensure transport, sync, cue/loop/EQ, fader, load and stop can be controlled reliably. Use Mixxx internal quantization where available; MIDI alone is not sample-accurate. Do not assume an embeddable Mixxx library or a headless server. A UI initially running Mixxx is acceptable.
3. If the bridge cannot meet the live timing contract, choose (a) a narrow GPL-compatible native Mixxx extension after licensing review or (b) standalone C++20/MSVC/CMake audio backend with WASAPI shared-mode device I/O by default, optional exclusive mode and ASIO subject to driver and licensing verification. Do not build both. Require preview/live equivalence measurements before replacing the reference renderer.
4. Real-time MVP two decks; later four decks and stem lanes. Use prefetch/decode workers, resampling to device rate, tempo-preserving stretch, latency compensation, per-deck gain/EQ/filter/FX, master limiting, cue output and recording. Do not turn sample-level DSP into Python callbacks in production.

## 3. Repository modules (planned)

```text
src/autodj/       # CLI, library, analysis, retrieval, director, plans, metrics
src/autodj/dsp/   # reference offline renderer, stretcher adapter
src/autodj/live/  # engine interface, scheduler, Mixxx adapter
src/autodj/ml/    # learned ranker, critic, policy, checkpoint registry
native/           # only if native spike requires it
apps/desktop/     # after core gates; Tauri/React candidate or reuse Mixxx GUI
schemas/          # versioned plan and later dataset contracts
benchmarks/       # reproducible manifests and reports (no private tracks)
tests/            # unit, generated-audio, integration, failure injection
```

Use Python 3.11 initially; test dependency compatibility before pinning (All-In-One has native dependencies). Keep per-worker environments if necessary. `uv`/lockfiles for Python, CMake for native components if adopted, SQLite migrations, ruff/pytest, CI with generated audio only. Use typed adapters and file-based IPC for v0; local length-framed JSON/Protobuf for live commands with protocol version, request ID, monotonic sequence, acknowledgment and timeout. Do not overengineer microservices.

## 4. Music library and analysis

Ingest: file discovery -> metadata -> content hash -> canonical decode -> cheap features -> neural rhythm -> phrase/cues -> optional embeddings and stems. Use bounded queues with cancellation, progress, retries and a failed state. Reuse unchanged analyses by `(audio hash, extractor, version, config hash)`. Separate song identity from file identity (remixes/radio edits distinct); maintain duplicate-family IDs for splits/repetition. Never modify source files.

Store original sample rate, canonical frame count, duration, audio hash, rights status, tags, artist/title, BPM estimate and per-beat tempo, beat/downbeat timestamps as integer source frames, meter and confidence, key/chroma over time, RMS/LUFS, spectral bands, onset density, vocals/activity, segments with confidence, candidate cue in/out, energy and embeddings. Store waveform min/max summaries in cache. Confidence must drive fallback, not merely display UI. Preserve user edits separately; manual beat grid wins until explicitly reset. Variable tempo uses a beat-to-source-frame map, not one BPM. Support half/double tempo hypotheses; reject impossible or uncertain meter changes for long blends.

Suggested schema: `tracks`, `assets`, `analysis_runs`, `beat_grids`, `segments`, `cues`, `embeddings`, `rights`, `sessions`, `plans`, `events`, `ratings`. DB holds paths and checksums rather than giant PCM blobs. Atomic cache write/rename then DB publish; LRU cache on disk with pinning for live decks. Reconcile orphaned files at startup. Use `analysis_schema_version`, `model_sha256`, `config_hash` and `created_at` for reproducibility.

## 5. Musical planning

Set state includes time remaining, active deck and cue, master beat clock, recent tracks/artists, energy target, requests and constraints, last technique, candidate cache availability, user/manual authority. Director chooses evolving target energy and novelty; no LLM required. Plan receding horizon of 2–4 tracks (small beam search), commit only next transition, replan after requests, changes, confidence failures, or manual takeover. Use repetition penalties and enforce user bans/explicit exclusions as hard constraints. Give priority to valid requests only when they can be mixed safely. Optional LLM converts natural language to validated style settings and requests, with track IDs restricted to retrieval results, no file/network/code permissions.

Retrieval: filter playable/local/rights-appropriate tracks, duplicate/recent exclusions, available cue data; retrieve 30–100 candidates by tempo hypothesis, harmonic/chroma, mood and embeddings. Use simple weighted scores and an exact/vector index only when library scale warrants it. The ranker learns preference, not eligibility. Weights configurable per genre; tempo/key compatibility soft when a deliberate cut is used. Candidate score combines beat confidence, cue/phrase compatibility, vocal collision, predicted energy change, tempo cost, harmonic friction, recent repetition and novelty. Never silently infer genre or audience mood from insufficient metadata.

Transition search: for top 5–10 tracks, enumerate feasible in/out cue pairs, duration 4/8/16/32 bars, technique and stretch hypotheses. The offline MVP uses short 4/8-beat sync only inside corroborated pulse windows when the downbeat is unknown. It otherwise requires a usable unsynced overlap or skips the pairing. A manual clean cut remains part of v0. Cheap score prunes candidates; rendering and rescoring the top 3–5 is future work. Supported automation includes equal-power blends and EQ bass exchanges; later techniques include echo tails, loop bridges, stem bridges and tempo pivots. All transitions must fit available source frames and active-deck transport, with no conflicting commands or unknown assets.

Candidate scoring has hard constraints (valid source frames, finite values, no underrun risk, timing/confidence threshold for technique, available assets, gain limits), soft musical scores and optionally learned critic. Rank based on loudness-matched preview, not raw loudness. Measure beat phase, vocal activity overlap, low-band spectral overlap, chroma dissonance, spectral/loudness discontinuity, stretch cost, structure alignment and technique variety. These are proxies, not definitions of quality; do not punish intentional silence/drop uniformly. Search may stop early at deadline; always retain safe fallback. For multi-deck stem mixing use discrete stem gains/masks and bounded ramps; verify masks do not introduce simultaneous low-band overload. MixWeaver [research R6] is a useful design comparison.

## 6. Plan contract and timing

See `schemas/transition-plan.schema.json` and `examples/phrase-blend.json`. Version 0 expresses two-deck transitions in musical beats relative to transition start, explicit source cue frames and reference sample rates, master BPM, technique, and automation knots. Constant tempo and 4/4 only in v0; future variable-tempo master map version. Use source frame positions independent of output rate; compile beat offsets to output frames with consistent rounding from an absolute epoch: `frame = epoch + round(beat * 60 * output_rate / bpm)`. Avoid summing rounded per-beat intervals. Internally keep integer frame clock and sample offset within callback. Latency compensation is per-deck and device. Parameter curves interpolate in stated domain; fader gains linear amplitude, EQ gains dB, exponential smoothing for discontinuities; a cut is an explicit intentional step with click-safe ramp. Schema is structural; compiler enforces cross-field semantics (sorted points, unique lane, no conflicts, range and cue availability), and resolves curve interpolation. Do not accept model-generated code.

Plan state: proposed -> validated -> prepared -> committed -> executing -> completed / canceled / failed. `prepare` pins assets and confirms deck/clock ownership. `commit` immutable plan and generation token; manual override revokes future automation and sets safe ramp. Acknowledgment must carry plan ID, generation and scheduled frame. Duplicate command IDs idempotent. Stale generations rejected. At commit no model call is required. Log candidate scores, version, reason for rejection, fallback and actual execution frames. Live engine owns truth; orchestrator polls snapshots/events. Reconcile state after reconnect.

## 7. Audio safety and reliability

Decode/preload incoming track before scheduling; deadline budget set by remaining phrase time, use current deck loop/fade if necessary. If AI worker fails, maintain current track and known safe prepared successor. No successor: continue until end then controlled fade (never invent a track). Low-confidence beat grid: manual edit, short non-beat crossfade or intentional cut; no risky long sync. Missing stems: full-mix transition. Invalid plan: reject before execution. Device loss: stop safely, reconnect only under explicit policy. Manual controls always take precedence. Master limiter and headroom; offline true-peak measurement (e.g. target <= -1 dBTP as proposed starting point), no persistent hard clipping. Keep limiter behavior identical in preview and live backend or record discrepancy. A live 48 kHz/256-frame callback has ~5.33 ms budget; benchmark p99 below 50% of the actual negotiated block period and zero observed xruns as gate, not a guarantee. Measure callback telemetry from outside RT thread. Fault injection includes GPU OOM, malformed plan, slow decode, corrupt audio, engine disconnect, empty queue and manual control during scheduled mix.

## 8. CLI and desktop

The [offline CLI](OFFLINE_MVP.md) implements `scan`, `analyze`, deterministic `plan`, `preview`, and `render`. `plan` writes a v0 session manifest and its decisions; `render` writes lossless WAV, a cue sheet and metrics. `plan` and `render` both support dry-run. Track inspection, a blind comparison workflow, live control, and training are future work. Desktop later: aligned waveforms, editable beat grid, library search, next tracks/why chosen, queued transition preview, deck controls, auto/manual toggle, safe stop, export, privacy and resource settings. No need to design custom skins before audio quality validation.

## 9. Testing and acceptance targets

| Layer | Proposed gate |
|---|---|
| Analysis | Held-out steady 4/4 beat F1 >= 0.90 and downbeat F1 >= 0.80 at ±70 ms; report per-genre, coverage and abstention (not just easy cases). |
| Synthetic timing | Compiler event placement within one output frame of expected; phase error after alignment <= 10 ms on synthetic fixtures. |
| Offline quality | No NaNs, hard clipping or unintended gaps, exact plan duration within defined tails; deterministic plans for fixed seed; render peak/loudness logs. |
| Music quality | Blind paired comparison on >=100 held-out pairs with multiple listeners, grouped confidence intervals; improvement over phrase-aware baseline, not just crossfade. |
| Real-time | 60 min stress set, zero observed underruns on target machine and no uncontrolled silence; p99 callback <50% buffer period; report hardware and buffer. |
| Recovery | All injected failures result in documented fallback/manual control; no invalid plan reaches audio thread. |
| ML | Beat-feature baseline vs learned ranker, held-out tracks/artists/sets, ablation and human preference improvement before rollout. |

Tests must cover 44.1/48 kHz, mono/stereo, silence, clipping, corrupt files, half/double BPM, irregular beats, beat grid edits, asymmetric fade, extreme pitch shift rejection, stale events, duplicate requests and cancellation. Generated fixtures are safe for CI. Authorized listening corpus kept private and versioned by IDs, not audio in Git. See AI document for evaluation protocol.

## 10. Hardware, storage and deployment assumptions

Target: Ryzen 5 3600, RTX 3060 12 GB, 16 GB RAM. This is a proposed development machine, not a measured capacity. Keep GPU inference and training separate from live playback; only one heavy model worker initially, unload idle models; precompute stems/embeddings, use mixed precision only after parity/quality checks. Limit preview concurrency based on audio health. Four stereo 4-minute stems at 44.1 kHz/16-bit occupy 169.3 MB decimal (161.5 MiB), or 169 GB for 1,000 tracks uncompressed; 32-bit float doubles. A 768-dimensional fp16 embedding per second for 1,000 four-minute tracks adds ~369 MB before metadata. Cache compression and eviction matter; source audio separate. Estimate storage with actual file sizes and retain only next-set stems when needed.

Start native Windows 11 x64, CPU playback, same-user authenticated local IPC (named pipes or protected loopback), no cloud service. Optional GPU profile disabled if unsupported. Benchmark on CPU and CUDA; record real-time factor, VRAM peak, CPU/RAM, disk throughput and cache size. Never invent inference throughput. A 20-second preview rendered at 5x realtime takes 4 s; 5 sequential previews take 20 s before analysis overhead, so prune before rendering and reserve a fallback. Benchmark actual stretch/FX/render speeds. No training during a live set by default.

## 11. Security, privacy, licensing

File selection is explicit; no collection of audio outside library roots. Treat metadata and model output as untrusted. Local IPC restricted to same-user named pipes or authenticated loopback (protected Unix sockets on secondary Linux); no shell interpolation, path traversal or automatic remote code execution. Model weights pinned by checksum, provenance and license; use safer tensor formats where available. Do not share tracks, stems, user preferences or logs without opt-in. Rights ledger must authorize every research example. See research doc for dependency decisions. No microphone or camera by default.

## 12. Delivery policy

Implement milestones in BACKLOG.md in order. Keep each experiment reproducible and distinguish design targets from observed results. Avoid shipping a learned feature unless it improves an appropriate baseline and respects resource/deadline constraints. Do not declare human-equivalent performance based on one playlist or demo. Open questions: intended distribution license, cleared corpus access, measured Windows WASAPI/optional ASIO backend behavior and target device latency, exact genre priorities, and whether the product ultimately needs a standalone UI or Mixxx integration.
