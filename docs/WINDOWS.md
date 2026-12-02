# Windows-first platform plan

Status: accepted platform direction; implementation and physical device tests pending. Windows 11 x64 is the primary target. Linux remains a secondary target behind portable interfaces. Windows 10 and ARM64 are not initial release gates; do not promise support without dedicated validation. WSL, Docker, and a Linux host are not prerequisites.

## Development and dependency strategy

- Native PowerShell, Git for Windows, CMake and MSVC with Windows SDK for native code; C++20 for a standalone backend if required. Pin toolchain and record versions in CI. Use a Python 3.11 candidate environment until compatibility smoke tests establish exact versions; lock CPU and optional CUDA profiles separately. Use `pathlib` and argv-based subprocesses, not bash-only scripts.
- Pin FFmpeg binary/build configuration and review redistributability; handle spaces, Unicode filenames, UNC paths and drive letters. Local disk libraries required initially; network shares/removable media are tested for graceful loss, not guaranteed uninterrupted playback.
- Native PyTorch CUDA wheels matched to supported NVIDIA drivers; no CUDA toolkit requirement for prebuilt wheels unless a tested extension needs it. Run CUDA capability and model inference smoke tests. CPU-only playback and baseline analysis must work without a GPU; expensive ML workers optional. Models that lack reliable Windows wheels are replaceable, not reasons to switch the main OS to Linux.
- Use spawn-safe worker initialization, explicit process entry guards, bounded queue sizes, no inherited CUDA contexts, and deterministic worker shutdown. Cache embeddings/stems to avoid concurrent expensive inference. First benchmark on RTX 3060 12 GB / Ryzen 5 3600 / 16 GB RAM; test low-memory and CPU-only modes.

## Live audio and engine adapter

1. Keep offline renderer and plan compiler platform-independent. Prove them on Windows first.
2. Spike Mixxx on native Windows with WASAPI, a documented MIDI loopback route and controller script. Verify library loading, transport, readback, EQ, cue, sync, scheduling, manual override and failure handling. No guarantee that the bridge can satisfy sample-accurate automation; external MIDI has jitter. Review redistribution rights for any virtual MIDI driver; do not silently install unsigned drivers.
3. If Mixxx bridge is insufficient, record a go/no-go ADR and choose a scoped native extension or independent C++ engine, not both. Independent engine default: event-driven WASAPI shared mode, negotiate supported sample rate/period and use IAudioClient3 where supported. Optional exclusive WASAPI for dedicated output if supported, explicitly selected; optional vendor ASIO for DJ interfaces subject to exact SDK/license/driver support. No ASIO requirement for basic playback. Use device endpoint IDs, not display names, for saved configuration.
4. Keep sample-frame clock in the native engine. Convert canonical 48 kHz render format to actual endpoint format when needed; account for buffering and stretcher latency. Start with a conservative driver-supported period, then reduce only after measurement. For example 256 frames at 48 kHz = 5.33 ms buffer period, not end-to-end latency. Target p99 callback time below half of actual period and zero observed xruns in the stress run; record negotiated formats, driver, buffer, CPU, and load.
5. Support built-in stereo speakers first. For headphone cueing, use separate channel pairs on a multi-output interface; separate endpoints with independent clocks require drift handling and are not an initial guarantee. Bluetooth can have high/variable latency; avoid recommending it for beat-accurate manual monitoring.
6. Handle endpoint unplug, default-device change, exclusive-mode refusal, format renegotiation, sleep/resume and audio service interruption. On loss, cancel or freeze affected plans and require defined user-approved resume behavior; never pretend a failed device is playing. Test deliberate GPU stress and planner crash without interrupting an already prepared transition. Use appropriate MMCSS/audio scheduling without globally boosting process priority.

## IPC and local storage

Same-user restricted named pipes or authenticated loopback for planner/engine transport; bounded commands, explicit ownership/acknowledgment, stale-generation rejection and reconnect reconciliation. No network listener exposed by default. Use Windows Known Folder APIs or equivalent to place persistent DB/settings under per-user LocalAppData; separate disposable cache and configurable music/export locations. Atomic replacement with closed file handles, bounded sharing-violation retries, cache quota and migration backups. No source-library mutation. Log paths locally and redact them from diagnostic exports.

## CI and validation matrix

- Required per PR: native hosted Windows x64 CPU-only tests (pin runner image), schema validation, synthetic audio fixtures, deterministic renderer and packaging smoke when available. Secondary Linux runner for portable core; its success does not substitute for Windows. Test Unicode paths, spaces, spawn, cache file locking, permission errors, subprocess cleanup, 44.1/48 kHz, mono/stereo, corrupt audio and no CUDA.
- Required on physical Windows machine before live alpha: 60-minute stress set, actual loopback/external capture timing and audio quality, endpoint disconnect/reconnect, manual takeover, device contention, GPU OOM, GPU inference concurrency and sleep/resume. Test built-in output and USB audio when available. Record exact OS build, device/driver, buffer, CPU/RAM/VRAM and underruns; don't infer physical audio performance from hosted CI.
- Optional CUDA benchmark job runs on approved GPU host or manually on target PC. Never make a paid service or GPU a prerequisite for unit tests. Treat missing/failed CUDA as degraded feature availability, not app-wide crash.

## Desktop distribution

After core quality gates, Tauri/React/TypeScript is a candidate desktop shell using native Windows MSVC Rust target and WebView2; existing Mixxx GUI may remain during bridge research. Use a Windows installer (.exe or .msi) with per-user install by default, clean-machine installation without Python/Git/build tools, offline playback after setup, explicit optional model download with checksums and license notices. Package only rights-cleared binaries/weights; keep CPU installation small and provide optional GPU resources. Sign release artifacts when a signing identity is available; document unsigned development builds and avoid disabling security protections. Test update/rollback, uninstall, preserved user libraries, recovery from interrupted upgrade, paths with non-ASCII usernames and no admin rights. No forced updates during live performance. Publish supported hardware and versions from actual test evidence.

## Primary sources

- Microsoft low latency audio: https://learn.microsoft.com/en-us/windows-hardware/drivers/audio/low-latency-audio
- WASAPI shared period negotiation: https://learn.microsoft.com/en-us/windows/win32/api/audioclient/nn-audioclient-iaudioclient3
- Mixxx audio settings: https://manual.mixxx.org/2.6/en/chapters/preferences/sound_hardware.html
- PyTorch installation: https://docs.pytorch.org/get-started/
- PyTorch Windows multiprocessing: https://docs.pytorch.org/docs/stable/notes/windows.html
- Tauri prerequisites: https://tauri.app/start/prerequisites/
