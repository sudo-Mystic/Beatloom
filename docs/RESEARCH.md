# Research and feasibility

Review date: 2026-12-02. This is a desk-research assessment, not a reproduction of papers or a benchmark. Links are primary papers, project documentation or dataset records where available. All numerical performance gates elsewhere are proposed targets, not measured results.

## 1. Evidence and what it does (and does not) establish

| Reference | Evidence | Engineering implication | Limitation |
|---|---|---|---|
| [R1] Vande Veire & De Bie, 2018 | A complete automatic DnB mixing system combining music analysis, selection and transition rules; subjective evaluation with 18 DnB listeners | Strong baseline: genre-specialized rules, downbeats, phrase matching, diversity controls | Narrow genre, small listening study; does not establish human equivalence |
| [R2] Kim et al., 2020 | Alignment across 1,557 mixes, 13,728 tracks, 20,765 transitions | Learn cue positions, overlap lengths, tempo/key changes and sequencing priors | Recovered parameters are approximate; access to original recordings and metadata requires authorization |
| [R3] Chen et al., ICASSP 2022 | Differentiable EQ/fader transition generation trained from DJ mixes | Reproduce a learned controller baseline; predict editable curves rather than synthesize audio | Cannot infer every effect or prove crowd-aware performance; reproduce environment and license check |
| [R4] Temporal considerations, 2025 | Separates DJ tasks at different temporal granularities | Independent set planner, transition planner and audio clock | No single demonstrated human-equivalent model |
| [R5] Raveform, 2026 | 4,902 mix links, 56,873 track links; expert structural annotations for 1,423 tracks | Structural/cue evaluation and positive sequence examples; investigate alignments | Links are not an audio corpus or permission to download/train; EDM bias |
| [R6] MixWeaver, ISMIR 2026 | Stem-aware transition generation using structured discrete optimization | Make a bounded search baseline for cue, stem and automation choices before expensive end-to-end ML | Private source music dataset; not a turnkey public training corpus; EQ scoring an extension |
| [R7] Princeton thesis, 2025 | DTW alignment and CNN prediction of EQ/fader signals | A simpler supervised TCN/CNN baseline alongside the GAN | Recovered labels and evaluation need independent validation |

**Conclusion:** technically competent autonomous mixing is plausible on consumer hardware. Musical taste across genres, audience response and consistently inventive transitions remain research problems. No reviewed result establishes that the proposed full system equals a professional human DJ. A narrow, measurable initial target is essential.

## 2. Existing components and build-versus-buy

| Area | Candidate and recommendation | Verify before use |
|---|---|---|
| Live playback | Mixxx [R8], existing C++/Qt DJ application. First spike a native Windows WASAPI external virtual-MIDI/controller-script adapter against pinned stable release. Do not assume a headless SDK or sample-accurate external MIDI. | GPLv2 distribution implications; control semantics, latency, available stem control, file loading, transport feedback. If adapter lacks reliability, implement a native scheduler via a narrowly scoped fork or independent engine. |
| Offline renderer | Python NumPy/SciPy reference mixer, FFmpeg decode and an explicit time-stretch adapter. Reproducible and debuggable before production DSP. | FFmpeg build/configuration license; validate stretch artifacts and pitch, no naive resampling for beatmatch. |
| Time stretch | Rubber Band [R9] candidate; compare against available Mixxx engine options and permissively licensed alternatives such as SoundTouch (verify exact package license). | Rubber Band GPL or paid commercial license; offline vs real-time mode, latency and source availability; compatibility with Mixxx GPLv2 specifically is not automatic. |
| Beats/downbeats | Beat This! [R10] as first detector; code and published weights MIT per upstream. Compare with human annotation and a simple Librosa baseline. | Half/double-time errors, meter, timing and confidence calibration, pinned weights. |
| Structure | All-In-One [R11], existing analysis for beats/downbeats/segments. Use only as optional independent worker. | Code MIT; checkpoint terms, Demucs dependency, native Windows PyTorch/NATTEN wheels (optional model if unavailable), output reliability; no assumption of same performance on older Bollywood. |
| Key and features | Librosa, chroma, loudness, onset and spectral features. Optional Essentia [R12] for research comparisons. | Essentia licensing distinguishes library and models; many model terms are noncommercial, do not distribute by default. |
| Music representation | MERT-v1-95M [R13] as experimental frozen encoder; compare with no-embedding features and newer encoders only after profiling. | Review exact weight and training-data provenance terms; use pinned reviewed remote code or vendor audited implementation, never blindly execute trust_remote_code. |
| Stems | Demucs [R14] or a benchmarked RoFormer checkpoint, offline only initially. | Demucs source MIT but weights require separate rights verification. Archived original upstream and maintenance fork; verify checkpoint and dependencies. No unverified model downloads or redistribution. |
| Technique registry | Open Transitions [R15] for ideas and possibly code reuse after inspecting tests, audio fidelity and license. | Research/prototype status; do not assume all techniques are usable or all claims demonstrated. |
| Training | PyTorch, scikit-learn, optional LightGBM; ONNX Runtime only after export parity checks. | Lock exact versions separately for workers; CUDA availability; reproducibility. |
| Storage | SQLite WAL for metadata; local content-addressed cache; NumPy/Parquet for tensors/experiment records. | Single writer, migrations, backup, cache quotas, provenance. |

## 3. Dataset assessment

- Raveform: use permitted annotations and alignment metadata to investigate sequencing and segment classification; track URLs alone provide no license to acquire or process music. Contact rights holders/data maintainers for original source access where needed.
- 1001Tracklists alignment study: metadata was provided with permission. Reproduce methodology using an authorized collection; do not scrape or download streaming recordings as a default data pipeline.
- UnmixDB [R16]: synthetic mixes with source/mix ground-truth labels. Good alignment and inverse-mixing regression test. Audit individual audio rights and exact dataset terms before training or redistributing.
- DJTransGAN data-generation pipeline [R17]: reference implementation for matching source segments; not an automatically cleared audio corpus.
- MTG-Jamendo [R18]: track/tag supervision and potential source material where individual licenses allow intended use. Not human DJ demonstrations.
- In-house data: commission/obtain explicit permission for tracks and recorded controller sessions, then pair them with generated negative and alternative transitions. The highest-value reliable supervision is direct controller logs, not guesses recovered from audio.
- [DJ Mix Dataset](https://huggingface.co/datasets/djmix/transitions): alignment/transition fields appear useful; assess scope, completeness, terms and duplication before integration. Do not assume dataset cards confer music rights.

## 4. Critical feasibility experiments (in order)

1. **Audio parity:** render two synthetic click/tones tracks with known beats and crossfader curves. Verify length, timing and gain. Then listen to 20 cleared pairs for stretch artifacts.
2. **Rhythm and structure:** annotate at least 100 authorized tracks across target genres; measure beat/downbeat F1, phase error, cue usability and abstentions; separate steady/variable tempo.
3. **Transition quality:** compare equal-power crossfade, BPM/key matching, phrase-aware baseline and optimized technique selection; use loudness-matched blind ratings on unseen tracks.
4. **Live control:** test native Windows Mixxx adapter with virtual MIDI loopback and WASAPI and capture output under CPU load; measure command-to-audio timing and faults. A reliable offline renderer is not proof of reliable live output.
5. **Stems:** measure separator wall time, memory and audible artifacts on 20 tracks; confirm original mix remains available. Stem summation may not equal original; avoid gain jumps when switching.
6. **Learning:** compare frozen audio embeddings and conventional features using same held-out candidate sets; train ranker only when labels exist. Require measurable gain over deterministic planner before adopting.

## 5. Primary sources

- [R1] https://doi.org/10.1186/s13636-018-0134-8 — genre-specific autonomous DJ system.
- [R2] https://mir-aidj.github.io/djmix-analysis/ ; https://arxiv.org/abs/2008.10267 — mix-to-track subsequence alignment.
- [R3] https://www.sony.com/en/SonyInfo/technology/publications/automatic-dj-transitions-with-differentiable-audio-effects-and-generative-adversarial-networks/ ; https://github.com/ChenPaulYu/DJTransGAN
- [R4] https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.TIME.2025.20
- [R5] https://mir-aidj.github.io/raveform/ ; https://reference-global.com/article/10.5334/tismir.288
- [R6] https://ismir2026program.ismir.net/poster_428.html — MixWeaver.
- [R7] https://theses-dissertations.princeton.edu/entities/publication/86237923-6f8a-4172-a6e7-d639e97d38d1
- [R8] https://github.com/mixxxdj/mixxx ; https://manual.mixxx.org/2.3/en/chapters/appendix/mixxx_controls ; https://github.com/mixxxdj/mixxx/wiki/midi-scripting
- [R9] https://breakfastquay.com/rubberband/ ; https://github.com/breakfastquay/rubberband
- [R10] https://github.com/CPJKU/beat_this
- [R11] https://github.com/mir-aidj/all-in-one
- [R12] https://essentia.upf.edu/licensing_information.html
- [R13] https://huggingface.co/m-a-p/MERT-v1-95M
- [R14] https://github.com/facebookresearch/demucs ; https://github.com/adefossez/demucs
- [R15] https://github.com/chance600/open-transitions
- [R16] https://zenodo.org/records/1422385
- [R17] https://github.com/ChenPaulYu/DJtransGAN-dg-pipeline
- [R18] https://github.com/MTG/mtg-jamendo-dataset

## Windows platform evidence (supplement)

- [W1] https://learn.microsoft.com/en-us/windows-hardware/drivers/audio/low-latency-audio — WASAPI low-latency and device-supported buffer periods; measure rather than assume a fixed latency.
- [W2] https://learn.microsoft.com/en-us/windows/win32/api/audioclient/nn-audioclient-iaudioclient3 — shared-mode period negotiation.
- [W3] https://manual.mixxx.org/2.6/en/chapters/preferences/sound_hardware.html — Mixxx Windows WASAPI and ASIO support; verify exact build/driver.
- [W4] https://docs.pytorch.org/get-started/ — native Windows CUDA installation and compatibility.
- [W5] https://docs.pytorch.org/docs/stable/notes/windows.html — spawn-based multiprocessing and Windows limitations.
- [W6] https://tauri.app/start/prerequisites/ — Windows MSVC and WebView2 prerequisites.

Windows is the primary target. These references support platform feasibility, not measured audio latency or successful installation of every model. See [Windows platform plan](WINDOWS.md) for mandatory validation.

## 6. Legal and operational boundaries

Track playback, training, derivative recordings, public performance and distribution may require distinct permissions. This is not legal advice. Maintain a rights ledger for every training asset and model weight; separate personal playback library from research-cleared assets. Block training exports if rights are unknown. No cloud upload of tracks by default. No scraping DRM or bypassing streaming controls. Keep dependency license inventory, notices, model cards and provenance. Before public distribution choose a compatible license strategy; using IPC does not automatically resolve GPL obligations. No decision to publish proprietary or open-source made in this spec.
