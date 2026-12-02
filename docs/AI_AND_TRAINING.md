# AI architecture and training strategy

## 1. Decision: modular learned components, not a foundational model

The initial DJ is a deterministic planner operating a real audio renderer. Add ML only where supervised or preference data exists and where it improves a reproducible baseline. An LLM may translate instructions into a validated session intent, but neither the live controller nor the audio renderer depends on an LLM. No audio generation model is required. No expectation that pretrained encoders know how to DJ.

### Offline MVP engine and decision path

1. **Analysis** decodes the selected local assets and stores versioned source-frame
   cue estimates plus canonical activity ranges. It distinguishes a full 4/4 grid
   from a short, corroborated pulse with no inferred downbeat. Silence and uncertain
   timing are explicit evidence the planner must handle, not missing values to guess.
2. **Set selection and transition scoring** use bounded deterministic search over
   eligible tracks and cues. Estimated energy, stretch cost, key and bass collision
   are scoring proxies. Audible source ranges and timing support are hard constraints.
   The fallback is an unsynced overlap where feasible or a safe end; it does not turn
   uncertain timing into apparent beatmatching. `decisions.json` explains each choice.
3. **Compilation, preview and rendering** use the same v0 transition contract. The
   compiler rejects invalid source coordinates and overlapping handovers. The renderer
   applies approved automation, measures post-envelope deck activity and true peak,
   and exposes cues and local WAVs for review. Neither a ranking score nor a future
   model overrides the compiler or renderer.

The MVP needs better **evidence** before more intelligence: broaden the authorized,
annotated test corpus; distinguish beat errors from downbeat/phrase errors; and add
repeatable blinded listening against the deterministic reference. Test any alternative
beat detector on identical held-out excerpts and report errors, coverage, CPU cost
and false confidence. Source excerpts or ratings used for tuning stay separate from
held-out evidence. Only consider a learned ranker or critic if the remaining problem
is ranking already valid transitions and a held-out, level-matched comparison shows
better listener preference at comparable cost. Private test recordings are not
training data by default. See the [MVP verification](OFFLINE_MVP.md) for the evidence
actually collected in this iteration.

| Component | Initial implementation | Learned successor | Adoption requirement |
|---|---|---|---|
| Perception | Beat This!, chroma, onset, loudness, cues | Frozen MERT features, optional structure model | Better retrieval/quality on held-out genres |
| Track selection | Weighted scoring + constrained beam search | Gradient-boosted ranker, then small context transformer | Better preference and set coherence |
| Technique choice | Rule library + discrete search | Classifier/conditional policy | Better held-out quality at same latency |
| Automation | Validated curve templates | TCN/transformer predicting constrained knots | Better than optimized templates in blind tests |
| Critic | Technical constraints + interpretable score | Pairwise preference head over actual rendered audio | Calibrated, generalizes, improves chosen mixes |
| Audience | Explicit requests/ratings, manual energy control | Personalized small preference model | User opt-in and demonstrable benefit |

The most realistic custom-model route is to freeze pretrained representations and train lightweight supervised heads. Start much smaller than 10–30M parameters; increase size only after data scaling experiments. Model architecture is a hypothesis, not a guarantee of musical competence.

## 2. Data and feature representations

For each track, store beat-aligned features and optional 768-dimensional projected encoder embeddings. Aggregate short audio windows to beat/bar/phrase using actual time boundaries, preserving relative positions and missing/confidence masks. Use beat-aligned rather than arbitrary 30-second inputs to retain phrase information; the encoder can still operate in overlapping fixed-length windows. Include absolute tempo, local tempo, meter, key/chroma, normalized band energy, onset density, vocal probability, stem activity, phrase position, cue confidence and label. Test embedding dimensionality and pooling. Frozen embeddings are convenient but may discard subtle phase and EQ features; supply explicit fine-time DSP features to the critic and transition model. All normalization fitted on training fold only. Style/language/era tags are optional and never fabricate missing labels.

### Data schemas (logical, to be versioned)

`TrackAsset`: asset ID, song/remix/artist family IDs, source hash, rights ID, duration, source sample rate, extractor and checkpoint hashes.

`Demonstration`: session ID, DJ pseudonym, style, source asset IDs, source-to-mix beat/warp map, timestamped user controls, executed events, mix render ID, consent and rights IDs, label origin and confidence. Direct logs preferred; reconstructed events may be unknown or ambiguous, never treated as exact.

`Candidate`: session state, outgoing/incoming cue, track IDs, technique, plan JSON, renderer version, output hash, technical metrics, provenance, quality flags and render location.

`Preference`: candidate A/B IDs, blind order, winner/tie/invalid, listener pseudonym, genre expertise, optional reason, confidence, consent. Compare within identical track pair and musical intent when learning transition quality; separate set-flow and track-selection tasks.

Dataset manifests immutable and checksum-verified. Keep raw audio out of Git, do not copy from streaming sources without permission. Track rights for source recording, mix, performance logs, embeddings, training, redistribution, and public demonstration separately. Unknown rights => excluded from training. No uploading private library without consent.

## 3. Acquire data in stages

| Stage | Planning target, not existing data | Purpose |
|---|---|---|
| D0 | 50–100 cleared songs, synthetic beat fixtures, 100 human-annotated excerpts | Analysis and deterministic baseline |
| D1 | 200–500 cleared tracks, 1,000 feasible pairs, 5–20 generated variations per pair | Optimize techniques, technical metric calibration and candidate negatives |
| D2 | 2–5 DJs, 500–2,000 direct transitions, 2,000–10,000 preference comparisons | Initial ranker and critic; assess learning curve |
| D3 | More DJs/styles, 10k+ verified transitions and larger preference dataset if feasible | Context policy and flexible automation |

Counts are proposed collection budgets, not evidence that a given count is enough. Do not collect huge amounts before pilot reliability checks. At 10–20 seconds per comparison, 2,000 ratings require roughly 5.6–11.1 person-hours of rating interaction (plus audio listening time if separate, annotation setup and review); 10,000 comparisons multiply this by five. Recruiting DJs, licensing and adjudication may dominate cost. Record sessions with instrumented Mixxx/control bridge, timestamp control values plus engine frame/time, store initial deck state and track identity. Capture both controller input and actual effective software controls. Normalize per parameter and record device-specific mapping. For inverse modeling, align original audio to mix by tempo-/pitch-tolerant fingerprinting and beat-synchronous DTW; estimate gain/EQ with bounded optimization; use only high-confidence overlapping sections. Unknown effects and source edits can make labels nonidentifiable. Use as weak labels, not ground truth. Synthetic candidate variation teaches technical discrimination, not taste; never use a rule's output as evidence that ML surpasses that rule.

Review [research sources](RESEARCH.md) for available external metadata and rights. UnmixDB is useful as alignment regression; Raveform/1001Tracklists for structural priors and sequencing when permitted; DJTransGAN pipeline for reproduction. If access fails, the whole project remains viable as rules + optimization + direct opt-in data, but custom policy claims must be deferred.

## 4. Model designs and training

### A. Track/technique ranker: cheapest useful custom model

Start with logistic regression or LightGBM/XGBoost-style pairwise ranking on explicit features, no GPU required. Train on human next-track choices and alternative candidates available at that time (or synthetic negatives labeled as such). Retrieval pool is not assumed to equal historical DJ's actual library. Sample hard negatives with similar tempo/key but weak phrase fit, genre-matched positives, randomized eligible negatives. No leakage from future set choices. Group loss by decision context. Use cross-entropy over sampled candidates or pairwise logistic loss `-log sigmoid(s_pos - s_neg)`. Handle multiple plausible answers and weak historical labels with weighting; ranking metrics alone cannot establish good sets.

If the baseline improves choices, test a small transformer: project each track/bar summary into d=128 or 256, encode recent 4–8 track summaries, cross-attend candidate cues to session context; shared MLP scores each candidate and technique. Separate masked output heads for cue pair, duration and technique; or score complete feasible plan tuples to avoid incompatible independent heads. Start 2–4 layers, 4–8 heads, roughly 1–5M parameters as an experiment. Score only supplied eligible IDs. Include set-style and energy target embeddings. Search supplies candidates and hard constraints; model does not generate unbounded action sequences. Train with AdamW, early stopping, class-balanced and confidence-weighted losses; tune on validation only. Compare top-k accuracy/NDCG, preference and long-horizon coherence against rules and boosted trees.

### B. Mix critic: preferred first neural model

Architecture: frozen music encoder for outgoing/incoming/rendered snippets, plus log-mel or spectral onset features around transition and explicit metrics, pooled into a small temporal CNN/MLP (initial trainable 0.5–3M). Score each candidate conditional on intended style, cues and transition context. Train on within-pair A/B labels with Bradley–Terry loss `P(A preferred) = sigmoid(scoreA - scoreB)`, support ties by soft target or separate tie model; weight unreliable labels and separate ratings by listener groups where useful. No MERT-only dependence: embeddings may ignore subtle clipping, timing and frequency conflicts. Hard safety gates precede neural scores. Randomize playback order, loudness-match candidates with a fixed measurement protocol while preserving intended local dynamics. Include hard negatives and successful examples from different methods, and avoid trivial source-identity shortcuts.

Evaluate accuracy, log loss, calibration and agreement by genre and listener expertise. Most important test: blinded comparison between candidates selected by critic versus candidates selected by deterministic score, using same search budget and pairs. If no gain, keep rule-based critic. Add out-of-distribution abstention based on feature/genre coverage, confidence and model disagreement. Never claim the critic literally understands human taste without evaluation.

### C. Automation model: later, if template search saturates

Input: aligned outgoing/incoming stem or full-mix features, beat indices, intended cue/duration/technique, context and quality masks. TCN or compact encoder-decoder transformer outputs 4–32 bounded control knots per lane (deck gain, EQ, filter, stem gain and permitted FX). Use sigmoid/tanh bounds, fixed endpoints where technique requires, monotonic gains when applicable, explicit cuts with safety ramps. Renderer compiler rejects conflicting events and clamps/rules invalid proposals; never execute arbitrary code. Predict multimodal choices using technique-conditioned alternatives rather than averaging mutually exclusive drops and blends.

Train from direct automation logs with masked Huber loss on gains (appropriate units) and timing; add smoothness and endpoint losses for non-cut curves, optionally differentiate an offline EQ/fader render for spectrogram/audio similarity. Compare with template interpolation and DJTransGAN-style learned baseline. Recovered labels receive confidence weight. Perceptual similarity to a single human demonstration is not equivalent to quality. A preference-based reranker or critic-guided bounded search can refine the output. Only consider RL after preference model validity; use offline/simulation experiments with human held-out validation to detect reward hacking. Do not train live against audience without consent.

### D. Long-term set planner

Track selection affects future choices. Initially beam search horizon 2–4, rerank candidate transitions jointly with energy arc and repetition constraints, commit one. Train a sequential policy only after sufficient real sets and preference annotations; use session history and optional user goal rather than fixed global “best” transition. Evaluate end-to-end 20–60 min sets with human judgments (pacing, novelty, cohesion, appropriate genre shifts), not only per-transition quality. Keep control algorithms deterministic.

## 5. Experiment design and leakage prevention

Split by source track/remix family and DJ set before creating synthetic candidates (e.g. 70/15/15 train/val/test groups, adjust for dataset size). Also report artist-disjoint and DJ-disjoint tests and completely held-out genre stress tests. A track appearing across two sets can connect split groups; use connected components or reserve a manually curated disjoint evaluation corpus. Never let near-duplicate audio appear across folds. Generate training and test render variants separately. Freeze held-out manifest and evaluation procedures before tuning. Use consented listener panels; randomize order and anonymize model labels; report number of listeners, samples, ties and clustered bootstrap intervals by pair/listener (not each click treated as independent). Compare against human reference when authorized, with matched excerpts and blind conditions. Set pre-specified minimum worthwhile improvement after pilot; initial gate: chosen learned transitions preferred >55% with 95% clustered CI above 50% over tuned baseline. This is a target, not achieved. Include failure rate and latency; no single preference rate implies human parity.

Experiments: E0 crossfade; E1 beat/key/phrase rules; E2 multi-technique optimized search; E3 E2 + conventional learned ranker; E4 E3 + frozen encoder embeddings; E5 E4 + preference critic; E6 E5 + learned automation; E7 long-horizon learned policy. Ablate each feature, keep candidate pools and compute budgets comparable, document failure categories. Track calibration, technical rejection rate, abstention, CPU/GPU/disk latency, and measured subjective quality. Save manifest, config, seed, git commit, package versions, data/checkpoint hashes and evaluation results. No benchmark cherry-picking.

## 6. Compute and training implementation

Native Windows 11 x64 consumer GPU target RTX 3060 12 GB: use frozen encoder extraction in bounded batches, store cached embeddings (fp16 only after checking quality), then train small heads with PyTorch mixed precision and gradient accumulation. Start CPU ranker. For a 5M-parameter network, fp32 weights alone are ~20 MB; weights/gradients and Adam moments alone ~80 MB, excluding activations, mixed precision copies, optimizer implementation and backbone. GPU memory therefore depends much more on windows, batch size, and encoder/separation than simple parameter count. Do not promise runtime. Profile 100 batches and log peak VRAM, throughput, loss and audio I/O. Increase data/model only if learning curve warrants it. Keep training off during live performance. If GPU cannot handle raw audio windows, precompute encoder features and use CPU metrics; optional rented GPU only after reproducible local bottleneck. No cloud training required for first ranker. Pin Windows-compatible Python/PyTorch/CUDA wheels; verify `torch.cuda.is_available()` and checkpoint inference on the target PC. Windows worker processes use spawn, so guard entry points with `if __name__ == "__main__":`, initialize CUDA in the child worker, and begin with DataLoader num_workers=0. Avoid reliance on Linux-only fused kernels or extensions; optional incompatible models must have an explicit fallback. See [Windows platform plan](WINDOWS.md).

Implementation pipeline: `prepare` validates rights/manifest -> `extract` pinned cached features -> `make-splits` -> `train` -> `eval` -> `export` -> `verify` -> `promote`. Export ONNX only if numerical and ranking parity tests pass; otherwise PyTorch worker. Checkpoints include feature/schema versions, normalization, dataset/license provenance, metric report and supported styles. Default fallback to previous validated version if corrupt/incompatible. Model registry is local; do not automatically fetch executable remote model code. Provide human override and reason code for each action.

## 7. Milestone decisions

If rhythm detection is unreliable, fix data/analysis first; learned transition models cannot rescue broken beat grids. If optimized deterministic search wins blind tests, ship it and stop training until better labels are available. If ML fails on open-format/Bollywood, keep it disabled for that genre while collecting representative annotations. If a reliable license-compatible engine cannot be selected, stay offline. If no lawful training corpus can be assembled, do not launch custom training; the application remains a deterministic DJ with optional LLM director. Success is evidence-driven, not a commitment to a neural network.
