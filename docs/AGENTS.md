# docs/ — Design Documentation

Contains design specs, debugging guides, and research notes. Not auto-generated — maintained manually.

## Why this directory exists

Long-form documentation that doesn't belong in code comments or AGENTS.md files. Architecture specs, paper notes, and debugging guides live here.

## Contents

| File/Dir | Purpose |
|----------|---------|
| `debug-training-loop.md` | Training loop debugging guide — read this before debugging training failures |
| `data-and-artifacts.md` | dload + wandb Artifacts workflow (datasets → R2, checkpoints → wandb), per-machine setup |
| `data-catalog.md` | Data inventory: DREGON recordings + telemetry tracks + in-flight windows, Michael's rig (FLY124/125, FLY103/108) calibration constants and history, derived-dataset variants (DN-LM, DREGON-LM V4, the nospeech twin), every `dload.lock` pin — moved out of `src/data_processing/AGENTS.md` 2026-09-07 |
| `refactor-data-pipelines.md` | Design of the one-dload-pipeline data layer (sources → derivations → streams) and § "Online-mix policy reference": every noise-source `kind`, `audio_pool` holdouts, the `generated` producer + `interp` mode, `gp`, `noise_augmentations`, SE task mode, `check_stream` |
| `dcunet-refactored.md` | Design notes for DCUNet/DCCRN refactoring (Paper 2) |
| `diffusion-buffer-paper.md` | Notes on the diffusion buffer paper |
| `diffusion-prompt.md` | Prompt used to implement the diffusion buffer model |
| `koopman-and-order-tracking-ideas.md` | Literature survey: Koopman operators + modal-synthesis for bidirectional audio↔RPS latent states; Vold–Kalman aeroacoustics literature and "VK in reverse" (blind IF estimation) — cross-references `vk-order-tracking-design.md`'s outer loop |
| `rps-tracking-architecture-candidates.md` | 2026-09-03 synthesis: the measured structure of drone ego-noise, what each model family does with it, the seven walls, the design requirements, and the candidate architectures for tracking variable frequencies from partially observed harmonics, with the day's probes |
| `single-rotor-bench-fit-design.md` | 2026-10-01 design of the `bench_v4` fit mode: the single-rotor bench model (OU shaft, per-order AM lag factor shared by mics, profile + per-(mic, order) deviation, pair EQ and rotor-off ambient as constants, wind) mapped onto the noise-model stack; changes by file, validation plan |
| `explainers/noise-model-v4.qmd` | 2026-10-02 final noise-model form (STE, paper-grade, cited): nv3r4 + two line families (aerodynamic / motor 3pn), one speed exponent per rotor per family, floor exponent b(f) linear in log f, per-order AM pedestal replacing the Wiener width, pair EQ + per-run scatter; bench fit (joint throttle ladder, long-window Whittle) vs flight fit (nv3r4 recipe, exponents pinned at the bench law, pedestal measured); evidence per decision; `explainers/order-decoherence.qmd` is the per-order phase-noise measurement it builds on |
| `explainers/md2-noise-identifiability.qmd` | MD2 short-window line-shape information versus amplitude/phase/shaft attribution; accepted-fit provenance and deterministic checks using production flight kernels. Companion `md2-noise-identifiability/build.py` regenerates figures and `evidence.json`; no refitting. |
| `explainers/md2-fit-renderer.qmd` | Live Fig. 6(a) MD2 waveform renderer: separate standby/cruise edits, per-order controls, absolute real/baseline/edited spectrograms and shared-gain audio. Render with Quarto, then run `md2-fit-renderer/server.py --port 8766`; localhost Python backend required. |
| `explainers/harmonic-noise-datasets.qmd` | Dataset browser: one listenable sample with a spectrogram per subcategory of every harmonic-noise dataset in dload (19 entries, ranged reads, nothing pulled whole), plus what the July F1 runs drew from each. Render with Quarto, then run `harmonic-noise-datasets/server.py --port 8767` (start command on the page). Companion `harmonic-noise-datasets/audit.py` regenerates `audit.json`, the source of the "July F1 runs" numbers. |
| `noise-generator-models.md` | Reference for `src/models/generative/` and the noise-generation task: class map, `PositionalHarmonicNoiseGen` (`amp_stats`, calibration gains, phases), `MicEQ`, `WindWakeChannel`, external per-drone codebook, geometry/`rel_pos`, channel policy, loss guidance — moved out of `src/models/AGENTS.md` + `src/tasks/noise-generation/AGENTS.md` 2026-09-07 |
| `slot-comb-v2-design.md` | ARCHIVED 2026-09-06 (implemented, trained, lost by 10x on every split; see `experiments/paper-regime-matrix.md` § "Slot-comb v2 test"). 2026-09-04 design: the slot-comb CRF (C1) with more learnable parameters and the same mechanism — an OFF state, a grid from 10 rev/s, a learned transition, a gap gather (multiple discriminator + comb-conditioned floor), a cross-order emission network, a pairwise rate prior, learned read/claim widths; each group contains the current setting at init; the ablation order |
| `tracking-performance.md` | `src/tracking` performance record: knobs, kernel paths, CPU/GPU tables, the peel, the `scripts/tracking_ref.py` guard |
| `se-baselines-model-set.md` | 2026-11-25 decided set of single-microphone neural speech-enhancement baselines (19 models), what is set aside or left out, and the check for non-drone machine-noise work; supersedes the architecture set of `se-baselines-plan.md` |
| `experiments/` | One doc per past experiment (motivation/results/conclusion); live PhD-bet detail cards under `experiments/bets/` — see `docs/experiments/AGENTS.md` |

## Removed components

- `src/fwh_rotor_sim` (FWH rotor acoustic simulator, BEMT + Farassat 1A) was removed on 2026-08-04 during the repo refactor, together with its plan doc (`fwh_rotor_acoustic_simulator_plan.md`), its notebook, and the `load-real-propeller-geometry` skill. The external repo <https://github.com/flyingleafe/auraflow> replaces it. The last in-repo version is available in the git history.

## Gotchas

- When debugging training issues, read `debug-training-loop.md` first, then the source in `src/training/`