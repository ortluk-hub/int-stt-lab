# Local Training Pipeline Spec — Streaming Data, Integer NITI Trainer (C++), OpenVINO Teacher Pass

**Status:** Draft for team review (operator-directed; see "Team Mapping" for component owners)
**Date:** 2026-09-23
**Base state:** `rescue-20260923-105110` (17b8d98) — the durable post-recovery working tree
**Deployment target:** Snapdragon 888 Hexagon NPU via QNN (INT8, static shapes)
**Training hardware:** this laptop — CPU cores + Intel Iris Xe (OpenVINO for inference-class ops; ~20 GB free disk)

---

## 1. Purpose

Train the small CTC/NAR STT student **entirely in integer arithmetic** (NITI) on the laptop,
distilled from cached teacher soft targets, robust to noisy far-field audio, exported to the
Snapdragon 888. **No full training run happens until every component passes its validation gate.**

Key decisions locked in (operator-approved):
- **Streaming data** — Common Voice streams from Mozilla; the 90 GB archive is never materialized locally.
- **PyTorch is not the production runtime** — the trainer is C++ (oneDNN + custom kernels, hand-written
  backward), matching NITI's integer-only thesis and the QNN C++ deployment path. Python remains for
  data orchestration, prototyping, and the validation harnesses.
- **OpenVINO is inference-only** — it carries the teacher pass (and evaluation) on Iris Xe; the
  training loop (autograd) never touches it.
- **Teacher targets are NITI-native**: framewise log-posteriors clamped [-10, 0], stored as 4.4
  fixed-point int8 — the same convention as the piecewise-linear LSE approximation.

## 2. Base assets (already in repo)

| Asset | Role in this spec |
|---|---|
| `ctc_loss_implementation.py` | fp32 reference for the CTC forward/gradient tests (C3/C4 gates) |
| `niti_approximation_impl.py`, `piecewise_linear_lse_approximation.py` | reference implementations of the 40-segment LSE; ported to C++ kernels |
| `validate_niti_approximation*.py`, `validate_niti_approximation_scale1_8.py` | become forward+backward gradient tests (extend: KL-of-KL at 4.4 fixed point, loss-weight warmup) |
| `integration_interface_spec.json` | the LSE kernel interface contract (inputs, scales, 40 segments, 4.4 format) |
| `niti_architecture_research.md` | block-scaling scheme, shift/round pseudocode — the kernel semantics reference |
| `phase1/niti/` (389 files), `src/niti/`, `src/train/` | existing prototype/training code to port or wrap |
| `checkpoints/*` | prior training arms (blank-cap, blank-suppression, ablations) — baselines for comparison |

## 3. Component plan with staged validation gates

Components are built and validated **in order**; the full training run (C7) waits for all gates.

### C1 — Streaming data pipeline (owner: Ada research → Nemo design → Rex impl)
- Stream Common Voice English from Mozilla (`datasets` streaming or WebDataset shards); never
  materialize the archive.
- Multi-condition augmentation (spec §noise): MUSAN noise, RIR convolution, SpecAugment,
  speed 0.9–1.1, volume, codec simulation — applied per-sample in the stream.
- Feature extraction: log-mel 80 bins on CPU workers.
- **Feature cache**: capped at **6 GB** (laptop has 20 GB free; leave room for teacher targets,
  checkpoints, and the OS). Cache a curated core subset; stream the tail per epoch.
- **Gate C1:** decode correctness (spectrogram spot-audit), throughput >= 1.5x training consumption,
  deterministic seed replay, disk usage within budget, resume-after-interrupt works.

### C2 — Teacher pass (owner: Nemo design, Rex impl)
- OpenVINO on Iris Xe: Whisper-large-v3 (primary quality) and/or Parakeet-CTC-XL (framewise teacher,
  natural pairing with the CTC student) — exported via optimum/OpenVINO.
- One-time pass over the corpus; framewise log-posteriors quantized to 4.4 fixed-point int8
  (clamped [-10, 0], the LSE kernel's input domain), cached as NITI-format tensors.
- Runs on augmented audio — robustness transfers through the cached targets.
- **Gate C2:** teacher WER on a held-out set within published tolerance for the model;
  throughput >= 2x real-time on the iGPU; cache size within budget; quantization-vs-fp32
  soft-target parity report (extend the repo's validate harnesses).

### C3 — Integer NITI kernels (owner: Rex impl, Nemo design; Morgan reviews methodology)
- C++ (oneDNN + custom kernels): int8 GEMM (s8s8->s32) with per-layer block rescale,
  effective-bitwidth + shift/round, stochastic rounding, piecewise-linear LSE (40 segments,
  4.4 fixed point), CTC forward/backward — **hand-written backward for each op**.
- Backward validation: gradient checks against the repo's fp32 Python references
  (`ctc_loss_implementation.py` + validate harnesses); the piecewise-LSE derivative (piecewise
  slope per segment) tested at all 40 segment boundaries.
- **Gate C3:** forward parity vs Python reference at scale 1/8 (existing harness extended);
  backward gradient-check max-rel-error below tolerance; oneDNN GEMM throughput measured
  (target: fast enough that data streaming, not compute, is the bottleneck).

### C4 — Distillation loss in integer arithmetic (owner: Nemo + Rex)
- Combined loss: integer CTC (repo's implementation) + integer KL distillation against cached
  teacher targets — both computed via the piecewise-LSE kernel.
- Loss-weight warmup: CTC-only first, distillation term ramped in, so block-exponent scales
  stabilize before the KL term shifts dynamic-range statistics.
- **Gate C4:** loss parity vs an fp32 reference implementation on synthetic data; convergence
  smoke test (loss decreases stably over a small run); block-scale statistics stay in range.

### C5 — QAT + QNN export (owner: Nemo + Rex)
- Fake-quant during final training epochs; export ONNX; convert via QNN tools.
- **Gate C5:** exported model runs in the QNN simulator with WER within tolerance of the
  integer student; static-shape constraints validated (fixed windows, batch 1).

### C6 — Scaled-down end-to-end run (owner: Nemo orchestrates)
- 10-20% corpus subset, all components live, full pipeline (stream -> teacher targets cached ->
  integer training -> QAT -> export).
- **Gate C6:** WER trajectory improves monotonically; block scales stable; no divergence;
  wall-clock measured (informs the full-run estimate).

### C7 — Full training run
- Only after C1-C6 gates pass. Multi-day continuous run with checkpoint-resume; laptop sleeps
  handled by resume-from-optimizer-state.

## 4. Disk & time budget (laptop: 20 GB free)

| Stage | Disk | Wall-clock |
|---|---|---|
| C1 feature cache (capped core subset) | ~6 GB | build: hours |
| C2 teacher targets (4.4 int8) | ~5-15 GB (corpus-length dependent) | pass: hours-to-a-day on iGPU |
| C3-C5 checkpoints + metrics | ~2-4 GB | dev-time |
| Headroom for OS/logs | remainder | - |

Streaming ingestion means no 90 GB copy; feature cache is capped, not exhaustive. If disk
pressure appears, the cache drops to the curated core subset and the tail streams per epoch.

## 5. Team mapping (per AGENTS.md workflow)

| Component | Ada (research) | Nemo (design/supervise) | Rex (implement) | Morgan (review) |
|---|---|---|---|---|
| C1 data recipe | augmentation research (MUSAN/RIR ratios, codec sim) | pipeline design | loader + augment impl | methodology |
| C2 teacher pass | model choice evidence (Whisper vs Parakeet framewise) | OpenVINO integration design | export + cache impl | gate results |
| C3 integer kernels | — (repo research is the base) | kernel semantics + backward design | C++ impl + gradient tests | numerical-methodology review |
| C4 distillation loss | soft-target quantization validation (extend scale1/8 harness) | loss design + warmup schedule | integer KL impl | loss-parity review |
| C5 QAT/QNN export | QNN constraint research | export design | impl + simulator runs | review |
| C6/C7 | — | orchestration + gate adjudication | run support | results review |

Who's-ball discipline applies per component (handoff_status.md). This spec is the operator's
direction; the team's first task on pickup is to review it (Morgan) and turn gaps into Ada
research items before implementation starts.

## 6. Risks & open questions

1. **Piecewise-LSE gradient kinks** (40 segments) — backward behavior at boundaries; C3 gate
   covers it, Ada to survey prior art if convergence wobbles.
2. **Soft-target quantization at 4.4 fixed point** — resolution of dark knowledge; C2 gate
   quantifies vs fp32 targets; fallback is int16 targets (2x cache size).
3. **Block-scale stabilization under the added KL term** — warmup schedule in C4; monitor
   per-layer scale drift.
4. **Laptop thermals over multi-day runs** — checkpoint-resume is mandatory; staged runs sized
   so no single gate depends on an uninterrupted week.
5. **IPEX XPU for the student loop** — optional acceleration; C6 measures whether it pays.
   OpenVINO (C2) and oneDNN (C3) already carry the heavy parts; the student loop on CPU is
   the fallback that must work regardless.
6. **Corpus subset choice for C6** — Ada: which 10-20% slice best represents the noise
   conditions of the final deployment (far-field, your mic).

## 7. Success criteria for the staged plan

1. Every component gate C1-C6 passes before any full training run starts.
2. C3 gradient parity against the fp32 reference prototypes (repo's validation harnesses).
3. C2 teacher cache lands in NITI 4.4 format without an fp32 file ever being written to disk
   during training (fp32 teacher inference is fine in-process; the cache is integer).
4. The first full run is boring: no divergence, stable block scales, WER trending down,
   resumable across laptop sleeps.