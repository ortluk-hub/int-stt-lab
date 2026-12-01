# Handoff Status

**Last updated:** 2026-12-01

## Repository state

Stale. Last commit `84c6743` on 2026-09-02; the machine the team worked on was lost.
`src/` was never populated — all code currently sits loose at the repository root.

## Direction change (2026-12-01)

- **Dropped:** native integer-only *training* (NITI and similar frameworks). NITI
  requires NVIDIA tensor cores, and int8 training has no CPU kernel ecosystem. It
  was adopted to avoid needing a GPU, which it does not achieve — integer
  arithmetic is cheaper for CPU *inference*, not for training.
- **Adopted:** ordinary fp32 training on CPU with quantization-aware training
  (QAT), shipping integer weights. Post-training quantization (PTQ) explicitly
  rejected: the quality loss is real and QAT is the remedy.
- **Deployment target unchanged:** Snapdragon 888 (SM8350) HTP via QAIRT/QNN,
  integer 8- or 16-bit, verified on-device with no silent CPU fallback.

## Retired

The "Who's ball" editing-permission rule has been removed from `AGENTS.md`. It
predates the shared task board and blocked all work while the repo was dormant.

## Open questions

- **Domain:** dictation (Common Voice as-is) vs. assistant commands (filtered
  Common Voice and/or mixed command data). Common Voice is read scripted
  sentences, which is a poor match for assistant-style utterances.
- **Training machine:** still uncharacterised. CPU model, core count, RAM and
  ISA features (AMX / AVX512-BF16) determine the viable model budget.
