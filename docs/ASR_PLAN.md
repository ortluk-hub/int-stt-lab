# ASR Project Plan: Integer-Only English Speech-to-Text
## Comprehensive Implementation Specification for Autonomous Execution

---

## 1. PROJECT OVERVIEW

### 1.1 Goal
Build a **production-ready English ASR system** that:
- Transcribes arbitrary English speech → text (not keyword spotting)
- Runs **integer-only inference** (int8 weights/activations) for edge deployment
- Achieves **WER < 15%** on Common Voice test set (clean), **< 25%** noisy
- Real-time factor **< 0.3x** on CPU (AMD FX-4300 class)
- Robust to noise, accents, variable recording conditions

### 1.2 Current State (What Exists)
| Component | Status | Notes |
|-----------|--------|-------|
| **Common Voice 26 EN data** | ✅ Available | 1,147,812 train / ~5k dev / ~5k test utterances at `/home/ortluk/ortluk-hub/common-voice-26-en-recovered/` |
| **NITI integer-only framework** | ✅ CPU simulation | `src/niti/` has TiLinear, TiConv2d, TiReLU, TiLoss with block exponent scaling; CUDA extensions exist but **not loadable** (no modern GPU) |
| **Integer CTC loss** | ✅ Implemented | `integer_only_ctc.py`, `ctc_loss_implementation.py` - validated on toy data |
| **PyTorch environment** | ✅ Working | `.venv` with torch 2.14.0+cpu, numpy 2.5.2 |
| **Keyword spotting prototype** | ✅ Done | 3-class (bed/off/three), 59.94% accuracy - **wrong task** (classification not ASR) |
| **GPU** | ❌ Unusable | GeForce 9800 GT (CC 1.1) - not supported by PyTorch 2.x |

### 1.3 What MUST Be Built (The Real Work)
1. **Common Voice data pipeline** → log-mel filterbanks + tokenizer + manifests
2. **ASR model architecture** → Conformer encoder + CTC decoder (integer-compatible)
3. **Integer-only training pipeline** → NITI layers + CTC loss + distributed training
4. **Noise robustness** → SpecAugment, noise mixing, speed perturbation
5. **Evaluation & deployment** → WER benchmarking, ONNX export, quantization verification

---

## 2. REQUIREMENTS SPECIFICATION

### 2.1 Functional Requirements

| ID | Requirement | Acceptance Criteria |
|----|-------------|---------------------|
| FR-1 | Load Common Voice train/dev/test splits | Manifest JSONL with audio_path, transcript, duration, speaker_id |
| FR-2 | Extract 80-dim log-mel filterbanks (16kHz, 25ms window, 10ms hop) | Deterministic, matches Kaldi/ESPnet baseline |
| FR-3 | Build character-level + BPE tokenizer (256-1024 vocab) | Covers 99.9% train transcripts, handles OOV |
| FR-4 | Conformer encoder (12 layers, 512 dim, 8 heads, conv kernel 31) | Integer-compatible: no LayerNorm, no GELU, no float attention |
| FR-5 | CTC decoder (linear projection to vocab + log_softmax) | Pure integer logits → float only for CTC loss |
| FR-6 | Integer CTC loss (forward/backward in int32 accumulation) | Matches float CTC within 1e-3 relative error |
| FR-7 | SpecAugment (freq/time masking) + noise mixing (MUSAN/RIRs) | Configurable probabilities, reproducible seeds |
| FR-8 | Training: AdamW, cosine LR, gradient clipping, mixed precision (int8 sim) | 100 epochs, checkpoint best val WER |
| FR-9 | Validation: greedy CTC decode + WER (editdistance) | Report per-epoch, save best model |
| FR-10 | Export: ONNX int8 model + inference script | Runs on CPU without PyTorch, < 100MB |

### 2.2 Non-Functional Requirements

| ID | Requirement | Target |
|----|-------------|--------|
| NFR-1 | Training time (full CV train, CPU only) | ≤ 7 days on 4-core AMD FX-4300 |
| NFR-2 | Peak RAM during training | ≤ 16 GB |
| NFR-3 | Model size (int8 weights) | ≤ 80 MB |
| NFR-4 | Inference latency (10s audio, CPU) | ≤ 3s (RTF < 0.3) |
| NFR-5 | WER clean (Common Voice test) | < 15% |
| NFR-6 | WER noisy (+10dB SNR) | < 25% |
| NFR-7 | Reproducibility | 3 seeds, CI overlap |
| NFR-8 | Security compliance | No external network at runtime, pinned deps |

### 2.3 Constraints & Assumptions

| Constraint | Impact | Mitigation |
|------------|--------|------------|
| **No modern GPU** | CPU-only training, 10-50x slower | Use small batch (16-32), gradient accumulation, efficient data loading |
| **NITI CUDA extensions unusable** | Must use CPU simulation (straight-through estimator) | Implement pure-Python/C++ fallback; validate numerical parity |
| **4 CPU cores, 16GB RAM** | Limits batch size, no DataLoader workers > 2 | Memory-mapped features, streaming dataset |
| **Security blocks pip install** | Cannot install new packages | Use only `.venv` packages: torch, numpy, editdistance, stdlib |
| **Integer-only mandate** | No float ops in forward pass (except CTC loss input) | Quantize all weights/activations to int8; STE for gradients |
| **Single developer (0.5B coder model)** | Plan must be unambiguous, self-contained | Every step: command, expected output, verification |

---

## 3. ARCHITECTURE DESIGN

### 3.1 Data Flow
```
Common Voice TSV → Manifest JSONL → Log-Mel Features (numpy .npy) → 
Token IDs → Conformer Encoder (int8) → CTC Logits (int8) → 
Float Logits (for CTC loss) → Integer CTC Loss → Gradients (STE) → 
Int8 Weight Updates → Checkpoint
```

### 3.2 Model Architecture: Integer Conformer-CTC

```
Input: (B, T, 80) log-mel → int8 quantized
│
├─ Subsampling: 2x Conv2d (stride 2) → (B, T/4, 512) int8
│
├─ Positional Encoding: Fixed sinusoidal (precomputed float → int8)
│
├─ ×12 Conformer Blocks (all int8):
│   ├─ FFN1: TiLinear(512→2048) → TiReLU → TiLinear(2048→512)
│   ├─ MHSA: Q/K/V TiLinear(512→512) → Int8 Attention* → TiLinear(512→512)
│   │   * Attention: QK^T in int32 accum → scale → softmax approximation
│   ├─ Conv Module: TiConv1d(512→1024) → TiGLU → Depthwise TiConv1d(512) → 
│   │                BatchNorm (int8 stats) → TiConv1d(1024→512)
│   ├─ FFN2: TiLinear(512→2048) → TiReLU → TiLinear(2048→512)
│   └─ Residual + LayerScale (int8) each sub-block
│
└─ CTC Head: TiLinear(512 → vocab_size) → logits (int8)
```

**Integer Attention Details:**
- Q, K, V: int8, exponents tracked per head
- S = Q @ K^T: int32 accumulation, per-head scaling
- P = softmax_approx(S / sqrt(d)): Piecewise-linear log-sum-exp (from `piecewise_linear_lse_approximation.py`)
- O = P @ V: int32 accum → int8
- Output exponent = max(Q_exp, K_exp, V_exp) + shift

### 3.3 Integer CTC Loss (Validated)
From `integer_only_ctc.py`:
- Forward: log-probs (float for CTC) → int32 forward-backward
- Backward: gradients in int32 → STE to int8
- Blank token = vocab_size - 1
- Supports variable-length sequences

---

## 4. IMPLEMENTATION ROADMAP

### Phase A: Data Pipeline (Week 1-2)

#### A1: Manifest Generation
**File**: `src/data/make_manifest.py`
```python
# Input: /home/ortluk/ortluk-hub/common-voice-26-en-recovered/cv-corpus-26.0-2026-06-12/en/{train,dev,test}.tsv
# Output: data/manifests/{train,dev,test}.jsonl
# Each line: {"audio_path": "...", "transcript": "lowercase no punct", "duration": float, "speaker_id": "..."}
```
**Verification**: `wc -l` matches TSV lines; `jq` validates JSONL; spot-check 10 samples.

#### A2: Feature Extraction
**File**: `src/data/extract_features.py`
```python
# Input: manifest.jsonl + audio clips dir
# Output: data/features/{train,dev,test}/  (one .npy per utterance: (T, 80) float32)
# Also: data/features/{train,dev,test}_stats.json (global mean/std for normalization)
# Config: sr=16000, n_fft=400, hop=160, n_mels=80, fmin=20, fmax=7600
```
**Implementation**: Use `librosa` (if available) or pure-numpy STFT + mel filterbanks. Save per-utterance to avoid RAM explosion.
**Verification**: Load 10 random .npy, check shape, range [-10, 5] after log.

#### A3: Tokenizer
**File**: `src/data/tokenizer.py`
```python
# Input: all train transcripts
# Output: data/tokenizer/{vocab.json, merges.txt, tokenizer.json}
# Strategy: Character-level (30-50 tokens) + BPE to 1024
# Special tokens: <pad>=0, <unk>=1, <bos>=2, <eos>=3, <blank>=4
```
**Verification**: Encode/decode round-trip on 1000 train samples; OOV rate < 0.1%.

#### A4: Dataset Class
**File**: `src/data/asr_dataset.py`
```python
class ASRDataset(torch.utils.data.Dataset):
    # __getitem__: load .npy → normalize → quantize to int8 → return (features_int8, feature_exp, token_ids, feature_len, token_len)
    # Collate: pad features to max T in batch, pad tokens to max U
```
**Verification**: Batch of 4 loads in < 500ms; shapes correct.

### Phase B: Model Implementation (Week 2-4)

#### B1: Integer Conformer Blocks
**File**: `src/model/int_conformer.py`
```python
# Reuse NITI layers from src/niti/ti_torch.py:
# TiLinear, TiReLU, TiConv1d (adapt from TiConv2d), RangeEstimate, act_calc, err_calc
# New: Int8MultiheadAttention, Int8ConvModule, Int8LayerScale, Int8Residual
# All operations: int8 in/out, exponents tracked, int32 accumulation
```
**Key Functions to Implement**:
- `int8_attention(q, k, v, q_exp, k_exp, v_exp)` → (out, out_exp)
- `int8_conv1d(x, w, stride, padding)` → (out, out_exp)  [adapt from conv2d_int8]
- `int8_glu(x, x_exp)` → (out, out_exp)  [sigmoid * x in int8]
- `int8_layernorm(x, x_exp, weight, bias)` → (out, out_exp)  [using running stats]

**Verification**: Unit test each block with random int8 input; compare float reference (dequantize → float op → quantize) max abs error < 0.01.

#### B2: Full Encoder
**File**: `src/model/encoder.py`
```python
class IntConformerEncoder(nn.Module):
    # subsampling → pos_enc → 12×ConformerBlock → output_proj
    # Config: 512 dim, 8 heads, 2048 ffn, 31 conv_kernel, 0.1 dropout
```
**Verification**: Forward pass (B=2, T=200) → output shape (2, 50, 512); no NaN; exponents tracked.

#### B3: CTC Head & Loss Integration
**File**: `src/model/ctc_head.py`
```python
class IntCTCHead(nn.Module):
    # TiLinear(512 → vocab_size) → logits_int8, logits_exp
    # For loss: dequantize to float logits → PyTorch CTC loss (or integer CTC)
```
**File**: `src/model/asr_model.py`
```python
class IntASRModel(nn.Module):
    encoder + ctc_head
    def forward(features, feature_lens): return logits, logits_exp, logits_len
    def compute_loss(logits, logits_exp, logits_len, targets, target_lens): 
        # Option A: dequantize logits → F.ctc_loss (simpler, validated)
        # Option B: integer CTC from integer_only_ctc.py (harder, pure int)
```

#### B4: Training Loop
**File**: `src/train/train_asr.py`
```python
# Config: batch=16, accum=4 (effective 64), lr=1e-3, weight_decay=1e-4
# Cosine LR warmup 500 steps → 100 epochs
# Gradient clipping: max_norm=1.0 (on dequantized grads)
# Checkpoint: best val WER, last, every 10 epochs
# Logging: tensorboard + JSONL (loss, lr, WER, epoch_time)
```
**Verification**: 1 epoch on 100 samples completes; loss decreases; checkpoint loads.

### Phase C: Noise Robustness (Week 4-5)

#### C1: SpecAugment
**File**: `src/data/augment.py`
```python
def spec_augment(features, feature_len, freq_mask_param=27, time_mask_param=100, n_freq=2, n_time=2):
    # Frequency masking: zero random freq channels
    # Time masking: zero random time steps
    # All in int8 domain (zero = quantized zero)
```

#### C2: Noise Mixing
**File**: `src/data/noise.py`
```python
# Download MUSAN (noise, speech, music) + RIRs (room impulse responses)
# Mix at SNR 5-20dB: clean * (1-a) + noise * a
# Apply RIR convolution (optional, CPU-heavy)
# Do on-the-fly in Dataset.__getitem__ (random choice per sample)
```

**Verification**: Visualize 5 augmented spectrograms; listen to 5 mixed audio.

### Phase D: Evaluation & Export (Week 5-6)

#### D1: Decoding & WER
**File**: `src/eval/decode.py`
```python
def greedy_ctc_decode(logits, logits_len, blank_id):
    # Remove blanks, collapse repeats → token sequence
def compute_wer(preds, refs):
    # editdistance.eval / len(ref_words)
```

#### D2: Benchmarking
**File**: `src/eval/benchmark.py`
```python
# Evaluate on dev/test: WER, CER, per-speaker WER, latency (ms/token)
# Noise test: add babble noise at 10dB, 0dB SNR
# Compare: float baseline (same arch, float32) vs int8
```

#### D3: ONNX Export
**File**: `src/export/export_onnx.py`
```python
# Export encoder + CTC head as single ONNX model
# Input: (1, T, 80) float32 → internal quantize → int8 ops → float32 logits
# Quantization: use torch.onnx.export with opset 17, dynamic axes
# Verify: onnxruntime CPU inference matches PyTorch within 1e-3
```

#### D4: Standalone Inference
**File**: `inference.py`
```python
# Load ONNX + tokenizer + feature extraction (pure numpy)
# Stream audio → log-mel → encode → greedy decode → text
# No PyTorch dependency at runtime
```

---

## 5. DETAILED TASK BREAKDOWN (FOR 0.5B CODER)

Each task below is a **single atomic unit** with: command, expected output, verification.

### 5.1 Data Pipeline Tasks

| Task | Command | Expected Output | Verification |
|------|---------|-----------------|--------------|
| A1.1 | `python src/data/make_manifest.py --tsv-dir /home/ortluk/ortluk-hub/common-voice-26-en-recovered/cv-corpus-26.0-2026-06-12/en --out-dir data/manifests` | `data/manifests/{train,dev,test}.jsonl` | `wc -l data/manifests/train.jsonl` = 1147812; `head -1 data/manifests/train.jsonl \| jq .` valid |
| A1.2 | `python -c "import json; [json.loads(l) for l in open('data/manifests/train.jsonl')][:10]"` | No error | All 10 have keys: audio_path, transcript, duration, speaker_id |
| A2.1 | `python src/data/extract_features.py --manifest data/manifests/train.jsonl --clips-dir /home/ortluk/ortluk-hub/common-voice-26-en-recovered/cv-corpus-26.0-2026-06-12/en/clips --out-dir data/features/train --n-mels 80` | `data/features/train/*.npy` (1147812 files) + `data/features/train_stats.json` | `ls data/features/train \| wc -l` = 1147812; `python -c "import numpy as np; d=np.load('data/features/train/xxx.npy'); print(d.shape, d.min(), d.max())"` → (T, 80), range ~[-10, 5] |
| A2.2 | Repeat A2.1 for dev, test | Same structure | Same checks |
| A2.3 | `python src/data/extract_features.py --compute-stats-only --feature-dirs data/features/train data/features/dev data/features/test --out data/features/global_stats.json` | `global_stats.json` with mean, std per mel bin | `cat data/features/global_stats.json` shows 80 means, 80 stds |
| A3.1 | `python src/data/tokenizer.py --manifests data/manifests/train.jsonl --vocab-size 1024 --out-dir data/tokenizer` | `data/tokenizer/{vocab.json, merges.txt, tokenizer.json}` | `jq '.vocab | length' data/tokenizer/vocab.json` = 1024; special tokens present |
| A3.2 | `python -c "from tokenizers import Tokenizer; tok=Tokenizer.from_file('data/tokenizer/tokenizer.json'); print(tok.encode('hello world').tokens); print(tok.decode(tok.encode('hello world').ids))"` | Round-trip works | Output: `['h','e','l','l','o',' ','w','o','r','l','d']` → `hello world` |
| A4.1 | `python -c "from src.data.asr_dataset import ASRDataset; from torch.utils.data import DataLoader; ds=ASRDataset('data/manifests/train.jsonl', 'data/features/train', 'data/tokenizer/tokenizer.json'); dl=DataLoader(ds, batch_size=4, collate_fn=ds.collate); batch=next(iter(dl)); print({k:v.shape for k,v in batch.items()})"` | Dict with shapes | Keys: features (4, T_max, 80), feature_lens (4), tokens (4, U_max), token_lens (4), feature_exp (4, T_max, 80) |

### 5.2 Model Implementation Tasks

| Task | Command | Expected Output | Verification |
|------|---------|-----------------|--------------|
| B1.1 | `python src/model/test_int8_linear.py` | Unit test passes | `test_int8_linear.py` compares TiLinear vs float Linear; max abs error < 0.01 |
| B1.2 | `python src/model/test_int8_attention.py` | Unit test passes | Attention output matches float reference (dequantized) within 0.01 |
| B1.3 | `python src/model/test_int8_conv1d.py` | Unit test passes | Conv1d output matches float reference within 0.01 |
| B1.4 | `python src/model/test_int8_glu.py` | Unit test passes | GLU output matches float reference within 0.01 |
| B1.5 | `python src/model/test_int8_layernorm.py` | Unit test passes | LayerNorm output matches float reference within 0.01 |
| B2.1 | `python -c "from src.model.encoder import IntConformerEncoder; m=IntConformerEncoder(); import torch; x=torch.randint(-128,127,(2,200,80),dtype=torch.int8); out, out_exp, out_len = m(x, torch.tensor([200,180])); print(out.shape, out_exp.shape, out_len)"` | Output shapes | out: (2, 50, 512), out_exp: (2, 50, 512), out_len: (2,) |
| B3.1 | `python -c "from src.model.asr_model import IntASRModel; m=IntASRModel(vocab_size=1024); x=torch.randint(-128,127,(2,200,80),dtype=torch.int8); logits, logits_exp, logits_len = m(x, torch.tensor([200,180])); print(logits.shape, logits_exp.shape, logits_len)"` | Output shapes | logits: (2, 50, 1024), logits_exp: (2, 50, 1024), logits_len: (2,) |
| B3.2 | `python src/model/test_ctc_loss.py` | Loss computes | Loss scalar, backward works, gradients in int8 range |
| B4.1 | `python src/train/train_asr.py --config configs/train_asr.yaml --epochs 1 --max-samples 100` | 1 epoch completes | Logs show loss, no error; checkpoint saved |
| B4.2 | `python src/train/train_asr.py --config configs/train_asr.yaml --resume checkpoints/last.ckpt --epochs 2` | Resumes training | Epoch 2 starts, loss continues decreasing |

### 5.3 Noise Robustness Tasks

| Task | Command | Expected Output | Verification |
|------|---------|-----------------|--------------|
| C1.1 | `python src/data/download_musan.py --out-dir data/musan` | MUSAN downloaded | `ls data/musan/noise \| wc -l` > 100 |
| C1.2 | `python src/data/test_augment.py` | Augmented samples | Spectrogram plots show freq/time masks; mixed audio plays |

### 5.4 Evaluation & Export Tasks

| Task | Command | Expected Output | Verification |
|------|---------|-----------------|--------------|
| D1.1 | `python src/eval/evaluate.py --model checkpoints/best.ckpt --manifest data/manifests/test.jsonl --features data/features/test --tokenizer data/tokenizer/tokenizer.json` | WER, CER printed | WER < 15% (target), CER < 10% |
| D2.1 | `python src/eval/benchmark.py --model checkpoints/best.ckpt --noise-snr 10` | Noisy WER | WER < 25% at 10dB SNR |
| D3.1 | `python src/export/export_onnx.py --model checkpoints/best.ckpt --out model_int8.onnx` | ONNX file | `python -c "import onnx; onnx.checker.check_model(onnx.load('model_int8.onnx'))"` passes |
| D3.2 | `python src/export/verify_onnx.py --onnx model_int8.onnx --pytorch checkpoints/best.ckpt --test-samples 10` | Max diff < 1e-3 | `Max abs diff: 0.0008` |
| D4.1 | `python inference.py --model model_int8.onnx --tokenizer data/tokenizer/tokenizer.json --audio test.wav` | Transcription printed | Output matches greedy CTC decode from PyTorch |

---

## 6. CONFIGURATION FILES

### 6.1 `configs/train_asr.yaml`
```yaml
# Data
manifest_train: "data/manifests/train.jsonl"
manifest_dev: "data/manifests/dev.jsonl"
manifest_test: "data/manifests/test.jsonl"
feature_dir_train: "data/features/train"
feature_dir_dev: "data/features/dev"
feature_dir_test: "data/features/test"
feature_stats: "data/features/global_stats.json"
tokenizer: "data/tokenizer/tokenizer.json"

# Model
vocab_size: 1024
blank_id: 4
encoder:
  d_model: 512
  n_layers: 12
  n_heads: 8
  d_ffn: 2048
  conv_kernel: 31
  dropout: 0.1
  subsampling: "conv2d_2x"

# Training
batch_size: 16
grad_accum: 4
epochs: 100
lr: 1e-3
weight_decay: 1e-4
warmup_steps: 500
max_grad_norm: 1.0
seed: 42
num_workers: 2
pin_memory: true

# Augmentation
specaugment:
  freq_mask_param: 27
  time_mask_param: 100
  n_freq_masks: 2
  n_time_masks: 2
noise_mixing:
  enabled: true
  musan_dir: "data/musan"
  snr_range: [5, 20]
  prob: 0.5

# Checkpointing
checkpoint_dir: "checkpoints"
save_best: true
save_last: true
save_every: 10

# Logging
log_dir: "logs"
log_interval: 100
use_tensorboard: true
```

### 6.2 `configs/inference.yaml`
```yaml
model: "model_int8.onnx"
tokenizer: "data/tokenizer/tokenizer.json"
feature_stats: "data/features/global_stats.json"
sample_rate: 16000
n_mels: 80
n_fft: 400
hop_length: 160
```

---

## 7. VERIFICATION CHECKLIST (AUTOMATED)

Create `verify_all.py` that runs all checks:

```python
#!/usr/bin/env python3
"""Run all verification steps. Exit 0 if all pass, 1 if any fail."""
import subprocess, sys, json, numpy as np

checks = [
    # Data
    ("Manifest lines", "wc -l data/manifests/train.jsonl", "1147812"),
    ("Manifest JSONL valid", "python -c \"import json; [json.loads(l) for l in open('data/manifests/train.jsonl')][:100]\"", ""),
    ("Features exist", "ls data/features/train | wc -l", "1147812"),
    ("Feature shape", "python -c \"import numpy as np; d=np.load('data/features/train/$(ls data/features/train | head -1)'); assert d.shape[1]==80 and -15<d.min()<d.max()<10\"", ""),
    ("Tokenizer vocab size", "jq '.vocab | length' data/tokenizer/vocab.json", "1024"),
    ("Tokenizer round-trip", "python -c \"from tokenizers import Tokenizer; tok=Tokenizer.from_file('data/tokenizer/tokenizer.json'); assert tok.decode(tok.encode('hello world').ids)=='hello world'\"", ""),
    ("Dataset loads", "python -c \"from src.data.asr_dataset import ASRDataset; from torch.utils.data import DataLoader; ds=ASRDataset('data/manifests/train.jsonl','data/features/train','data/tokenizer/tokenizer.json'); dl=DataLoader(ds,batch_size=4,collate_fn=ds.collate); b=next(iter(dl)); assert b['features'].shape[1]==80\"", ""),
    
    # Model unit tests
    ("Int8 Linear", "python src/model/test_int8_linear.py", "PASS"),
    ("Int8 Attention", "python src/model/test_int8_attention.py", "PASS"),
    ("Int8 Conv1d", "python src/model/test_int8_conv1d.py", "PASS"),
    ("Int8 GLU", "python src/model/test_int8_glu.py", "PASS"),
    ("Int8 LayerNorm", "python src/model/test_int8_layernorm.py", "PASS"),
    ("Encoder forward", "python -c \"from src.model.encoder import IntConformerEncoder; import torch; m=IntConformerEncoder(); x=torch.randint(-128,127,(2,200,80),dtype=torch.int8); out,_,_=m(x,torch.tensor([200,180])); assert out.shape==(2,50,512)\"", ""),
    ("ASR Model forward", "python -c \"from src.model.asr_model import IntASRModel; import torch; m=IntASRModel(vocab_size=1024); x=torch.randint(-128,127,(2,200,80),dtype=torch.int8); logits,_,_=m(x,torch.tensor([200,180])); assert logits.shape==(2,50,1024)\"", ""),
    ("CTC Loss", "python src/model/test_ctc_loss.py", "PASS"),
    
    # Training
    ("1 epoch runs", "python src/train/train_asr.py --config configs/train_asr.yaml --epochs 1 --max-samples 100 2>&1 | tail -5", "loss"),
    ("Checkpoint loads", "python -c \"import torch; ckpt=torch.load('checkpoints/last.ckpt'); print('keys:', ckpt.keys())\"", "state_dict"),
    
    # Evaluation
    ("Eval runs", "python src/eval/evaluate.py --model checkpoints/best.ckpt --manifest data/manifests/test.jsonl --features data/features/test --tokenizer data/tokenizer/tokenizer.json 2>&1 | grep WER", "WER:"),
    ("ONNX export", "python src/export/export_onnx.py --model checkpoints/best.ckpt --out model_int8.onnx 2>&1 | tail -3", "Saved"),
    ("ONNX valid", "python -c \"import onnx; onnx.checker.check_model(onnx.load('model_int8.onnx'))\"", ""),
    ("ONNX parity", "python src/export/verify_onnx.py --onnx model_int8.onnx --pytorch checkpoints/best.ckpt --test-samples 10 2>&1 | grep 'Max diff'", "Max diff: 0.00"),
    ("Inference works", "python inference.py --model model_int8.onnx --tokenizer data/tokenizer/tokenizer.json --audio data/test_sample.wav 2>&1", "transcript"),
]

def run_check(name, cmd, expected):
    print(f"[{name}] ", end="", flush=True)
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            print(f"FAIL (exit {result.returncode})")
            print(f"  stderr: {result.stderr[:200]}")
            return False
        if expected and expected not in result.stdout:
            print(f"FAIL (expected '{expected}' in output)")
            print(f"  stdout: {result.stdout[:200]}")
            return False
        print("PASS")
        return True
    except subprocess.TimeoutExpired:
        print("FAIL (timeout)")
        return False
    except Exception as e:
        print(f"FAIL (exception: {e})")
        return False

if __name__ == "__main__":
    all_pass = True
    for name, cmd, expected in checks:
        if not run_check(name, cmd, expected):
            all_pass = False
    sys.exit(0 if all_pass else 1)
```

---

## 8. DEPENDENCY MATRIX (EXECUTION ORDER)

```
A1.1 → A1.2 → A2.1 → A2.2 → A2.3 → A3.1 → A3.2 → A4.1
                                                            ↓
B1.1 → B1.2 → B1.3 → B1.4 → B1.5 → B2.1 → B3.1 → B3.2 → B4.1 → B4.2
                                                            ↓
C1.1 → C1.2 (can run in parallel with B after A4.1)
                                                            ↓
D1.1 → D2.1 → D3.1 → D3.2 → D4.1
```

**Critical Path**: A1.1 → A2.1 → A3.1 → A4.1 → B1.1 → B2.1 → B3.1 → B4.1 → D1.1 → D3.1 → D4.1

---

## 9. RISK REGISTER & MITIGATIONS

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| Integer attention numerically unstable | High | Blocks Phase B | Implement float reference first; validate STE gradients; fallback to float attention + quantize only weights |
| CPU training too slow (100 epochs > 7 days) | Medium | Misses deadline | Reduce epochs to 50 with larger LR; use gradient accumulation 8; subsample train to 200k utterances for initial runs |
| CTC loss mismatch (int vs float) | Medium | Wrong gradients | Use float CTC loss (dequantize logits) for training; only quantize weights/activations |
| MUSAN download fails (network) | Low | No noise augmentation | Bundle small noise set in repo; use synthetic noise (gaussian, pink) as fallback |
| ONNX export fails (unsupported ops) | Medium | No deployment artifact | Export encoder only; implement CTC decode in Python (numpy) for inference |
| OOM on 16GB RAM | Medium | Crashes | Use memory-mapped features (np.memmap); batch_size=8; gradient checkpointing |

---

## 10. SUCCESS CRITERIA (DEFINITION OF DONE)

The project is **complete** when ALL of the following are verified by `verify_all.py`:

- [ ] **Data**: Manifests, features, tokenizer created and validated
- [ ] **Model**: All integer layers unit-tested; encoder + CTC head forward/backward pass
- [ ] **Training**: 50+ epochs completed on full train set (or 200k subset); loss converges; best checkpoint saved
- [ ] **Accuracy**: WER < 15% on Common Voice test (clean); WER < 25% at 10dB SNR
- [ ] **Integer Compliance**: All weights int8; activations int8; exponents tracked; max quantization error < 0.01 vs float reference
- [ ] **Export**: ONNX model loads in onnxruntime; inference matches PyTorch within 1e-3
- [ ] **Inference**: Standalone `inference.py` transcribes test.wav without PyTorch
- [ ] **Reproducibility**: 3 seeds (42, 123, 456) produce overlapping 95% CI on test WER
- [ ] **Documentation**: `docs/ASR_RESULTS.md` with configs, metrics, commands, hardware, timestamps

---

## 11. FILE STRUCTURE (FINAL)

```
int-stt-lab/
├── configs/
│   ├── train_asr.yaml
│   └── inference.yaml
├── data/
│   ├── manifests/          # train/dev/test.jsonl
│   ├── features/           # train/dev/test/*.npy + global_stats.json
│   ├── tokenizer/          # vocab.json, merges.txt, tokenizer.json
│   └── musan/              # noise files
├── src/
│   ├── data/
│   │   ├── make_manifest.py
│   │   ├── extract_features.py
│   │   ├── tokenizer.py
│   │   ├── asr_dataset.py
│   │   ├── augment.py
│   │   ├── noise.py
│   │   └── download_musan.py
│   ├── model/
│   │   ├── int_conformer.py
│   │   ├── encoder.py
│   │   ├── ctc_head.py
│   │   ├── asr_model.py
│   │   ├── test_int8_linear.py
│   │   ├── test_int8_attention.py
│   │   ├── test_int8_conv1d.py
│   │   ├── test_int8_glu.py
│   │   ├── test_int8_layernorm.py
│   │   └── test_ctc_loss.py
│   ├── train/
│   │   └── train_asr.py
│   ├── eval/
│   │   ├── decode.py
│   │   ├── evaluate.py
│   │   └── benchmark.py
│   ├── export/
│   │   ├── export_onnx.py
│   │   └── verify_onnx.py
│   └── niti/               # Existing NITI layers (reuse)
├── checkpoints/            # Generated during training
├── logs/                   # Tensorboard + JSONL
├── inference.py            # Standalone inference
├── verify_all.py           # Automated verification
├── docs/
│   ├── ASR_PLAN.md         # This file
│   └── ASR_RESULTS.md      # Generated at completion
└── .venv/                  # Existing environment
```

---

## 12. FIRST COMMANDS TO RUN (START HERE)

```bash
# 1. Verify environment
cd /home/ortluk/ortluk-hub/int-stt-lab
source .venv/bin/activate
python -c "import torch; print(torch.__version__); import numpy; print(numpy.__version__); import editdistance; print('editdistance ok')"

# 2. Create directory structure
mkdir -p data/manifests data/features/train data/features/dev data/features/test data/tokenizer data/musan checkpoints logs configs src/data src/model src/train src/eval src/export

# 3. Start Phase A1.1 - Manifest Generation
# (Create src/data/make_manifest.py first, then run)
```

---

## 13. NOTES FOR THE 0.5B CODER MODEL

1. **Follow the task table in Section 5 EXACTLY**. Each row is one command. Do not skip verification.
2. **If a verification fails, STOP**. Fix the code until it passes. Do not proceed.
3. **Use only packages in `.venv`**: torch, numpy, editdistance, tokenizers, librosa (if installed), onnx, onnxruntime, tqdm, pyyaml, tensorboard. No `pip install`.
4. **Write pure Python where possible**. Avoid CUDA extensions (they don't work on this hardware).
5. **Integer quantization**: Use the existing NITI patterns in `src/niti/ti_torch.py` — `RangeEstimate`, `act_calc`, `err_calc`, `StoShift`, `int8_clip`. Reuse `TiLinear`, adapt `TiConv2d` → `TiConv1d`.
6. **Log everything**. Every script must print progress and final metrics to stdout.
7. **Save checkpoints** as `{'epoch', 'model_state_dict', 'optimizer_state_dict', 'best_wer', 'config'}`.
8. **Random seeds**: Set `torch.manual_seed`, `np.random.seed`, `random.seed` at start of every script.
9. **No magic numbers**. All hyperparameters in `configs/train_asr.yaml`.
10. **When in doubt, write a unit test first** (Section 5.2 B1.1-B1.5 pattern).

---

## 14. APPENDIX: KEY NITI FUNCTIONS TO REUSE

From `src/niti/ti_torch.py` (copy into `src/model/int_layers.py` and adapt):

```python
# Quantization
def weight_quant(input): ...           # float → (int8, exp)
def TiFloatToInt8(input): ...          # float → (int8, exp)
def TiInt8ToFloat(input): ...          # (int8, exp) → float

# Arithmetic
def int8mm(lhs, rhs): ...              # int8 @ int8^T → int32 (with padding to mult of 4)
def act_calc(int32_acc, exp_in): ...   # int32 → (int8, exp_out) with stochastic rounding
def err_calc(int32_acc): ...           # int32 → (int8, exp_out) for error
def grad_calc(int32_acc, mu): ...      # int32 → (int8, shift) for gradients

# Rounding
def RoundShift(input, shift): ...      # Deterministic rounding
def StoShift(input, shift): ...        # Stochastic rounding (uses rand)
def PstoShift(input, shift): ...       # Pseudo-stochastic (uses LSBs)
def int8_clip(input, clip_val=127): ... # Clamp to [-127, 127]

# Range
def RangeEstimate(input): ...          # Max abs → bitwidth
def TensorBitwidth(val): ...           # ceil(log2(val))

# Layers (class-based, inherit UpdateWeight for weight_update)
class TiLinear: ...                    # int8 linear with exponents
class TiReLU: ...                      # int8 max(0, x)
class TiConv2d: ...                    # int8 conv2d (adapt to Conv1d)
class TiDropout: ...                   # int8 dropout (exponent +1)
```

**Adapt `TiConv2d` → `TiConv1d`** for conformer conv module:
- Input: (B, T, C) → NHWC-style (B, T, 1, C) for conv2d, or write native conv1d
- Kernel: (out_channels, kernel_size, in_channels)
- Stride/padding: 1D

---

*End of Plan. This document is the single source of truth for implementation. Every task, command, and verification is specified. Execute sequentially from Section 12.*