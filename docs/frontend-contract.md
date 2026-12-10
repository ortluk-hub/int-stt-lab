# The front-end ships with the model

## The constraint

The model takes a `[frames, n_mels]` log-mel window, not audio. The graph exported
for the HTP starts at `features` and ends at `logits`. So the program that turns
32 kHz PCM into that window is part of the model, and an artifact without it is
incomplete: the app would have to hold its own copy of the arithmetic, and a
train/deploy mismatch in one constant surfaces only as unexplained WER.

The requirement is therefore: **one definition of the front-end, packaged with the
model, used identically by the corpus pass, the exported graph and the app.**

## Packaging is about the contract, not the NPU

The front-end does not have to run on the NPU. It ships with the model because
that is the only way to control the input contract: the package names the sample
rate, the window, the mel bank and the log floor, and the app cannot invent its
own. Where the arithmetic runs is a separate question:

* on the CPU, as a sidecar call (`src/c/mel_frontend.c`);
* on the CPU, inside the graph, if the converter places those nodes there;
* on the NPU, if the converter accepts and places them there.

All three are valid. None of them changes the log-mel numbers, and that is what
the tests check. So "packaged with" must not be read as "must be on the NPU", and
a converter report that puts `Pad`, `Conv`(DFT), `Conv`(mel), `Clip` and `Log` on
the CPU with only the encoder on HTP is a pass, not a fallback. What would be a
failure is the front-end running somewhere else with different numbers.

The graph states this too: `stt_frontend` metadata carries
`"frontend_placement": "unspecified"`. The contract is the tables, not the
placement.

## The one definition

`src/stt/frontend.py` reads every constant from `src/stt/preprocess.py` — the same
module the corpus pass runs. Nothing in it restates a number.

| Constant | Value |
| --- | --- |
| sample rate | 32 000 Hz (48 kHz input is band-limited, then decimated) |
| window | symmetric Hann, 25 ms = 800 samples |
| hop | 10 ms = 320 samples |
| transform | 1024-point real DFT, 513 non-negative bins |
| mel | 40 HTK triangles, 20 Hz floor, no area normalisation |
| padding | reflect, 400 samples at each end |
| floor before the log | 1e-10 |
| output | first 500 of the 501 frames; one frame per hop |

Derived tables — Hann window, windowed cosine and sine DFT bases, mel bank — are
computed once in that module and used three ways.

## The three executions, and how they are checked

1. **Corpus pass (`preprocess.log_mel`, numpy).** Cached ahead of training for
   speed: 3 320 windows/s from the cache against ~77 windows/s if the mel ran per
   epoch. The cached numbers are the ones the model trains on.
2. **The exported graph (`export.export_deploy_onnx`).** `MelFrontEnd` is prepended
   to the model, so one artifact takes `pcm [1, 160000]` and returns
   `logits [1, 125, 40]`. The DFT is a fixed `Conv1d` (windowed cos/sin bases as
   output channels), the mel bank a 1×1 conv, then `log(clamp(x, 1e-10))`. These
   operators are buffers called with `F.conv1d`, never `nn.Conv1d` modules, so
   `stt.qat` cannot wrap them: an int8 transform would quantise amplitudes before
   the log and throw away the small bins that carry quiet speech. The front-end
   stays float; the encoder and head stay QDQ.
3. **The C sidecar (`src/c/mel_frontend.c`).** Loads `frontend.bin` and holds no
   window formula, mel scale or filter bank of its own — a real FFT plus the mel
   matmul around the loaded tables. This is what the app links if the app runs the
   extractor rather than the graph.

Measured agreement on 5.0 s of swept tone plus noise (`test_frontend.py`,
`test_frontend_c.py`, `test_export_frontend.py`):

| Comparison | Max │Δ│ | Tolerance |
| --- | --- | --- |
| numpy cache vs graph front-end (log domain) | < 1e-3 | 1e-3 |
| C sidecar vs numpy cache (log domain) | 2.9e-6 | 1e-3 |
| C sidecar vs graph front-end (log domain) | 8.5e-6 | 1e-3 |
| ONNX Runtime logits vs torch logits | 2.4e-7 | 1e-3 |

## Packaging

`frontend.save_tables(directory, n_mels)` writes:

* `frontend.bin` — magic `STTFE001`, seven little-endian int32
  (version, n_fft, win, hop, pad, n_mels, bins), the float32 log floor, then
  `window[win]`, `dft_cos[bins, win]`, `dft_sin[bins, win]`, `mel[n_mels, bins]`.
* `frontend.json` — the same constants for humans and for build steps, plus the
  SHA-256 of the binary.

Ship both beside `model_qdq.onnx`, `quantization_overrides.json` and `qparams.json`.
The graph also carries the contract in its own metadata (`stt_frontend`), and
`export.assert_frontend_tables` checks that its DFT and mel initialisers are the
tables `frontend.py` produces. A stale table file, a mismatched mel count or a
different version is a load error, not a silent difference.

## Still unverified

* `qairt-converter` is not available in this workspace. The graph needs
  `Pad`(reflect), `Clip`, `Log`, a `Conv` with an 800-tap kernel and a `Split` in
  front of the quantised encoder. Nothing here proves the converter accepts them.
  A CPU placement for that part is acceptable (see above); the open question is
  acceptance, not placement.
* The device never resamples: it is handed 32 kHz PCM. 48 kHz capture must be
  band-limited and decimated by the same kernel `preprocess.resample` uses, and
  that part is not covered by these tests.
* Cost on the SM8350 is unmeasured. The graph's fixed DFT conv is about 0.4 G MAC
  per 5 s window; the C sidecar does 501 point-1024 FFTs.
