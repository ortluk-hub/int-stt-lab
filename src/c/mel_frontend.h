/* The mel front-end that ships beside the model.
 *
 * The model consumes log-mels, not audio, so the extractor is part of the
 * deployment package.  This library holds no window formula, no mel scale and no
 * filter bank of its own: it reads the tables that `stt.frontend.save_tables`
 * writes, from the same constants the corpus pass uses, so the app cannot drift
 * from the graph it feeds.  What is here is only the arithmetic around those
 * tables -- framing, a real FFT, the mel matmul and the log.
 *
 * Table file layout (`frontend.bin`, little-endian):
 *
 *   8 bytes   magic "STTFE001"
 *   7 * int32 version, n_fft, win_samples, hop_samples, pad, n_mels, bins
 *   float32   log_floor
 *   float32   window[win_samples]
 *   float32   dft_cos[bins][win_samples]
 *   float32   dft_sin[bins][win_samples]
 *   float32   mel[n_mels][bins]
 *
 * The DFT basis is in the file because the exported graph uses it as a
 * convolution.  This library computes the same transform with an FFT and only
 * needs the window and the bank, but it validates the whole file, so a table set
 * built for a different geometry is refused rather than half-used.
 *
 * C99, no dependencies beyond libm.
 */

#ifndef STT_MEL_FRONTEND_H
#define STT_MEL_FRONTEND_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque: the caller allocates `stt_frontend_size()` bytes.  Keeping the layout
 * private means the struct can grow without recompiling the app. */
typedef struct stt_frontend stt_frontend_t;

/* Bytes a caller must provide for one front-end handle. */
size_t stt_frontend_size(void);

/* Load the tables at `path`.  Returns 0 on success, -1 on failure; on failure
 * `stt_frontend_error` explains what was wrong with the file. */
int stt_frontend_load(const char *path, stt_frontend_t *frontend);

/* Release the tables.  Safe to call on a zeroed or already-freed handle. */
void stt_frontend_free(stt_frontend_t *frontend);

/* Last error message for this handle, or "" if there is none. */
const char *stt_frontend_error(const stt_frontend_t *frontend);

/* PCM samples one `frames`-frame window consumes.  The graph is pinned to 5.0 s
 * (500 frames at a 10 ms hop = 160000 samples at 32 kHz). */
int stt_frontend_samples(const stt_frontend_t *frontend, int frames);

/* Frames an `n_samples` input would produce *before* trimming, i.e. what
 * `preprocess.log_mel` returns.  The deployment graph keeps `frames` of them.
 * Returns -1 for an invalid handle. */
int stt_frontend_frames(const stt_frontend_t *frontend, int n_samples);

/* PCM -> log-mel.
 *
 *   pcm        n_samples float32 samples at 32 kHz, mono
 *   n_samples  must equal `stt_frontend_samples(frontend, n_frames)`
 *   n_frames   frames to emit (500 for the deployment graph)
 *   logmel     n_frames * n_mels floats, row-major, filled on success
 *
 * The log floor is read from the table file, not passed in, so a caller cannot
 * run a different preprocessor than the graph it feeds.
 *
 * Returns 0 on success, -1 on error (wrong length, bad handle).  A wrong length
 * is refused rather than clamped: silently padding a short input would hand the
 * graph a window it was never trained on.
 */
int stt_frontend_run(const stt_frontend_t *frontend,
                     const float *pcm,
                     int n_samples,
                     int n_frames,
                     float *logmel);

#ifdef __cplusplus
}
#endif

#endif /* STT_MEL_FRONTEND_H */
