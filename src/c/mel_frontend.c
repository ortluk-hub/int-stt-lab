/* See mel_frontend.h.  C99, libm only. */

#include "mel_frontend.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STT_FE_MAGIC "STTFE001"
#define STT_FE_MAGIC_LEN 8
#define STT_FE_HEADER_INTS 7
#define STT_FE_VERSION 1
#define STT_FE_ERROR_LEN 256

struct stt_frontend {
    int version;
    int n_fft;
    int win;
    int hop;
    int pad;
    int n_mels;
    int bins;
    float log_floor; /* from the table file: training's own floor */
    float *window;   /* [win] */
    float *mel;    /* [n_mels][bins] */
    char error[STT_FE_ERROR_LEN];
};

size_t stt_frontend_size(void) { return sizeof(struct stt_frontend); }

static void set_error(struct stt_frontend *frontend, const char *message) {
    if (frontend == NULL) {
        return;
    }
    snprintf(frontend->error, STT_FE_ERROR_LEN, "%s", message);
}

const char *stt_frontend_error(const stt_frontend_t *frontend) {
    if (frontend == NULL) {
        return "no front-end handle";
    }
    return frontend->error;
}

void stt_frontend_free(stt_frontend_t *frontend) {
    if (frontend == NULL) {
        return;
    }
    free(frontend->window);
    free(frontend->mel);
    frontend->window = NULL;
    frontend->mel = NULL;
    frontend->n_mels = 0;
    frontend->bins = 0;
}

/* Read `count` floats, refusing a file that ends early. */
static int read_floats(FILE *handle, float *out, size_t count) {
    if (count == 0) {
        return 1;
    }
    return fread(out, sizeof(float), count, handle) == count;
}

static int skip_bytes(FILE *handle, long count) {
    return fseek(handle, count, SEEK_CUR) == 0;
}

int stt_frontend_load(const char *path, stt_frontend_t *frontend) {
    if (frontend == NULL) {
        return -1;
    }
    memset(frontend, 0, sizeof(*frontend));
    frontend->error[0] = '\0';
    if (path == NULL) {
        set_error(frontend, "no table path");
        return -1;
    }

    FILE *handle = fopen(path, "rb");
    if (handle == NULL) {
        set_error(frontend, "cannot open the front-end table file");
        return -1;
    }

    char magic[STT_FE_MAGIC_LEN];
    int dims[STT_FE_HEADER_INTS];
    if (fread(magic, 1, STT_FE_MAGIC_LEN, handle) != STT_FE_MAGIC_LEN ||
        memcmp(magic, STT_FE_MAGIC, STT_FE_MAGIC_LEN) != 0) {
        set_error(frontend, "not a front-end table file (bad magic)");
        fclose(handle);
        return -1;
    }
    if (fread(dims, sizeof(int), STT_FE_HEADER_INTS, handle) != STT_FE_HEADER_INTS) {
        set_error(frontend, "truncated table header");
        fclose(handle);
        return -1;
    }

    frontend->version = dims[0];
    frontend->n_fft = dims[1];
    frontend->win = dims[2];
    frontend->hop = dims[3];
    frontend->pad = dims[4];
    frontend->n_mels = dims[5];
    frontend->bins = dims[6];

    /* The floor is part of the table, not an argument: a caller that passed a
     * different floor would be running a different preprocessor. */
    if (fread(&frontend->log_floor, sizeof(float), 1, handle) != 1) {
        set_error(frontend, "truncated table header: no log floor");
        fclose(handle);
        return -1;
    }
    if (!(frontend->log_floor > 0.0f)) {
        set_error(frontend, "table declares an invalid log floor");
        fclose(handle);
        return -1;
    }

    if (frontend->version != STT_FE_VERSION) {
        set_error(frontend, "front-end table version does not match the library");
        fclose(handle);
        return -1;
    }
    /* The geometry the FFT below assumes.  A table built for anything else would
     * load and then quietly produce a different spectrogram. */
    if (frontend->n_fft < 2 || (frontend->n_fft & (frontend->n_fft - 1)) != 0 ||
        frontend->win < 1 || frontend->hop < 1 || frontend->n_mels < 1 ||
        frontend->bins != frontend->n_fft / 2 + 1 ||
        frontend->pad != frontend->win / 2 ||
        frontend->win > frontend->n_fft) {
        set_error(frontend, "front-end table geometry is not a supported FFT front-end");
        fclose(handle);
        return -1;
    }

    frontend->window = (float *)malloc(sizeof(float) * (size_t)frontend->win);
    frontend->mel = (float *)malloc(sizeof(float) * (size_t)frontend->n_mels * (size_t)frontend->bins);
    if (frontend->window == NULL || frontend->mel == NULL) {
        set_error(frontend, "out of memory loading the front-end tables");
        stt_frontend_free(frontend);
        fclose(handle);
        return -1;
    }

    if (!read_floats(handle, frontend->window, (size_t)frontend->win)) {
        set_error(frontend, "truncated table: unfinished window");
        stt_frontend_free(frontend);
        fclose(handle);
        return -1;
    }
    /* The graph consumes the DFT basis as a convolution; this path uses an FFT.
     * Skip it, but a file that ends before it is still a broken file. */
    if (!skip_bytes(handle, 2L * (long)frontend->bins * (long)frontend->win * (long)sizeof(float))) {
        set_error(frontend, "truncated table: unfinished DFT basis");
        stt_frontend_free(frontend);
        fclose(handle);
        return -1;
    }
    if (!read_floats(handle, frontend->mel, (size_t)frontend->n_mels * (size_t)frontend->bins)) {
        set_error(frontend, "truncated table: unfinished mel bank");
        stt_frontend_free(frontend);
        fclose(handle);
        return -1;
    }
    fclose(handle);
    return 0;
}

int stt_frontend_samples(const stt_frontend_t *frontend, int frames) {
    if (frontend == NULL || frontend->hop < 1 || frames < 1) {
        return -1;
    }
    return frames * frontend->hop;
}

int stt_frontend_frames(const stt_frontend_t *frontend, int n_samples) {
    if (frontend == NULL || frontend->hop < 1 || n_samples < 1) {
        return -1;
    }
    return n_samples / frontend->hop + 1;
}

/* Iterative radix-2 Cooley-Tukey, in place, double precision throughout.
 *
 * numpy's rfft runs in float64, so staying in double here keeps the C path
 * within rounding of the cache instead of adding a second source of error. */
static void fft_radix2(double *re, double *im, int n) {
    int i;
    int j = 0;
    for (i = 1; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            double tr = re[i];
            double ti = im[i];
            re[i] = re[j];
            im[i] = im[j];
            re[j] = tr;
            im[j] = ti;
        }
    }

    for (int size = 2; size <= n; size <<= 1) {
        const double angle = -2.0 * 3.14159265358979323846 / (double)size;
        const double step_re = cos(angle);
        const double step_im = sin(angle);
        for (int start = 0; start < n; start += size) {
            double w_re = 1.0;
            double w_im = 0.0;
            for (int k = 0; k < size / 2; k++) {
                const int a = start + k;
                const int b = a + size / 2;
                const double t_re = re[b] * w_re - im[b] * w_im;
                const double t_im = re[b] * w_im + im[b] * w_re;
                re[b] = re[a] - t_re;
                im[b] = im[a] - t_im;
                re[a] += t_re;
                im[a] += t_im;
                const double next_re = w_re * step_re - w_im * step_im;
                w_im = w_re * step_im + w_im * step_re;
                w_re = next_re;
            }
        }
    }
}

/* Index `i` in [-pad, n_samples + pad) mapped onto [0, n_samples) by reflection,
 * exactly as np.pad(..., mode="reflect") maps it.  The caller guarantees
 * pad < n_samples, so one reflection is always enough. */
static int reflect(int i, int n_samples) {
    if (i < 0) {
        return -i;
    }
    if (i >= n_samples) {
        return 2 * n_samples - 2 - i;
    }
    return i;
}

int stt_frontend_run(const stt_frontend_t *frontend,
                     const float *pcm,
                     int n_samples,
                     int n_frames,
                     float *logmel) {
    if (frontend == NULL || frontend->window == NULL || frontend->mel == NULL) {
        return -1;
    }
    if (pcm == NULL || logmel == NULL) {
        return -1;
    }
    if (n_frames < 1) {
        return -1;
    }
    const int expected = stt_frontend_samples(frontend, n_frames);
    if (n_samples != expected) {
        /* Refused, not clamped: a padded or truncated window is audio this graph
         * was never compiled for, and a silent accept would look like model error. */
        return -1;
    }
    if (frontend->pad >= n_samples) {
        return -1;
    }

    const int n_fft = frontend->n_fft;
    double *re = (double *)calloc((size_t)n_fft, sizeof(double));
    double *im = (double *)calloc((size_t)n_fft, sizeof(double));
    if (re == NULL || im == NULL) {
        free(re);
        free(im);
        return -1;
    }

    for (int frame = 0; frame < n_frames; frame++) {
        const int origin = frame * frontend->hop - frontend->pad;
        for (int n = 0; n < n_fft; n++) {
            re[n] = 0.0;
            im[n] = 0.0;
        }
        for (int n = 0; n < frontend->win; n++) {
            re[n] = (double)pcm[reflect(origin + n, n_samples)] * (double)frontend->window[n];
        }

        fft_radix2(re, im, n_fft);

        for (int m = 0; m < frontend->n_mels; m++) {
            const float *filters = frontend->mel + (size_t)m * (size_t)frontend->bins;
            double energy = 0.0;
            for (int k = 0; k < frontend->bins; k++) {
                energy += (re[k] * re[k] + im[k] * im[k]) * (double)filters[k];
            }
            logmel[(size_t)frame * (size_t)frontend->n_mels + (size_t)m] =
                (float)log(energy > (double)frontend->log_floor ? energy
                                                                : (double)frontend->log_floor);
        }
    }

    free(re);
    free(im);
    return 0;
}
