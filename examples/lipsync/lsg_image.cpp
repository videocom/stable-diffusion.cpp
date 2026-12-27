#include "lsg_image.h"

#include <algorithm>
#include <cmath>

namespace lsg {

    namespace {

        void centre_points(double p[6], double* cx, double* cy, double* scale, double* theta) {
            *cx        = (p[0] + p[2] + p[4]) / 3;
            *cy        = (p[1] + p[3] + p[5]) / 3;
            double sum = 0;
            for (int i = 0; i < 3; ++i) {
                p[2 * i] -= *cx;
                p[2 * i + 1] -= *cy;
                sum += p[2 * i] * p[2 * i] + p[2 * i + 1] * p[2 * i + 1];
            }
            *scale = std::sqrt(sum / 6);
            // the direction from the third point to the middle of the first two
            *theta = std::atan2((p[1] + p[3]) * 0.5 - p[5], (p[0] + p[2]) * 0.5 - p[4]);
        }

    }  // namespace

    Affine Affine::similarity(const double from[6], const double to[6]) {
        double f[6], t[6];
        std::copy(from, from + 6, f);
        std::copy(to, to + 6, t);
        double fcx, fcy, fs, fa, tcx, tcy, ts, ta;
        centre_points(f, &fcx, &fcy, &fs, &fa);
        centre_points(t, &tcx, &tcy, &ts, &ta);
        const double turn = ta - fa, scale = ts / fs;
        Affine m;
        m.c[0] = std::cos(turn) * scale;
        m.c[1] = std::sin(-turn) * scale;
        m.c[2] = 0;
        m.c[3] = -m.c[1];
        m.c[4] = m.c[0];
        m.c[5] = 0;
        m.translate_output(tcx - m.x(fcx, fcy), tcy - m.y(fcx, fcy));
        return m;
    }

    Affine Affine::inverse() const {
        const double det = c[0] * c[4] - c[1] * c[3];
        Affine inv;
        if (det == 0) {
            return inv;
        }
        const double d = 1.0 / det;
        inv.c[0]       = c[4] * d;
        inv.c[1]       = -c[1] * d;
        inv.c[3]       = -c[3] * d;
        inv.c[4]       = c[0] * d;
        inv.c[2]       = -(inv.c[0] * c[2] + inv.c[1] * c[5]);
        inv.c[5]       = -(inv.c[3] * c[2] + inv.c[4] * c[5]);
        return inv;
    }

    void warp_rgb(const uint8_t* src, int src_w, int src_h, int src_stride, uint8_t* dst, int dst_w, int dst_h, int dst_stride, const Affine& m, const int16_t* alpha_map, bool swap) {
        const int r_at = swap ? 2 : 0, b_at = swap ? 0 : 2;
        for (int y = 0; y < dst_h; ++y) {
            double sx    = m.x(0.5, y + 0.5) - 0.4999999;
            double sy    = m.y(0.5, y + 0.5) - 0.4999999;
            uint8_t* out = dst + (size_t)y * dst_stride;
            for (int x = 0; x < dst_w; ++x, out += 3, sx += m.c[0], sy += m.c[3]) {
                const int syi = (int)sy, sxi = (int)sx;
                if (sx < 0.0 || sxi > src_w - 2 || sy < 0.0 || syi > src_h - 2) {
                    if (!alpha_map) {
                        out[0] = out[1] = out[2] = 128;
                    }
                    continue;
                }
                int alpha = 256;
                if (alpha_map) {
                    alpha = alpha_map[syi * src_w + sxi];
                    if (alpha <= 10) {
                        continue;
                    }
                }
                const uint8_t* s0 = src + (size_t)syi * src_stride + (size_t)sxi * 3;
                const uint8_t* s1 = s0 + src_stride;
                const int fx      = (int)((sx - sxi) * 256);
                const int fy      = (int)((sy - syi) * 256);
                int v[3];
                for (int ch = 0; ch < 3; ++ch) {
                    const int top = (s0[ch] << 8) + (s0[3 + ch] - s0[ch]) * fx;
                    const int bot = (s1[ch] << 8) + (s1[3 + ch] - s1[ch]) * fx;
                    v[ch]         = ((top << 8) + (bot - top) * fy + 32768) >> 16;
                }
                if (alpha_map && alpha < 250) {
                    out[r_at] = (uint8_t)(out[r_at] + (((v[0] - out[r_at]) * alpha) >> 8));
                    out[1]    = (uint8_t)(out[1] + (((v[1] - out[1]) * alpha) >> 8));
                    out[b_at] = (uint8_t)(out[b_at] + (((v[2] - out[b_at]) * alpha) >> 8));
                } else {
                    out[r_at] = (uint8_t)v[0];
                    out[1]    = (uint8_t)v[1];
                    out[b_at] = (uint8_t)v[2];
                }
            }
        }
    }

    namespace {

        // A 400-point transform of real input: halved down to 25 points, which are summed directly.
        struct Fft {
            static const int kSize = 400;
            float cos_t[kSize], sin_t[kSize];
            std::vector<float> work;

            Fft() : work(8 * kSize) {
                for (int i = 0; i < kSize; ++i) {
                    const double a = 2.0 * 3.14159265358979323846 * i / kSize;
                    cos_t[i]       = (float)std::cos(a);
                    sin_t[i]       = (float)std::sin(a);
                }
            }

            void run(const float* in, int n, float* out, float* scratch) {
                const int step = kSize / n;
                if (n & 1) {
                    for (int k = 0; k < n; ++k) {
                        float re = 0, im = 0;
                        for (int i = 0; i < n; ++i) {
                            const int at = (k * i % n) * step;
                            re += in[i] * cos_t[at];
                            im -= in[i] * sin_t[at];
                        }
                        out[2 * k]     = re;
                        out[2 * k + 1] = im;
                    }
                    return;
                }
                const int half = n / 2;
                float* even    = scratch;
                float* odd     = scratch + half;
                float* fe      = scratch + n;
                float* fo      = scratch + 2 * n;
                for (int i = 0; i < half; ++i) {
                    even[i] = in[2 * i];
                    odd[i]  = in[2 * i + 1];
                }
                run(even, half, fe, scratch + 3 * n);
                run(odd, half, fo, scratch + 3 * n);
                for (int k = 0; k < half; ++k) {
                    const float c = cos_t[k * step], s = sin_t[k * step];
                    const float re          = fo[2 * k] * c + fo[2 * k + 1] * s;
                    const float im          = fo[2 * k + 1] * c - fo[2 * k] * s;
                    out[2 * k]              = fe[2 * k] + re;
                    out[2 * k + 1]          = fe[2 * k + 1] + im;
                    out[2 * (k + half)]     = fe[2 * k] - re;
                    out[2 * (k + half) + 1] = fe[2 * k + 1] - im;
                }
            }
        };

    }  // namespace

    void log_mel(const float* samples, int count, const float* filters, std::vector<float>& mel, int* frames, float* floor_value) {
        const int n_fft = Fft::kSize, hop = 160, bins = n_fft / 2 + 1, mels = 80;
        const int total = 1 + count / hop;
        Fft fft;
        float window[Fft::kSize];
        for (int i = 0; i < n_fft; ++i) {
            window[i] = 0.5f * (1.0f - std::cos((float)i * 2.0f * 3.14159265358979f / n_fft));
        }
        mel.assign((size_t)mels * total, 0.0f);
        std::vector<float> frame(n_fft), spectrum(2 * n_fft), power(bins);
        float highest = -1e30f;
        for (int t = 0; t < total; ++t) {
            const int start = t * hop - n_fft / 2;
            for (int i = 0; i < n_fft; ++i) {
                const int at = start + i;
                frame[i]     = at >= 0 && at < count ? samples[at] * window[i] : 0.0f;
            }
            fft.run(frame.data(), n_fft, spectrum.data(), fft.work.data());
            for (int b = 0; b < bins; ++b) {
                power[b] = spectrum[2 * b] * spectrum[2 * b] + spectrum[2 * b + 1] * spectrum[2 * b + 1];
            }
            for (int f = 0; f < mels; ++f) {
                const float* row = filters + (size_t)f * bins;
                float sum        = 0;
                for (int b = 0; b < bins; ++b) {
                    sum += power[b] * row[b];
                }
                const float v              = std::log10(std::max(sum, 1e-10f));
                mel[(size_t)f * total + t] = v;
                highest                    = std::max(highest, v);
            }
        }
        const float low = highest - 8.0f;
        for (float& v : mel) {
            v = (std::max(v, low) + 4.0f) / 4.0f;
        }
        *frames      = total;
        *floor_value = (low + 4.0f) / 4.0f;
    }

}  // namespace lsg
