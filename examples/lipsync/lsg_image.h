#pragma once

#include <cstdint>
#include <vector>

// Picture and audio routines of the lip-sync pipeline that run on the CPU.

namespace lsg {

    //   [ x' ]   [ c0 c1 c2 ] [ x ]
    //   [ y' ] = [ c3 c4 c5 ] [ y ]
    //                         [ 1 ]
    struct Affine {
        double c[6] = {1, 0, 0, 0, 1, 0};

        // The rotation, uniform scale and shift that best carry three points onto three others.
        static Affine similarity(const double from[6], const double to[6]);
        Affine inverse() const;
        void translate_output(double dx, double dy) {
            c[2] += dx;
            c[5] += dy;
        }
        void scale_output(double sx, double sy) {
            c[0] *= sx, c[1] *= sx, c[2] *= sx;
            c[3] *= sy, c[4] *= sy, c[5] *= sy;
        }
        double x(double px, double py) const { return px * c[0] + py * c[1] + c[2]; }
        double y(double px, double py) const { return px * c[3] + py * c[4] + c[5]; }
    };

    // dst read from src along dest_to_src, bilinear, three bytes a pixel. Without alpha a pixel that
    // falls outside src becomes grey (128). With alpha (one value in 0..256 per src pixel) the result
    // is blended into dst and pixels outside src are left alone. swap exchanges the first and third byte.
    void warp_rgb(const uint8_t* src, int src_w, int src_h, int src_stride, uint8_t* dst, int dst_w, int dst_h, int dst_stride, const Affine& dest_to_src, const int16_t* alpha, bool swap);

    // The log-mel picture of Whisper for samples at 16 kHz: 400-sample Hann windows every 160 samples,
    // filters (80 x 201). mel is (80, frames), row after row; floor_value is what silence maps to.
    void log_mel(const float* samples, int count, const float* filters, std::vector<float>& mel, int* frames, float* floor_value);

}  // namespace lsg
