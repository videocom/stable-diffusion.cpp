#include "lsg_fixer.h"

#include "lsg_ops.h"

#include <cmath>
#include <cstdio>
#include <sstream>

namespace lsg {

    namespace {

        struct Params {
            float scale8 = 0, none8 = 0, sigma8 = 0, scale4 = 0, none4 = 0, sigma4 = 0;
            float cells_first = 0, window_cells = 12, offset_blur = 0, detail_sigma = 0, gate_lo = 0, gate_hi = 1;
            float input_offset = 0.5f;
        };

        bool read_params(const std::string& text, Params& p) {
            std::map<std::string, float*> slots = {
                {"scale8", &p.scale8}, {"none8", &p.none8}, {"sigma8", &p.sigma8}, {"scale4", &p.scale4}, {"none4", &p.none4}, {"sigma4", &p.sigma4}, {"cells_first", &p.cells_first}, {"window_cells", &p.window_cells}, {"offset_blur", &p.offset_blur}, {"detail_sigma", &p.detail_sigma}, {"gate_lo", &p.gate_lo}, {"gate_hi", &p.gate_hi}, {"input_offset", &p.input_offset}};
            std::istringstream lines(text);
            std::string key;
            float value;
            int found = 0;
            while (lines >> key >> value) {
                auto it = slots.find(key);
                if (it != slots.end()) {
                    *it->second = value;
                    ++found;
                }
            }
            return found == (int)slots.size();
        }

        // The query and key rectangles of the 1/4 match, (y0, x0, h, w) in window pixels: those of the
        // 448x320 window at this window's scale, grown outward to multiples of 4.
        void fit_rect(const int full[4], double scale, int out[4]) {
            const int ya = (int)std::floor(full[0] * scale / 4.0) * 4;
            const int xa = (int)std::floor(full[1] * scale / 4.0) * 4;
            const int yb = (int)std::ceil((full[0] + full[2]) * scale / 4.0) * 4;
            const int xb = (int)std::ceil((full[1] + full[3]) * scale / 4.0) * 4;
            out[0]       = ya;
            out[1]       = xa;
            out[2]       = yb - ya;
            out[3]       = xb - xa;
        }

        float prior_spread(float sigma, double scale, bool cells_first) {
            const double s = cells_first ? std::max((double)sigma, 1.0) * scale : std::max(sigma * scale, 1.0);
            return (float)(2.0 * s * s);
        }

        struct Builder {
            ggml_context* ctx;
            const Weights& w;
            const Device& dev;

            // the convolution, then its bias, skip (or null) and a ReLU if asked
            ggml_tensor* conv(const std::string& name, ggml_tensor* x, int stride = 1, ggml_tensor* skip = nullptr, bool relu = false) {
                ggml_tensor* k = w.get(name + ".weight");
                const int pad  = (int)k->ne[0] / 2;
                ggml_tensor* y = ggml_conv_2d_direct(ctx, k, x, stride, stride, pad, pad, 1, 1);
                return bias_act(ctx, dev, y, w.get(name + ".bias"), skip, relu);
            }

            ggml_tensor* conv_relu(const std::string& name, ggml_tensor* x, int stride = 1) {
                return conv(name, x, stride, nullptr, true);
            }

            ggml_tensor* depthwise(const std::string& name, ggml_tensor* x) {
                ggml_tensor* k = w.get(name + ".weight");
                const int pad  = (int)k->ne[0] / 2;
                ggml_tensor* y = ggml_conv_2d_dw_direct(ctx, k, x, 1, 1, pad, pad, 1, 1);
                return bias_act(ctx, dev, y, w.get(name + ".bias"), nullptr, false);
            }

            ggml_tensor* up(const std::string& name, ggml_tensor* x, ggml_tensor* skip) {
                x = conv_relu(name + ".reduce.conv", ggml_upscale(ctx, x, 2, GGML_SCALE_MODE_NEAREST));
                return conv_relu(name + ".merge.conv", ggml_concat(ctx, x, skip, 2));
            }

            // moved: the reference's features brought over, with the confidence as its last channel
            ggml_tensor* merge(const std::string& name, ggml_tensor* x, ggml_tensor* moved) {
                ggml_tensor* y = conv_relu(name + ".conv1", ggml_concat(ctx, x, moved, 2));
                return conv(name + ".conv2", y, 1, x);
            }

            ggml_tensor* crop(ggml_tensor* t, int x0, int y0, int width, int height) {
                ggml_tensor* v = ggml_view_4d(ctx, t, width, height, t->ne[2], t->ne[3], t->nb[1], t->nb[2], t->nb[3],
                                              (size_t)x0 * t->nb[0] + (size_t)y0 * t->nb[1]);
                return ggml_cont(ctx, v);
            }

            ggml_tensor* channels(ggml_tensor* t, int first, int count) {
                const size_t plane = (size_t)t->ne[0] * t->ne[1] * t->nb[0];
                return ggml_view_4d(ctx, t, t->ne[0], t->ne[1], count, 1, t->nb[1], plane, plane * count, plane * first);
            }

            // [w, h, C] -> the cells as unit vectors [C, w*h]
            ggml_tensor* unit_cells(ggml_tensor* t) {
                t = ggml_reshape_2d(ctx, t, t->ne[0] * t->ne[1], t->ne[2]);
                return ggml_l2_norm(ctx, ggml_cont(ctx, ggml_transpose(ctx, t)), 1e-12f);
            }

            // [C, n] -> [w, h, C]
            ggml_tensor* as_map(ggml_tensor* t, int width, int height) {
                return ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_transpose(ctx, t)), width, height, t->ne[0], 1);
            }

            ggml_tensor* exact(ggml_tensor* product) {
                ggml_prec_set_acc(product, GGML_PREC_F32);
                return product;
            }
        };

    }  // namespace

    bool Fixer::load(const Device& dev, const std::string& path) {
        return w.load(path, dev.backend);
    }

    bool Fixer::build(const Device& dev, int window_width, int window_height, bool keep_taps) {
        g.free();
        in.free();
        tables.free();
        taps.clear();
        Params P;
        if (!read_params(w.text("params"), P)) {
            fprintf(stderr, "lsg: fixer: the weight file has no complete parameter list\n");
            return false;
        }
        const int W = window_width, H = window_height;
        if (W % 8 || H % 8 || W * 320 != H * 448) {
            fprintf(stderr, "lsg: fixer: %dx%d is not the 448x320 window at another scale\n", W, H);
            return false;
        }
        width  = W;
        height = H;

        const double scale     = H / 320.0;
        static const int QR[4] = {72, 88, 176, 272};
        static const int KR[4] = {56, 64, 208, 320};
        int qr[4], kr[4];
        fit_rect(QR, scale, qr);
        fit_rect(KR, scale, kr);
        const int reach = (int)std::nearbyint(P.window_cells * scale);
        const int w8 = W / 8, h8 = H / 8, n8 = w8 * h8;
        const int qw = qr[3] / 4, qh = qr[2] / 4, nq = qw * qh;
        const int kw = kr[3] / 4, kh = kr[2] / 4, nk = kw * kh;
        const int off_y = (kr[0] - qr[0]) / 4, off_x = (kr[1] - qr[1]) / 4;

        in.begin(2);
        x   = in.add("x", GGML_TYPE_F32, W, H, 3, 1);
        ref = in.add("ref", GGML_TYPE_F32, W, H, 3, 1);
        if (!in.alloc(dev.backend)) {
            return false;
        }

        tables.begin(10);
        ggml_tensor* prior8 = tables.add("prior8", GGML_TYPE_F32, n8, n8);
        ggml_tensor* none8  = tables.add("none8", GGML_TYPE_F32, 1, n8);
        ggml_tensor* ones8  = tables.add("ones8", GGML_TYPE_F32, n8, 1);
        ggml_tensor* zero8  = tables.add("zero8", GGML_TYPE_F32, 1, 257);
        ggml_tensor* prior4 = tables.add("prior4", GGML_TYPE_F32, nk, nq);
        ggml_tensor* none4  = tables.add("none4", GGML_TYPE_F32, 1, nq);
        ggml_tensor* key_yx = tables.add("key_yx", GGML_TYPE_F32, nk, 2);
        ggml_tensor* found  = tables.add("found", GGML_TYPE_F32, nk + 1, 1);
        ggml_tensor* place  = tables.add("place", GGML_TYPE_F32, 2, nq);
        if (!tables.alloc(dev.backend, true)) {
            return false;
        }
        {
            // 1/8 match: every cell of the window against every cell, nearer cells preferred
            const float spread = prior_spread(P.sigma8, scale, P.cells_first != 0);
            std::vector<float> t((size_t)n8 * n8);
            for (int q = 0; q < n8; ++q) {
                for (int k = 0; k < n8; ++k) {
                    const int dy = q / w8 - k / w8, dx = q % w8 - k % w8;
                    t[(size_t)q * n8 + k] = (float)(dy * dy + dx * dx) / spread;
                }
            }
            write_f32(prior8, t.data());
            write_f32(none8, std::vector<float>((size_t)n8, P.none8).data());
            write_f32(ones8, std::vector<float>((size_t)n8, 1.0f).data());
            write_f32(zero8, std::vector<float>(257, 0.0f).data());
        }
        {
            // 1/4 match: each query cell looks `reach` cells around its own place in the key map
            const float spread = prior_spread(P.sigma4, scale, P.cells_first != 0);
            std::vector<float> t((size_t)nq * nk);
            for (int q = 0; q < nq; ++q) {
                const int cy = q / qw - off_y, cx = q % qw - off_x;
                for (int k = 0; k < nk; ++k) {
                    const int oy = k / kw - cy, ox = k % kw - cx;
                    const bool near       = oy >= -reach && oy <= reach && ox >= -reach && ox <= reach;
                    t[(size_t)q * nk + k] = near ? -(float)(oy * oy + ox * ox) / spread : -1e4f;
                }
            }
            write_f32(prior4, t.data());
            write_f32(none4, std::vector<float>((size_t)nq, P.none4).data());
            std::vector<float> yx((size_t)nk * 2), sel((size_t)nk + 1, 1.0f), at((size_t)nq * 2);
            for (int k = 0; k < nk; ++k) {
                yx[k]              = (float)(k / kw);
                yx[(size_t)nk + k] = (float)(k % kw);
            }
            sel[nk] = 0.0f;
            for (int q = 0; q < nq; ++q) {
                at[(size_t)q * 2]     = -4.0f * (float)(q / qw) + (float)(kr[0] - qr[0]);
                at[(size_t)q * 2 + 1] = -4.0f * (float)(q % qw) + (float)(kr[1] - qr[1]);
            }
            write_f32(key_yx, yx.data());
            write_f32(found, sel.data());
            write_f32(place, at.data());
        }

        g.begin(2048);
        ggml_context* ctx = g.ctx;
        Builder b{ctx, w, dev};

        // the two encoders
        ggml_tensor* xs   = ggml_scale_bias(ctx, x, 1.0f, -P.input_offset);
        ggml_tensor* rs   = ggml_scale_bias(ctx, ref, 1.0f, -P.input_offset);
        ggml_tensor* f0   = b.conv_relu("net.stem.conv", xs);
        ggml_tensor* f1   = b.conv_relu("net.down1.conv", f0, 2);
        ggml_tensor* f2   = b.conv_relu("net.down2.conv", f1, 2);
        ggml_tensor* f3   = b.conv_relu("net.down3.conv", f2, 2);
        ggml_tensor* r0   = b.conv_relu("r_stem.conv", rs);
        ggml_tensor* r1   = b.conv_relu("r_down1.conv", r0, 2);
        ggml_tensor* r2   = b.conv_relu("r_down2.conv", r1, 2);
        ggml_tensor* r3   = b.conv_relu("r_down3.conv", r2, 2);
        ggml_tensor* fine = ggml_concat(ctx, b.conv("r_detail", r0), rs, 2);

        // 1/8: each cell takes the mix of reference cells it matches; the last row stands for "nothing fits"
        {
            ggml_tensor* q      = ggml_scale(ctx, b.unit_cells(b.conv("match8.query", f3)), P.scale8);
            ggml_tensor* k      = b.unit_cells(b.conv("match8.key", r3));
            ggml_tensor* scores = ggml_sub(ctx, b.exact(ggml_mul_mat(ctx, k, q)), prior8);
            ggml_tensor* mix    = ggml_soft_max(ctx, ggml_concat(ctx, scores, none8, 0));
            ggml_tensor* values = ggml_concat(ctx, ggml_reshape_2d(ctx, r3, n8, r3->ne[2]), ones8, 1);
            values              = ggml_concat(ctx, values, zero8, 0);
            ggml_tensor* moved  = b.as_map(ggml_mul_mat(ctx, values, mix), w8, h8);
            f3                  = b.merge("merge8", f3, moved);
        }

        ggml_tensor* t = f3;
        for (int i = 0; w.has("net.bottleneck." + std::to_string(i) + ".conv1.weight"); ++i) {
            const std::string p = "net.bottleneck." + std::to_string(i);
            t                   = b.conv(p + ".conv2", b.conv_relu(p + ".conv1", t), 1, t);
        }
        ggml_tensor* u3 = b.up("net.up3", t, f2);

        // 1/4: where in the reference each cell of the query rectangle is found, and how surely
        ggml_tensor* flow  = nullptr;
        ggml_tensor* share = nullptr;
        {
            ggml_tensor* head   = b.conv_relu("query4.1.conv", b.conv_relu("query4.0.conv", u3));
            head                = b.crop(head, qr[1] / 4, qr[0] / 4, qw, qh);
            ggml_tensor* q      = ggml_scale(ctx, b.unit_cells(b.conv("match4.query", head)), P.scale4);
            ggml_tensor* k      = b.unit_cells(b.conv("match4.key", b.crop(r2, kr[1] / 4, kr[0] / 4, kw, kh)));
            ggml_tensor* scores = ggml_add(ctx, b.exact(ggml_mul_mat(ctx, k, q)), prior4);
            ggml_tensor* where  = ggml_soft_max(ctx, scores);
            ggml_tensor* cells  = b.exact(ggml_mul_mat(ctx, key_yx, where));
            ggml_tensor* both   = ggml_soft_max(ctx, ggml_concat(ctx, scores, none4, 0));
            share               = ggml_reshape_4d(ctx, b.exact(ggml_mul_mat(ctx, found, both)), qw, qh, 1, 1);
            flow                = b.as_map(ggml_add(ctx, ggml_scale(ctx, cells, 4.0f), place), qw, qh);
            if (P.offset_blur > 0) {
                flow = lsg_blur(ctx, flow, (float)(P.offset_blur * scale));
            }
        }

        u3                  = b.merge("merge4", u3, lsg_warp(ctx, r2, flow, share, 4, qr[1], qr[0], false, true));
        ggml_tensor* u2     = b.up("net.up2", u3, f1);
        u2                  = b.merge("merge2", u2, lsg_warp(ctx, r1, flow, share, 2, qr[1], qr[0], false, true));
        ggml_tensor* u1     = b.up("net.up1", u2, f0);
        ggml_tensor* moved1 = lsg_warp(ctx, fine, flow, share, 1, qr[1], qr[0], false, true);
        u1                  = b.merge("merge1", u1, moved1);
        for (int i = 0; w.has("net.fullres." + std::to_string(i) + ".dwconv.weight"); ++i) {
            const std::string p = "net.fullres." + std::to_string(i);
            ggml_tensor* y      = b.conv_relu(p + ".pwconv1", b.depthwise(p + ".dwconv", u1));
            u1                  = b.conv(p + ".pwconv2", y, 1, u1);
        }
        ggml_tensor* pred = b.conv("net.head", u1, 1, x);

        // the finest detail from the reference, read with the sharper sampling, where the gate allows
        ggml_tensor* there     = lsg_warp(ctx, ref, flow, share, 1, qr[1], qr[0], true, false);
        ggml_tensor* conf      = b.channels(moved1, (int)moved1->ne[2] - 1, 1);
        const float sigma      = (float)(P.detail_sigma * scale);
        ggml_tensor* pack      = ggml_concat(ctx, ggml_concat(ctx, conf, ggml_mul(ctx, there, conf), 2), pred, 2);
        ggml_tensor* fine_blur = lsg_blur(ctx, pack, sigma);
        ggml_tensor* wide_blur = lsg_blur(ctx, pack, 3.0f * sigma);
        const float huge       = 3.0e38f;
        ggml_tensor* low_there = ggml_div(ctx, b.channels(fine_blur, 1, 3), ggml_clamp(ctx, b.channels(fine_blur, 0, 1), 1e-3f, huge));
        ggml_tensor* wide_there =
            ggml_div(ctx, b.channels(wide_blur, 1, 3), ggml_clamp(ctx, b.channels(wide_blur, 0, 1), 1e-3f, huge));
        ggml_tensor* low_pred = b.channels(fine_blur, 4, 3);
        ggml_tensor* gap      = ggml_sub(ctx, ggml_sub(ctx, low_pred, b.channels(wide_blur, 4, 3)), ggml_sub(ctx, low_there, wide_there));
        gap                   = ggml_sqr(ctx, gap);
        gap                   = ggml_scale(ctx, ggml_add(ctx, ggml_add(ctx, b.channels(gap, 0, 1), b.channels(gap, 1, 1)), b.channels(gap, 2, 1)),
                                           1.0f / 3.0f);
        gap                   = ggml_scale(ctx, ggml_sqrt(ctx, lsg_blur(ctx, gap, 1.5f * sigma)), 255.0f);

        ggml_tensor* logit = b.conv("gate.2", b.conv_relu("gate.0", ggml_concat(ctx, u1, ggml_scale(ctx, gap, 0.1f), 2)));
        const float span   = P.gate_hi - P.gate_lo;
        ggml_tensor* use   = ggml_clamp(ctx, ggml_scale_bias(ctx, ggml_sigmoid(ctx, logit), 1.0f / span, -P.gate_lo / span), 0.0f, 1.0f);
        use                = ggml_mul(ctx, ggml_sqr(ctx, use), ggml_scale_bias(ctx, use, -2.0f, 3.0f));
        use                = ggml_mul(ctx, use, conf);
        ggml_tensor* swap  = ggml_sub(ctx, ggml_sub(ctx, there, low_there), ggml_sub(ctx, pred, low_pred));
        output             = ggml_add(ctx, pred, ggml_mul(ctx, swap, use));

        std::vector<ggml_tensor*> outputs = {output};
        if (keep_taps) {
            taps = {{"offset", flow}, {"share", share}, {"there", there}, {"before", pred}, {"gap", gap}, {"use", use}};
            for (auto& tap : taps) {
                outputs.push_back(tap.second);
            }
        }
        return g.finish(dev, outputs, "fixer");
    }

    bool Fixer::run(const Device& dev, const float* x_data, const float* ref_data, float* out) {
        ggml_backend_tensor_set(x, x_data, 0, ggml_nbytes(x));
        ggml_backend_tensor_set(ref, ref_data, 0, ggml_nbytes(ref));
        if (!g.compute(dev)) {
            return false;
        }
        ggml_backend_tensor_get(output, out, 0, ggml_nbytes(output));
        return true;
    }

    void Fixer::free() {
        g.free();
        in.free();
        tables.free();
        w.free();
        taps.clear();
        x = ref = output = nullptr;
    }

}  // namespace lsg
