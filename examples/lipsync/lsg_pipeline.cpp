#include "lsg_pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace lsg {

    namespace {

        const int kFace   = 256;  // the face square the networks work on
        const int kLatent = 32;
        const int kCells  = kLatent * kLatent;
        const int kLs     = 4 * kCells;
        const int kCoeffs = 5 * 384;  // one audio slot: the embedding and the four block outputs
        const int kSteps  = 2;        // scheduler steps; the UNet runs for the first only
        const int kTrain  = 1000;

        // The mouth region that is pasted back, in pixels of the face square.
        const int kMouthX0 = 40, kMouthX1 = 216, kMouthY0 = 116, kMouthYMid = 160, kMouthY1 = 224;

        struct FixerWindow {
            int w, h, x0, y0, face;
        };
        const FixerWindow kWindows[2] = {{448, 320, 32, 176, 512}, {336, 240, 24, 132, 384}};

        int step_to_t(int step) {
            return kTrain * (kSteps - 1 - step) / kSteps + 1;
        }

        uint8_t to_byte(float v) {
            return v < 0.0f ? 0 : v > 255.0f ? 255
                                             : (uint8_t)v;
        }

        double mouth_weight(double fx, double fy, double full) {
            const double mw  = kMouthX1 - kMouthX0;
            const double dx  = (mw - 2.0 * (fx - kMouthX0)) / mw;
            const double y   = fy - kMouthYMid;
            const double dy  = y > 0 ? y / (kMouthY1 - kMouthYMid) : y / (kMouthYMid - kMouthY0);
            const double rad = std::min(1.0, std::sqrt(dx * dx + dy * dy));
            return rad < full ? 1.0 : 1.0 - (rad - full) / (1.0 - full);
        }

        void cubic_weights(float t, float* w) {
            const float a = -0.75f, u = 1.0f - t;
            w[0] = ((a * (t + 1.0f) - 5.0f * a) * (t + 1.0f) + 8.0f * a) * (t + 1.0f) - 4.0f * a;
            w[1] = ((a + 2.0f) * t - (a + 3.0f)) * t * t + 1.0f;
            w[2] = ((a + 2.0f) * u - (a + 3.0f)) * u * u + 1.0f;
            w[3] = 1.0f - w[0] - w[1] - w[2];
        }

        float cubic_kernel(float d) {
            const float a = -0.75f;
            d             = std::fabs(d);
            if (d <= 1.0f) {
                return ((a + 2.0f) * d - (a + 3.0f)) * d * d + 1.0f;
            }
            return d < 2.0f ? ((a * d - 5.0f * a) * d + 8.0f * a) * d - 4.0f * a : 0.0f;
        }

        // The share of dark or pale grey pixels in the middle of the mouth: lowest for a closed mouth.
        float mouth_open_score(const uint8_t* face) {
            const int bx0 = 92, bx1 = 164, by0 = 138, by1 = 190;
            int count = 0;
            for (int y = by0; y < by1; ++y) {
                const uint8_t* p = face + ((size_t)y * kFace + bx0) * 3;
                for (int x = bx0; x < bx1; ++x, p += 3) {
                    const int top = std::max(p[0], std::max(p[1], p[2]));
                    const int low = std::min(p[0], std::min(p[1], p[2]));
                    count += top < 70 || (low > 140 && top - low < 50);
                }
            }
            return count / (float)((by1 - by0) * (bx1 - bx0));
        }

        void scheduler_step(const std::vector<float>& alphas, float* latents, const float* pred, int step, int count) {
            const int t_prev   = step_to_t(step + 1);
            const float a_t    = alphas[step_to_t(step)];
            const float a_prev = alphas[t_prev > 0 ? t_prev : 0];
            const float a_t_rt = std::sqrt(a_t), b_t_rt = std::sqrt(1.0f - a_t);
            const float a_prev_rt = std::sqrt(a_prev), b_prev_rt = std::sqrt(1.0f - a_prev);
            for (int i = 0; i < count; ++i) {
                const float clean = (latents[i] - b_t_rt * pred[i]) / a_t_rt;
                latents[i]        = a_prev_rt * clean + b_prev_rt * pred[i];
            }
        }

    }  // namespace

    bool Pipeline::fail(const std::string& what) {
        error_ = what;
        return false;
    }

    void Pipeline::add_time(const char* name, double began) {
        const double ms = now_ms() - began;
        for (StepTime& t : times_) {
            if (t.name == name) {
                t.ms += ms;
                t.runs++;
                return;
            }
        }
        times_.push_back({name, ms, 1});
    }

    bool Pipeline::open(const PipelineOptions& options) {
        opt_ = options;
        if (!dev_.open(opt_.device)) {
            return fail("cannot open the device " + opt_.device);
        }
        const std::string dir = opt_.models + "/";
        if (!face_.load(dev_, dir + "face.gguf", "face") || !encoder_.load(dev_, dir + "vaeencoder.gguf", "vaeencoder") ||
            !decoder_.load(dev_, dir + "vaedecoder.gguf", "vaedecoder") || !whisper_.load(dev_, dir + "whisper.gguf") ||
            !unet_.load(dev_, opt_.unet.empty() ? dir + "unet_s1.gguf" : opt_.unet)) {
            return fail("cannot load the networks from " + opt_.models);
        }
        std::map<std::string, HostTensor> tables;
        if (!read_host(dir + "pipeline.gguf", tables) || !tables.count("mask_hi") || !tables.count("mask_lo") ||
            !tables.count("starting_latents") || !tables.count("mel_filters")) {
            return fail("cannot load " + dir + "pipeline.gguf");
        }
        mask_hi_     = tables["mask_hi"].data;
        mask_lo_     = tables["mask_lo"].data;
        noise_       = tables["starting_latents"].data;
        mel_filters_ = tables["mel_filters"].data;
        if (mask_hi_.size() != (size_t)kFace * kFace || mask_lo_.size() != (size_t)kCells || noise_.size() != (size_t)kLs ||
            mel_filters_.size() != 80 * 201) {
            return fail("pipeline.gguf does not fit this pipeline");
        }

        encoder_batch_ = opt_.batched ? 2 * kNew : 2;
        decoder_batch_ = opt_.batched ? kNew : 1;
        if (!encoder_.build(dev_, kFace, kFace, 3, encoder_batch_) || !decoder_.build(dev_, kLatent, kLatent, 4, decoder_batch_) ||
            !whisper_.build(dev_) || !unet_.build(dev_, opt_.unet_options)) {
            return fail("cannot build the networks");
        }
        const std::string* files[2] = {&opt_.fixer_full, &opt_.fixer_reduced};
        for (int i = 0; i < 2; ++i) {
            has_fixer_[i] = false;
            if (!files[i]->empty()) {
                if (!fixers_[i].load(dev_, *files[i]) || !fixers_[i].build(dev_, kWindows[i].w, kWindows[i].h)) {
                    return fail("cannot load the fixer " + *files[i]);
                }
                has_fixer_[i] = true;
            }
        }

        // DDIM with the scaled-linear betas of Stable Diffusion, in single precision like the library
        alphas_.resize(kTrain);
        const double b0 = std::sqrt(0.00085), b1 = std::sqrt(0.012);
        for (int i = 0; i < kTrain; ++i) {
            const double beta = b0 + (b1 - b0) * i / (kTrain - 1);
            const float alpha = 1.0f - (float)(beta * beta);
            alphas_[i]        = i == 0 ? alpha : alphas_[i - 1] * alpha;
        }

        mouth_alpha_.assign((size_t)kFace * kFace, 0);
        for (int y = kMouthY0; y < kMouthY1; ++y) {
            for (int x = kMouthX0; x < kMouthX1; ++x) {
                mouth_alpha_[(size_t)y * kFace + x] = (int16_t)(mouth_weight(x, y, opt_.paste_full) * 256);
            }
        }
        return true;
    }

    void Pipeline::close() {
        face_.free();
        encoder_.free();
        decoder_.free();
        unet_.free();
        whisper_.free();
        for (int i = 0; i < 2; ++i) {
            if (has_fixer_[i]) {
                fixers_[i].free();
            }
            has_fixer_[i] = false;
        }
        dev_.close();
    }

    bool Pipeline::set_audio(const float* samples, int count, int* frames) {
        double began = now_ms();
        std::vector<float> mel;
        int total     = 0;
        float silence = 0;
        log_mel(samples, count, mel_filters_.data(), mel, &total, &silence);
        add_time("audio: mel", began);

        began          = now_ms();
        const int rows = total & ~1;
        coeffs_.assign((size_t)(rows / 2) * kCoeffs, 0.0f);
        std::vector<float> input((size_t)Whisper::kMels * Whisper::kFrames);
        std::vector<float> output((size_t)Whisper::kTokens * kCoeffs);
        for (int c0 = 0; c0 < rows; c0 += Whisper::kFrames) {
            const int valid = std::min(Whisper::kFrames, rows - c0);
            std::fill(input.begin(), input.end(), silence);
            for (int f = 0; f < Whisper::kMels; ++f) {
                memcpy(&input[(size_t)f * Whisper::kFrames], &mel[(size_t)f * total + c0], (size_t)valid * sizeof(float));
            }
            if (!whisper_.run(dev_, input.data(), output.data())) {
                return fail("cannot run the audio encoder");
            }
            memcpy(&coeffs_[(size_t)(c0 / 2) * kCoeffs], output.data(), (size_t)(valid / 2) * kCoeffs * sizeof(float));
        }
        add_time("audio: encoder", began);

        frame_ = 0;
        track_ = Detection();
        pauses_.clear();
        closed_ref_.clear();
        closed_score_  = 1e9f;
        has_carry_     = false;
        fixer_by_size_ = -1;
        if (frames) {
            *frames = (rows / 2 + 1) / 2;
        }
        return true;
    }

    void Pipeline::set_pauses(const float* weights, int count) {
        pauses_.assign(weights, weights + count);
    }

    bool Pipeline::detect(const uint8_t* frame, int width, int height, int stride, bool bgr, Detection* out) {
        double began     = now_ms();
        const int in_w   = kFace * width / height;
        const int in_w32 = (in_w + 31) & ~31;
        if (face_w_ != in_w32) {
            if (!face_.build(dev_, in_w32, kFace, 3, 1)) {
                return fail("cannot build the face detector");
            }
            face_w_ = in_w32;
        }
        const size_t plane = (size_t)in_w32 * kFace;
        std::vector<float> input(plane * 3, 0.0f);
        const int red = bgr ? 2 : 0;
        for (int y = 0; y < kFace; ++y) {
            const uint8_t* row = frame + (size_t)(int)((y + 0.5) * height / kFace) * stride;
            float* dst         = &input[(size_t)y * in_w32];
            for (int x = 0; x < in_w; ++x) {
                const uint8_t* p   = row + (size_t)(int)((x + 0.5) * width / in_w) * 3;
                dst[x]             = ((float)p[red] - 127.0f) / 128.0f;
                dst[plane + x]     = ((float)p[1] - 127.0f) / 128.0f;
                dst[2 * plane + x] = ((float)p[2 - red] - 127.0f) / 128.0f;
            }
        }
        add_time("detector: input", began);

        began = now_ms();
        std::vector<float> result(face_.out_count());
        if (!face_.run(dev_, input.data(), result.data())) {
            return fail("cannot run the face detector");
        }
        add_time("detector: network", began);

        began        = now_ms();
        const int fw = in_w32 / 32, fh = kFace / 32, cells = fw * fh;
        const float scale      = height * 32 / 256.0f;
        const float track_prob = opt_.detect_threshold * 0.5f;
        Detection best, overlapping;
        double best_iou = opt_.track_iou;
        for (int gy = 0; gy < fh; ++gy) {
            for (int gx = 0; gx < fw; ++gx) {
                for (int offset = 0; offset < 2; ++offset) {
                    const float* v   = &result[(size_t)offset * 13 * cells + (size_t)gy * fw + gx];
                    auto at          = [&](int k) { return v[(size_t)k * cells]; };
                    const float prob = 1.0f / (1.0f + std::exp(-at(0)));
                    if (prob < track_prob && prob < opt_.detect_threshold) {
                        continue;
                    }
                    Detection d;
                    const float o = offset ? 1.0f : 0.5f;
                    d.prob        = prob;
                    d.x0          = (gx + o + at(1)) * scale;
                    d.y0          = (gy + o + at(2)) * scale;
                    d.x1          = (gx + o + at(3)) * scale;
                    d.y1          = (gy + o + at(4)) * scale;
                    for (int i = 0; i < 4; ++i) {
                        d.marks[i][0] = (gx + o + at(5 + 2 * i)) * scale;
                        d.marks[i][1] = (gy + o + at(6 + 2 * i)) * scale;
                    }
                    if (prob >= opt_.detect_threshold && d.area() > best.area()) {
                        best = d;
                    }
                    if (prob >= track_prob && opt_.track_blend > 0 && track_.valid()) {
                        const float dx    = std::min(track_.x1, d.x1) - std::max(track_.x0, d.x0);
                        const float dy    = std::min(track_.y1, d.y1) - std::max(track_.y0, d.y0);
                        const double both = dx <= 0 || dy <= 0 ? 0.0 : (double)dx * dy;
                        const double iou  = both / (track_.area() + d.area() - both);
                        if (iou > best_iou) {
                            best_iou    = iou;
                            overlapping = d;
                        }
                    }
                }
            }
        }
        if (overlapping.valid()) {
            const float delta = 1.0f - opt_.track_blend;
            auto towards      = [delta](float& mine, float seen) { mine += (seen - mine) * delta; };
            towards(track_.prob, overlapping.prob);
            towards(track_.x0, overlapping.x0);
            towards(track_.y0, overlapping.y0);
            towards(track_.x1, overlapping.x1);
            towards(track_.y1, overlapping.y1);
            for (int i = 0; i < 4; ++i) {
                towards(track_.marks[i][0], overlapping.marks[i][0]);
                towards(track_.marks[i][1], overlapping.marks[i][1]);
            }
        } else if (best.valid()) {
            track_ = best;
        }
        *out = track_;
        add_time("detector: boxes", began);
        return true;
    }

    void Pipeline::select_fixer(double face_width) {
        auto by_width = [](double width) { return kWindows[1].face >= 0.75 * width ? 1 : 0; };
        int want      = 0;
        if (opt_.fixer_size == 2) {
            want = 1;
        } else if (opt_.fixer_size == 0 && face_width > 0.0) {
            want = by_width(face_width);
            if (fixer_by_size_ >= by_width(face_width * 1.12) && fixer_by_size_ <= by_width(face_width / 1.12)) {
                want = fixer_by_size_;
            }
            fixer_by_size_ = want;
        }
        int pick = -1;
        for (int i = want; i >= 0 && pick < 0; --i) {
            pick = has_fixer_[i] ? i : -1;
        }
        for (int i = want + 1; i < 2 && pick < 0; ++i) {
            pick = has_fixer_[i] ? i : -1;
        }
        fixer_ = pick < 0 ? nullptr : &fixers_[pick];
        if (fixer_) {
            fixer_w_    = kWindows[pick].w;
            fixer_h_    = kWindows[pick].h;
            fixer_x0_   = kWindows[pick].x0;
            fixer_y0_   = kWindows[pick].y0;
            fixer_face_ = kWindows[pick].face;
        }
    }

    // The fixer's first input: the source frame's window with the new mouth laid in the way the paste
    // lays it into the frame, the face square enlarged with the cubic kernel.
    void Pipeline::build_fixer_input(const uint8_t* face) {
        const int pixels = fixer_w_ * fixer_h_;
        fixer_pasted_.resize((size_t)pixels * 3);
        const double k    = kFace / (double)fixer_face_;
        const double wide = std::max(1.0, k);
        const int taps    = k <= 1.0 ? 4 : (int)std::ceil(4.0 * wide);
        std::vector<int> first_x(fixer_w_), first_y(fixer_h_);
        std::vector<float> weight_x((size_t)fixer_w_ * taps), weight_y((size_t)fixer_h_ * taps);
        for (int axis = 0; axis < 2; ++axis) {
            const int count  = axis ? fixer_h_ : fixer_w_;
            const int origin = axis ? fixer_y0_ : fixer_x0_;
            int* first       = axis ? first_y.data() : first_x.data();
            float* weights   = axis ? weight_y.data() : weight_x.data();
            for (int i = 0; i < count; ++i) {
                const double f = (i + origin + 0.5) * k - 0.5;
                first[i]       = (int)std::floor(f - 2.0 * wide) + 1;
                float sum      = 0.0f;
                float* w       = weights + (size_t)i * taps;
                for (int j = 0; j < taps; ++j) {
                    sum += w[j] = cubic_kernel((float)((first[i] + j - f) / wide));
                }
                for (int j = 0; j < taps; ++j) {
                    w[j] /= sum;
                }
            }
        }
        const int last          = kFace - 1;
        const int row_lo        = std::min(last, std::max(0, first_y[0]));
        const int row_hi        = std::min(last, std::max(0, first_y[fixer_h_ - 1] + taps - 1));
        const size_t row_floats = (size_t)fixer_w_ * 3;
        fixer_rows_.resize((size_t)(row_hi - row_lo + 1) * row_floats);
        for (int r = row_lo; r <= row_hi; ++r) {
            const uint8_t* line = face + (size_t)r * kFace * 3;
            float* out          = fixer_rows_.data() + (size_t)(r - row_lo) * row_floats;
            for (int x = 0; x < fixer_w_; ++x, out += 3) {
                const float* w = weight_x.data() + (size_t)x * taps;
                float sum[3]   = {0.0f, 0.0f, 0.0f};
                for (int j = 0; j < taps; ++j) {
                    const uint8_t* p = line + (size_t)std::min(last, std::max(0, first_x[x] + j)) * 3;
                    sum[0] += w[j] * p[0];
                    sum[1] += w[j] * p[1];
                    sum[2] += w[j] * p[2];
                }
                out[0] = sum[0], out[1] = sum[1], out[2] = sum[2];
            }
        }
        const uint8_t* source = fixer_source_.data();
        uint8_t* dest         = fixer_pasted_.data();
        for (int y = 0; y < fixer_h_; ++y) {
            const float* wy = weight_y.data() + (size_t)y * taps;
            const double fy = (y + fixer_y0_ + 0.5) * k - 0.5;
            const int iy    = (int)std::floor(fy);
            const float ty  = (float)(fy - iy);
            for (int x = 0; x < fixer_w_; ++x, dest += 3, source += 3) {
                const double fx = (x + fixer_x0_ + 0.5) * k - 0.5;
                const int ix    = (int)std::floor(fx);
                const float tx  = (float)(fx - ix);
                float a[4];
                for (int i = 0; i < 4; ++i) {
                    const int xx = ix + (i & 1), yy = iy + (i >> 1);
                    a[i] = xx < 0 || yy < 0 || xx > last || yy > last ? 0.0f : (float)mouth_alpha_[(size_t)yy * kFace + xx];
                }
                const float alpha = ((a[0] + (a[1] - a[0]) * tx) * (1.0f - ty) + (a[2] + (a[3] - a[2]) * tx) * ty) * (1.0f / 256.0f);
                if (alpha <= 0.0f) {
                    dest[0] = source[0], dest[1] = source[1], dest[2] = source[2];
                    continue;
                }
                float sum[3] = {0.0f, 0.0f, 0.0f};
                for (int j = 0; j < taps; ++j) {
                    const float* row =
                        fixer_rows_.data() + (size_t)(std::min(last, std::max(0, first_y[y] + j)) - row_lo) * row_floats + (size_t)x * 3;
                    sum[0] += wy[j] * row[0];
                    sum[1] += wy[j] * row[1];
                    sum[2] += wy[j] * row[2];
                }
                for (int c = 0; c < 3; ++c) {
                    const float v = sum[c] < 0.0f ? 0.0f : sum[c] > 255.0f ? 255.0f
                                                                           : sum[c];
                    dest[c]       = (uint8_t)(source[c] + (v - source[c]) * alpha + 0.5f);
                }
            }
        }
    }

    bool Pipeline::run_fixer(uint8_t* frame, int stride, bool bgr, const Affine& face_to_square, int x0, int y0, int x1, int y1) {
        double began     = now_ms();
        const int pixels = fixer_w_ * fixer_h_;
        fixer_in_.resize((size_t)pixels * 3);
        fixer_ref_.resize((size_t)pixels * 3);
        fixer_out_.resize((size_t)pixels * 3);
        for (int c = 0; c < 3; ++c) {
            float* in  = &fixer_in_[(size_t)c * pixels];
            float* ref = &fixer_ref_[(size_t)c * pixels];
            for (int i = 0; i < pixels; ++i) {
                in[i]  = fixer_pasted_[(size_t)i * 3 + c] * (1.0f / 255.0f);
                ref[i] = fixer_source_[(size_t)i * 3 + c] * (1.0f / 255.0f);
            }
        }
        add_time("fixer: windows", began);

        began = now_ms();
        if (!fixer_->run(dev_, fixer_in_.data(), fixer_ref_.data(), fixer_out_.data())) {
            return fail("cannot run the fixer");
        }
        add_time("fixer: network", began);

        began = now_ms();
        for (size_t i = 0; i < fixer_out_.size(); ++i) {
            const float v = std::isfinite(fixer_out_[i]) ? fixer_out_[i] : fixer_in_[i];
            fixer_out_[i] = v > 0.0f ? (v < 1.0f ? v : 1.0f) : 0.0f;
        }
        if (fixer_alpha_for_ != fixer_w_) {
            fixer_alpha_for_ = fixer_w_;
            fixer_alpha_.resize(pixels);
            for (int y = 0; y < fixer_h_; ++y) {
                for (int x = 0; x < fixer_w_; ++x) {
                    const double fx                        = (x + fixer_x0_ + 0.5) * (256.0 / fixer_face_) - 0.5;
                    const double fy                        = (y + fixer_y0_ + 0.5) * (256.0 / fixer_face_) - 0.5;
                    fixer_alpha_[(size_t)y * fixer_w_ + x] = (float)mouth_weight(fx, fy, opt_.paste_full);
                }
            }
        }
        Affine to_window = face_to_square;
        to_window.scale_output((double)fixer_face_ / kFace, (double)fixer_face_ / kFace);
        to_window.translate_output(-fixer_x0_, -fixer_y0_);
        const float* plane[3] = {fixer_out_.data(), fixer_out_.data() + pixels, fixer_out_.data() + 2 * pixels};
        for (int y = y0; y < y1; ++y) {
            uint8_t* dest         = frame + (size_t)y * stride + (size_t)x0 * 3;
            const uint8_t* before = &fixer_frame_[(size_t)(y - y0) * (size_t)(x1 - x0) * 3];
            for (int x = x0; x < x1; ++x, dest += 3, before += 3) {
                const double wx = to_window.x(x + 0.5, y + 0.5) - 0.5;
                const double wy = to_window.y(x + 0.5, y + 0.5) - 0.5;
                const int ix = (int)std::floor(wx), iy = (int)std::floor(wy);
                if (ix < 1 || iy < 1 || ix > fixer_w_ - 3 || iy > fixer_h_ - 3) {
                    continue;
                }
                const float tx = (float)(wx - ix), ty = (float)(wy - iy);
                const float* a = &fixer_alpha_[(size_t)iy * fixer_w_ + ix];
                const float alpha =
                    (a[0] + (a[1] - a[0]) * tx) * (1.0f - ty) + (a[fixer_w_] + (a[fixer_w_ + 1] - a[fixer_w_]) * tx) * ty;
                if (alpha <= 0.0f) {
                    continue;
                }
                float kx[4], ky[4];
                cubic_weights(tx, kx);
                cubic_weights(ty, ky);
                for (int c = 0; c < 3; ++c) {
                    const float* p = plane[c] + (size_t)(iy - 1) * fixer_w_ + (ix - 1);
                    float v        = 0.0f;
                    for (int j = 0; j < 4; ++j, p += fixer_w_) {
                        v += ky[j] * (p[0] * kx[0] + p[1] * kx[1] + p[2] * kx[2] + p[3] * kx[3]);
                    }
                    v                = (v < 0.0f ? 0.0f : v > 1.0f ? 1.0f
                                                                   : v) *
                                       255.0f;
                    const int at     = bgr ? 2 - c : c;
                    const float base = (float)before[at];
                    dest[at]         = (uint8_t)(base + (v - base) * alpha + 0.5f);
                }
            }
        }
        add_time("fixer: paste", began);
        return true;
    }

    bool Pipeline::paste(uint8_t* frame, int width, int height, int stride, bool bgr, const uint8_t* face, const Affine& face_to_square) {
        double began          = now_ms();
        Affine square_to_face = face_to_square.inverse();
        int x0 = width, y0 = height, x1 = 0, y1 = 0;
        for (int c = 0; c < 4; ++c) {
            const int cx = c == 0 || c == 3 ? kMouthX0 : kMouthX1;
            const int cy = c == 0 || c == 1 ? kMouthY0 : kMouthY1;
            const int tx = (int)(square_to_face.x(cx, cy) + 0.5);
            const int ty = (int)(square_to_face.y(cx, cy) + 0.5);
            x0 = std::min(x0, tx), y0 = std::min(y0, ty);
            x1 = std::max(x1, tx), y1 = std::max(y1, ty);
        }
        x0 = std::max(x0, 0), y0 = std::max(y0, 0);
        x1 = std::min(x1, width), y1 = std::min(y1, height);
        add_time("paste", began);

        const double face_width =
            kFace * std::sqrt(square_to_face.c[0] * square_to_face.c[0] + square_to_face.c[3] * square_to_face.c[3]);
        select_fixer(face_width);
        if (fixer_) {
            began = now_ms();
            // the same window of the source frame, read straight from the frame before the mouth goes in
            const double k  = kFace / (double)fixer_face_;
            Affine to_frame = square_to_face;
            to_frame.c[2] += (square_to_face.c[0] * fixer_x0_ + square_to_face.c[1] * fixer_y0_) * k;
            to_frame.c[5] += (square_to_face.c[3] * fixer_x0_ + square_to_face.c[4] * fixer_y0_) * k;
            to_frame.c[0] *= k, to_frame.c[1] *= k, to_frame.c[3] *= k, to_frame.c[4] *= k;
            fixer_source_.resize((size_t)fixer_w_ * fixer_h_ * 3);
            warp_rgb(frame, width, height, stride, fixer_source_.data(), fixer_w_, fixer_h_, fixer_w_ * 3, to_frame, nullptr, bgr);
            fixer_frame_.clear();
            if (x1 > x0 && y1 > y0) {
                const size_t row = (size_t)(x1 - x0) * 3;
                fixer_frame_.resize(row * (y1 - y0));
                for (int y = y0; y < y1; ++y) {
                    memcpy(&fixer_frame_[(size_t)(y - y0) * row], frame + (size_t)y * stride + (size_t)x0 * 3, row);
                }
            }
            build_fixer_input(face);
            add_time("fixer: windows", began);
        }

        began = now_ms();
        if (x1 > x0 && y1 > y0) {
            square_to_face.translate_output(-x0, -y0);
            warp_rgb(face, kFace, kFace, kFace * 3, frame + (size_t)y0 * stride + (size_t)x0 * 3, x1 - x0, y1 - y0, stride,
                     square_to_face.inverse(), mouth_alpha_.data(), bgr);
        }
        add_time("paste", began);
        if (fixer_ && x1 > x0 && y1 > y0) {
            return run_fixer(frame, stride, bgr, face_to_square, x0, y0, x1, y1);
        }
        return true;
    }

    bool Pipeline::process(uint8_t* const* frames, int count, int width, int height, int stride, bool bgr) {
        const double began_all = now_ms();
        if (count < 1 || count > kNew) {
            return fail("a call takes 1 to 15 frames");
        }
        if (coeffs_.empty()) {
            return fail("no audio set");
        }
        const size_t px = (size_t)kFace * kFace;
        std::vector<uint8_t> faces((size_t)kNew * px * 3, 128);
        std::vector<Affine> to_square(16);
        std::vector<char> valid(16, 0);
        std::vector<float> face_lat((size_t)16 * kLs), masked_lat((size_t)16 * kLs);
        std::vector<float> enc_in((size_t)encoder_batch_ * 3 * px), enc_out((size_t)encoder_batch_ * kLs);
        int first_good = -1;

        // slot b of the 16 holds new frame b - 1; a picture pair is the face and the face with the mouth greyed out
        auto fill_pair = [&](int b, float* dst) {
            const uint8_t* rgb = &faces[(size_t)(b - 1) * px * 3];
            float* masked      = dst + 3 * px;
            for (size_t i = 0; i < px; ++i) {
                const bool keep = mask_hi_[i] != 0.0f;
                for (int c = 0; c < 3; ++c) {
                    const float v      = rgb[i * 3 + c] / 255.0f;
                    dst[c * px + i]    = v;
                    masked[c * px + i] = keep ? v : 0.5f;
                }
            }
        };
        auto take_pair = [&](int b, const float* src) {
            memcpy(&face_lat[(size_t)b * kLs], src, kLs * sizeof(float));
            memcpy(&masked_lat[(size_t)b * kLs], src + kLs, kLs * sizeof(float));
            if (opt_.closed_ref) {
                const float open = mouth_open_score(&faces[(size_t)(b - 1) * px * 3]);
                if (open < closed_score_) {
                    closed_score_ = open;
                    closed_ref_.assign(src, src + kLs);
                }
            }
        };

        for (int i = 0; i < count; ++i) {
            const int b = i + 1;
            Detection d;
            if (!detect(frames[i], width, height, stride, bgr, &d)) {
                return false;
            }
            if (!d.valid()) {
                continue;
            }
            double began         = now_ms();
            const double from[6] = {d.marks[0][0], d.marks[0][1], d.marks[1][0], d.marks[1][1], d.marks[2][0], d.marks[2][1]};
            const double to[6]   = {47.6, 56, 162.4, 56, 105, 112};
            Affine m             = Affine::similarity(from, to);
            m.translate_output(-210 * 0.5, -280 * 0.5);
            m.scale_output(kFace / 210.0, kFace / 280.0);
            m.translate_output(kFace * 0.5, kFace * 0.5);
            to_square[b] = m;
            warp_rgb(frames[i], width, height, stride, &faces[(size_t)i * px * 3], kFace, kFace, kFace * 3, m.inverse(), nullptr, bgr);
            valid[b] = 1;
            if (first_good < 0) {
                first_good = b;
            }
            add_time("cut-out", began);
            if (!opt_.batched) {
                began = now_ms();
                fill_pair(b, enc_in.data());
                if (!encoder_.run(dev_, enc_in.data(), enc_out.data())) {
                    return fail("cannot run the encoder");
                }
                take_pair(b, enc_out.data());
                add_time("encoder", began);
            }
        }
        if (first_good < 0) {
            frame_ += kNew;
            has_carry_ = false;
            add_time("whole call", began_all);
            return true;
        }
        if (opt_.batched) {
            const double began = now_ms();
            for (int b = 1; b <= kNew; ++b) {
                fill_pair(b, &enc_in[(size_t)(b - 1) * 6 * px]);
            }
            if (!encoder_.run(dev_, enc_in.data(), enc_out.data())) {
                return fail("cannot run the encoder");
            }
            for (int b = 1; b <= kNew; ++b) {
                if (valid[b]) {
                    take_pair(b, &enc_out[(size_t)(b - 1) * 2 * kLs]);
                }
            }
            add_time("encoder", began);
        }

        double began       = now_ms();
        const bool carried = has_carry_ && carry_result_.size() == (size_t)kLs;
        auto copy_slot     = [&](int to, int from) {
            memcpy(&face_lat[(size_t)to * kLs], &face_lat[(size_t)from * kLs], kLs * sizeof(float));
            memcpy(&masked_lat[(size_t)to * kLs], &masked_lat[(size_t)from * kLs], kLs * sizeof(float));
        };
        if (carried) {
            memcpy(&face_lat[0], carry_face_.data(), kLs * sizeof(float));
            memcpy(&masked_lat[0], carry_masked_.data(), kLs * sizeof(float));
        }
        for (int f = carried ? 1 : 0; f < first_good; ++f) {
            copy_slot(f, first_good);
        }
        for (int f = first_good + 1; f < 16; ++f) {
            if (!valid[f]) {
                copy_slot(f, f - 1);
            }
        }
        const int frame0 = frame_ - 1;
        auto pause       = [&](int frame) {
            return pauses_.empty() ? 0.0f : pauses_[std::min(std::max(frame, 0), (int)pauses_.size() - 1)];
        };
        std::vector<float> batch((size_t)16 * 13 * kCells), audio((size_t)16 * 10 * kCoeffs), mix(16 * 16);
        std::vector<float> pred((size_t)16 * kLs), result((size_t)16 * kLs);
        const int last_slot = (int)(coeffs_.size() / kCoeffs) - 1;
        for (int f = 0; f < 16; ++f) {
            float* dst = &batch[(size_t)f * 13 * kCells];
            memcpy(dst, noise_.data(), kLs * sizeof(float));
            memcpy(dst + 4 * kCells, mask_lo_.data(), kCells * sizeof(float));
            memcpy(dst + 5 * kCells, &masked_lat[(size_t)f * kLs], kLs * sizeof(float));
            const bool closed = opt_.closed_ref && closed_ref_.size() == (size_t)kLs && pause(frame0 + f) >= 0.5f;
            memcpy(dst + 9 * kCells, closed ? closed_ref_.data() : &face_lat[(size_t)f * kLs], kLs * sizeof(float));
            memcpy(&result[(size_t)f * kLs], noise_.data(), kLs * sizeof(float));
            // two audio slots a video frame: ten of them around the frame
            const int slot = (frame0 + f) * 2;
            for (int j = 0; j < 10; ++j) {
                const int at = std::min(std::max(slot - 4 + j, 0), last_slot);
                memcpy(&audio[((size_t)f * 10 + j) * kCoeffs], &coeffs_[(size_t)at * kCoeffs], kCoeffs * sizeof(float));
            }
        }
        frame_ += kNew;
        shot_weights(masked_lat.data(), 16, mix.data());
        add_time("unet: inputs", began);

        began = now_ms();
        if (!unet_.run(dev_, batch.data(), audio.data(), (float)step_to_t(0), mix.data(), pred.data())) {
            return fail("cannot run the UNet");
        }
        add_time("unet: network", began);

        began = now_ms();
        for (int step = 0; step < kSteps; ++step) {
            scheduler_step(alphas_, result.data(), pred.data(), step, 16 * kLs);
        }
        if (carried) {
            // the first frames move towards what the call before made of the shared frame, less where
            // the picture has changed since
            const int fade          = 6;
            const float moved_scale = 0.3f;
            std::vector<float> diff(kLs), moved(kCells), gate(kCells);
            for (int i = 0; i < kLs; ++i) {
                diff[i] = carry_result_[i] - result[i];
            }
            for (int b = 1; b < fade; ++b) {
                const float w = 1.0f - b / (float)fade;
                float* dest   = &result[(size_t)b * kLs];
                for (int c = 0; c < kCells; ++c) {
                    float sum = 0;
                    for (int ch = 0; ch < 4; ++ch) {
                        const float d = dest[ch * kCells + c] - result[ch * kCells + c];
                        sum += d * d;
                    }
                    moved[c] = std::sqrt(sum / 4);
                }
                for (int y = 0; y < kLatent; ++y) {
                    for (int x = 0; x < kLatent; ++x) {
                        float most = 0;
                        for (int dy = -1; dy <= 1; ++dy) {
                            for (int dx = -1; dx <= 1; ++dx) {
                                most = std::max(most, moved[std::min(kLatent - 1, std::max(0, y + dy)) * kLatent +
                                                            std::min(kLatent - 1, std::max(0, x + dx))]);
                            }
                        }
                        const float r         = most / moved_scale;
                        gate[y * kLatent + x] = w / (1.0f + r * r);
                    }
                }
                for (int ch = 0; ch < 4; ++ch) {
                    for (int c = 0; c < kCells; ++c) {
                        dest[ch * kCells + c] += gate[c] * diff[ch * kCells + c];
                    }
                }
            }
        }
        has_carry_ = valid[15] != 0;
        if (has_carry_) {
            carry_face_.assign(&face_lat[(size_t)15 * kLs], &face_lat[(size_t)15 * kLs] + kLs);
            carry_masked_.assign(&masked_lat[(size_t)15 * kLs], &masked_lat[(size_t)15 * kLs] + kLs);
            carry_result_.assign(&result[(size_t)15 * kLs], &result[(size_t)15 * kLs] + kLs);
        }
        add_time("scheduler and overlap", began);

        std::vector<float> decoded((size_t)decoder_batch_ * 3 * px);
        std::vector<uint8_t> face_rgb(px * 3);
        if (opt_.batched) {
            began = now_ms();
            if (!decoder_.run(dev_, &result[kLs], decoded.data())) {
                return fail("cannot run the decoder");
            }
            add_time("decoder", began);
        }
        for (int i = 0; i < count; ++i) {
            const int b = i + 1;
            if (!valid[b]) {
                continue;
            }
            began               = now_ms();
            const float* planes = decoded.data();
            if (opt_.batched) {
                planes += (size_t)i * 3 * px;
            } else if (!decoder_.run(dev_, &result[(size_t)b * kLs], decoded.data())) {
                return fail("cannot run the decoder");
            }
            for (size_t p = 0; p < px; ++p) {
                face_rgb[p * 3]     = to_byte(planes[p] * 255.0f + 0.5f);
                face_rgb[p * 3 + 1] = to_byte(planes[px + p] * 255.0f + 0.5f);
                face_rgb[p * 3 + 2] = to_byte(planes[2 * px + p] * 255.0f + 0.5f);
            }
            add_time("decoder", began);
            if (!paste(frames[i], width, height, stride, bgr, face_rgb.data(), to_square[b])) {
                return false;
            }
        }
        add_time("whole call", began_all);
        return true;
    }

}  // namespace lsg
