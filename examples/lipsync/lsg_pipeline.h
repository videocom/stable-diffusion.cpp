#pragma once

#include "lsg_convnet.h"
#include "lsg_fixer.h"
#include "lsg_image.h"
#include "lsg_unet.h"
#include "lsg_whisper.h"

namespace lsg {

    struct PipelineOptions {
        std::string device;             // a ggml device name; empty: the best one
        std::string models;             // folder with face, vaeencoder, vaedecoder, whisper and pipeline .gguf
        std::string unet;               // the UNet's weights
        std::string fixer_full;         // the fixer's weights for the 448x320 window; empty: none
        std::string fixer_reduced;      // for the 336x240 window; empty: none
        int fixer_size         = 0;     // 0: by the width of the face, 1: the full window, 2: the reduced one
        bool closed_ref        = true;  // in a pause the reference is the source frame with the most closed mouth
        bool batched           = true;  // encode and decode the frames of a call in one run each
        float detect_threshold = 0.3f;
        float track_blend      = 0.5f;
        float track_iou        = 0.75f;
        float paste_full       = 0.5f;
        UNetOptions unet_options;
    };

    struct StepTime {
        std::string name;
        double ms = 0;
        int runs  = 0;
    };

    // The lip-sync pipeline with the one-run student: whole frames in, whole frames out, 15 new frames
    // a call. The first frame of a call's 16 is the last one of the call before, and the first frames
    // after it are blended towards what that call made of it.
    class Pipeline {
    public:
        static const int kNew = 15;

        bool open(const PipelineOptions& options);
        void close();

        // The sound the following frames are synced to: mono at 16 kHz. Sets the number of video frames
        // (25 a second) it lasts for and starts a new clip.
        bool set_audio(const float* samples, int count, int* frames);
        // Optional, after set_audio: how far each video frame lies in a pause, 0 to 1.
        void set_pauses(const float* weights, int count);
        // Up to 15 frames of three bytes a pixel, changed in place.
        bool process(uint8_t* const* frames, int count, int width, int height, int stride, bool bgr);

        const std::vector<StepTime>& times() const { return times_; }
        void reset_times() { times_.clear(); }
        const std::string& error() const { return error_; }
        const char* device_name() const { return dev_.backend ? ggml_backend_name(dev_.backend) : ""; }
        int fixer_window() const { return fixer_ ? fixer_w_ : 0; }

    private:
        struct Detection {
            float prob = 0, x0 = 0, y0 = 0, x1 = 0, y1 = 0;
            float marks[4][2] = {};
            bool valid() const { return x1 > x0 && y1 > y0; }
            double area() const { return (double)(x1 - x0) * (y1 - y0); }
        };

        bool fail(const std::string& what);
        void add_time(const char* name, double began);
        bool detect(const uint8_t* frame, int width, int height, int stride, bool bgr, Detection* out);
        void select_fixer(double face_width);
        bool paste(uint8_t* frame, int width, int height, int stride, bool bgr, const uint8_t* face, const Affine& face_to_square);
        void build_fixer_input(const uint8_t* face);
        bool run_fixer(uint8_t* frame, int stride, bool bgr, const Affine& face_to_square, int x0, int y0, int x1, int y1);

        PipelineOptions opt_;
        Device dev_;
        ConvNet face_, encoder_, decoder_;
        UNet unet_;
        Whisper whisper_;
        Fixer fixers_[2];
        bool has_fixer_[2] = {false, false};
        int face_w_ = 0, encoder_batch_ = 0, decoder_batch_ = 0;
        std::vector<float> mask_hi_, mask_lo_, noise_, mel_filters_, alphas_;
        std::vector<int16_t> mouth_alpha_;
        std::vector<StepTime> times_;
        std::string error_;

        // the clip
        std::vector<float> coeffs_;  // slots x 1920
        std::vector<float> pauses_;
        int frame_ = 0;
        Detection track_;
        std::vector<float> closed_ref_;
        float closed_score_ = 1e9f;
        bool has_carry_     = false;
        std::vector<float> carry_face_, carry_masked_, carry_result_;
        int fixer_by_size_ = -1;

        // the fixer picked for the frame in work
        Fixer* fixer_ = nullptr;
        int fixer_w_ = 0, fixer_h_ = 0, fixer_x0_ = 0, fixer_y0_ = 0, fixer_face_ = 0;
        std::vector<uint8_t> fixer_source_, fixer_pasted_, fixer_frame_;
        std::vector<float> fixer_rows_, fixer_in_, fixer_ref_, fixer_out_, fixer_alpha_;
        int fixer_alpha_for_ = 0;
    };

}  // namespace lsg
