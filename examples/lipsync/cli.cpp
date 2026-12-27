// Runs the lip-sync pipeline of lipsync_ggml on a clip and prints where the time goes.
//
//   lipsync-cli --models DIR --video frames.bgr --size WxH --audio sound.s16 [--out result.bgr]
//               [-d DEVICE] [--unet FILE] [--fixer-full FILE] [--fixer-reduced FILE]
//               [--fixer-size auto|full|reduced] [--frames N] [--warm-seconds S] [--pauses FILE]
//               [--no-batch] [--no-kernels] [--list]
//
// frames.bgr holds the frames one after another, three bytes a pixel, blue first. sound.s16 is mono
// at 16 kHz in 16-bit samples. pauses is one float per video frame. The clip is run once (or for
// --warm-seconds) before the run that is timed and written.

#include "lipsync_ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

    double now_ms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    bool read_file(const std::string& path, std::vector<uint8_t>& data, size_t limit) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) {
            fprintf(stderr, "cannot open %s\n", path.c_str());
            return false;
        }
        fseek(f, 0, SEEK_END);
#ifdef _WIN32
        const long long size = _ftelli64(f);
#else
        const long long size = ftell(f);
#endif
        fseek(f, 0, SEEK_SET);
        data.resize(limit ? std::min<size_t>(limit, (size_t)size) : (size_t)size);
        const size_t got = fread(data.data(), 1, data.size(), f);
        fclose(f);
        return got == data.size();
    }

}  // namespace

int main(int argc, char** argv) {
    lsg_options options;
    lsg_default_options(&options);
    std::string video, audio, out, pauses_file, size;
    int max_frames      = 0;
    double warm_seconds = 0;
    bool list           = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next           = [&]() -> const char* {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s needs a value\n", a.c_str());
                exit(1);
            }
            return argv[++i];
        };
        if (a == "--models")
            options.models = next();
        else if (a == "-d")
            options.device = next();
        else if (a == "--unet")
            options.unet = next();
        else if (a == "--fixer-full")
            options.fixer_full = next();
        else if (a == "--fixer-reduced")
            options.fixer_reduced = next();
        else if (a == "--fixer-size") {
            const std::string v = next();
            options.fixer_size  = v == "full" ? LSG_FIXER_FULL : v == "reduced" ? LSG_FIXER_REDUCED
                                                                                : LSG_FIXER_AUTO;
        } else if (a == "--video")
            video = next();
        else if (a == "--size")
            size = next();
        else if (a == "--audio")
            audio = next();
        else if (a == "--out")
            out = next();
        else if (a == "--pauses")
            pauses_file = next();
        else if (a == "--frames")
            max_frames = atoi(next());
        else if (a == "--warm-seconds")
            warm_seconds = atof(next());
        else if (a == "--no-batch")
            options.batched = 0;
        else if (a == "--no-kernels")
            options.unet_kernels = 0;
        else if (a == "--list")
            list = true;
        else {
            fprintf(stderr, "unknown option %s\n", a.c_str());
            return 1;
        }
    }
    if (list) {
        for (int i = 0; i < lsg_device_count(); ++i) {
            printf("%s: %s\n", lsg_device_name(i), lsg_device_description(i));
        }
        return 0;
    }
    int width = 0, height = 0;
    if (sscanf(size.c_str(), "%dx%d", &width, &height) != 2 || width < 64 || height < 64 || video.empty() || audio.empty() ||
        !options.models) {
        fprintf(stderr, "--models, --video, --size WxH and --audio are needed\n");
        return 1;
    }

    const size_t frame_bytes = (size_t)width * height * 3;
    std::vector<uint8_t> source, sound_bytes;
    if (!read_file(video, source, max_frames > 0 ? frame_bytes * (size_t)max_frames : 0) || !read_file(audio, sound_bytes, 0)) {
        return 1;
    }
    std::vector<float> samples(sound_bytes.size() / 2);
    const int16_t* pcm = reinterpret_cast<const int16_t*>(sound_bytes.data());
    for (size_t i = 0; i < samples.size(); ++i) {
        samples[i] = pcm[i] / 32767.0f;
    }
    std::vector<float> pauses;
    if (!pauses_file.empty()) {
        std::vector<uint8_t> raw;
        if (!read_file(pauses_file, raw, 0)) {
            return 1;
        }
        pauses.assign(reinterpret_cast<const float*>(raw.data()), reinterpret_cast<const float*>(raw.data()) + raw.size() / 4);
    }

    char error[512] = "";
    double began    = now_ms();
    lsg_pipeline* p = lsg_open(&options, error, sizeof(error));
    if (!p) {
        fprintf(stderr, "lsg_open: %s\n", error);
        return 1;
    }
    printf("device %s, networks loaded and built in %.0f ms\n", lsg_device(p), now_ms() - began);

    int frames = (int)(source.size() / frame_bytes);
    std::vector<uint8_t> work;
    std::vector<double> calls;
    auto run_clip = [&](bool timed) {
        int sound_frames = 0;
        const double t0  = now_ms();
        if (!lsg_set_audio(p, samples.data(), (int)samples.size(), &sound_frames)) {
            return false;
        }
        if (timed) {
            printf("audio features: %.0f ms for %.1f s of sound, %d video frames\n", now_ms() - t0, samples.size() / 16000.0,
                   sound_frames);
        }
        if (!pauses.empty()) {
            lsg_set_pauses(p, pauses.data(), (int)pauses.size());
        }
        frames = std::min(frames, sound_frames);
        work.assign(source.begin(), source.begin() + (size_t)frames * frame_bytes);
        for (int start = 0; start < frames; start += 15) {
            const int count = std::min(15, frames - start);
            uint8_t* rows[15];
            for (int i = 0; i < count; ++i) {
                rows[i] = work.data() + (size_t)(start + i) * frame_bytes;
            }
            const double c0 = now_ms();
            if (!lsg_process(p, rows, count, width, height, width * 3, 1)) {
                return false;
            }
            if (timed && count == 15) {
                calls.push_back(now_ms() - c0);
            }
        }
        return true;
    };

    began    = now_ms();
    int warm = 0;
    do {
        if (!run_clip(false)) {
            fprintf(stderr, "warm-up: %s\n", lsg_error(p));
            return 1;
        }
        ++warm;
    } while (now_ms() - began < warm_seconds * 1000.0);
    printf("warm-up: the clip %d time(s) in %.1f s\n", warm, (now_ms() - began) / 1000.0);

    lsg_reset_steps(p);
    if (!run_clip(true)) {
        fprintf(stderr, "%s\n", lsg_error(p));
        return 1;
    }
    std::sort(calls.begin(), calls.end());
    const double median = calls.empty() ? 0.0 : calls[calls.size() / 2];
    printf("%d frames of %dx%d in calls of 15: median call %.1f ms = %.2f ms a frame (fastest %.1f, slowest %.1f)\n", frames, width,
           height, median, median / 15.0, calls.empty() ? 0.0 : calls.front(), calls.empty() ? 0.0 : calls.back());
    printf("%-24s %12s %10s\n", "step", "ms a frame", "runs");
    for (int i = 0; i < lsg_step_count(p); ++i) {
        const std::string name = lsg_step_name(p, i);
        const bool once        = name.rfind("audio", 0) == 0;
        printf("%-24s %12.3f %10d%s\n", name.c_str(), lsg_step_ms(p, i) / (once ? 1 : frames), lsg_step_runs(p, i),
               once ? "   (ms a clip)" : "");
    }
    if (!out.empty()) {
        FILE* f = fopen(out.c_str(), "wb");
        if (!f || fwrite(work.data(), 1, work.size(), f) != work.size()) {
            fprintf(stderr, "cannot write %s\n", out.c_str());
            return 1;
        }
        fclose(f);
    }
    lsg_close(p);
    return 0;
}
