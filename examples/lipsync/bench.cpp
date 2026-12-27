// Checks one network of the lip-sync pipeline against its reference output and times it.
//
//   lipsync-bench --net face|vaeencoder|vaedecoder|unet|whisper|fixer -m net.gguf -i net_io.gguf [-d DEVICE]
//                 [--batch N] [--warmup N] [--iters N] [--im2col] [--list]
//                 unet only: [--no-fused] [--acc-f32] [--act-f32] [--no-fa]

#include "lsg_convnet.h"
#include "lsg_fixer.h"
#include "lsg_unet.h"
#include "lsg_whisper.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

    struct Options {
        std::string net, model, io, device;
        int batch   = 0;  // 0: as many pictures as the reference has
        int warmup  = 5;
        int iters   = 50;
        bool im2col = false;
        lsg::UNetOptions unet;
    };

    double median(std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v[v.size() / 2];
    }

    void compare(const std::vector<float>& got, const std::vector<float>& ref) {
        double max_abs = 0, sum_abs = 0, ref_max = 0;
        size_t bad = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i])) {
                ++bad;
                continue;
            }
            const double d = std::fabs((double)got[i] - ref[i % ref.size()]);
            max_abs        = std::max(max_abs, d);
            sum_abs += d;
            ref_max = std::max(ref_max, (double)std::fabs(ref[i % ref.size()]));
        }
        printf("  against the reference: largest difference %.6g, mean %.6g (reference up to %.4g), not finite %zu\n", max_abs,
               sum_abs / (double)got.size(), ref_max, bad);
    }

    int bench_convnet(const Options& opt, const lsg::Device& dev) {
        std::map<std::string, lsg::HostTensor> io;
        if (!lsg::read_host(opt.io, io) || !io.count("input") || !io.count("output")) {
            return 1;
        }
        const lsg::HostTensor& x = io["input"];
        const lsg::HostTensor& y = io["output"];
        const int ref_batch      = (int)x.ne[3];
        const int batch          = opt.batch > 0 ? opt.batch : ref_batch;

        lsg::ConvNet net;
        const double t_load = lsg::now_ms();
        if (!net.load(dev, opt.model, opt.net.c_str()) ||
            !net.build(dev, (int)x.ne[0], (int)x.ne[1], (int)x.ne[2], batch, !opt.im2col)) {
            return 1;
        }
        std::vector<float> in(x.data.size() / (size_t)ref_batch * (size_t)batch);
        for (size_t i = 0; i < in.size(); ++i) {
            in[i] = x.data[i % x.data.size()];
        }
        std::vector<float> out(net.out_count());
        if (!net.run(dev, in.data(), out.data())) {
            return 1;
        }
        printf("%s on %s: input [%lld %lld %lld] x %d, weights %.2f MiB, load and first run %.0f ms\n", opt.net.c_str(),
               ggml_backend_name(dev.backend), (long long)x.ne[0], (long long)x.ne[1], (long long)x.ne[2], batch,
               net.w.bytes() / 1048576.0, lsg::now_ms() - t_load);
        compare(out, y.data);

        for (int i = 0; i < opt.warmup; ++i) {
            net.run(dev, in.data(), out.data());
        }
        std::vector<double> whole, compute;
        for (int i = 0; i < opt.iters; ++i) {
            double t0 = lsg::now_ms();
            net.run(dev, in.data(), out.data());
            whole.push_back(lsg::now_ms() - t0);
        }
        for (int i = 0; i < opt.iters; ++i) {
            double t0 = lsg::now_ms();
            net.g.compute(dev);
            compute.push_back(lsg::now_ms() - t0);
        }
        printf("  a run with the copies to and from the device: median %.3f ms, fastest %.3f ms; %.3f ms a picture\n", median(whole),
               *std::min_element(whole.begin(), whole.end()), median(whole) / batch);
        printf("  the network alone: median %.3f ms, fastest %.3f ms; %.3f ms a picture\n", median(compute),
               *std::min_element(compute.begin(), compute.end()), median(compute) / batch);
        compare(out, y.data);
        net.free();
        return 0;
    }

    int bench_unet(const Options& opt, const lsg::Device& dev) {
        std::map<std::string, lsg::HostTensor> io;
        if (!lsg::read_host(opt.io, io)) {
            return 1;
        }
        for (const char* name : {"latents", "audio", "timestep", "mix", "output"}) {
            if (!io.count(name)) {
                fprintf(stderr, "%s has no %s\n", opt.io.c_str(), name);
                return 1;
            }
        }
        const int F = lsg::UNet::kFrames;
        std::vector<float> masked((size_t)F * 4 * 32 * 32), mix((size_t)F * F);
        for (int f = 0; f < F; ++f) {
            std::copy_n(io["latents"].data.begin() + ((size_t)f * 13 + 5) * 1024, 4 * 1024, masked.begin() + (size_t)f * 4 * 1024);
        }
        lsg::shot_weights(masked.data(), F, mix.data());
        double mix_diff = 0;
        for (size_t i = 0; i < mix.size(); ++i) {
            mix_diff = std::max(mix_diff, (double)std::fabs(mix[i] - io["mix"].data[i]));
        }

        lsg::UNet net;
        lsg::UNetOptions uo = opt.unet;
        uo.direct_conv      = !opt.im2col;
        double t0           = lsg::now_ms();
        if (!net.load(dev, opt.model)) {
            return 1;
        }
        const double t_load = lsg::now_ms() - t0;
        t0                  = lsg::now_ms();
        if (!net.build(dev, uo)) {
            return 1;
        }
        const double t_build = lsg::now_ms() - t0;
        std::vector<float> out(net.g.gf ? (size_t)ggml_nelements(net.output) : 0);
        const float t = io["timestep"].data[0];
        t0            = lsg::now_ms();
        if (!net.run(dev, io["latents"].data.data(), io["audio"].data.data(), t, mix.data(), out.data())) {
            return 1;
        }
        printf("unet on %s: weights %.0f MiB, load %.1f s, graph %.0f ms, first run %.0f ms, kernels %d, fused %d, hidden %s\n",
               ggml_backend_name(dev.backend), net.w.bytes() / 1048576.0, t_load / 1000.0, t_build, lsg::now_ms() - t0, dev.kernels,
               uo.fused, ggml_type_name(net.hidden));
        printf("  shot weights against the reference's: largest difference %.3g\n", mix_diff);
        compare(out, io["output"].data);

        for (int i = 0; i < opt.warmup; ++i) {
            net.g.compute(dev);
        }
        std::vector<double> whole, compute;
        for (int i = 0; i < opt.iters; ++i) {
            t0 = lsg::now_ms();
            net.g.compute(dev);
            compute.push_back(lsg::now_ms() - t0);
        }
        for (int i = 0; i < opt.iters; ++i) {
            t0 = lsg::now_ms();
            net.run(dev, io["latents"].data.data(), io["audio"].data.data(), t, mix.data(), out.data());
            whole.push_back(lsg::now_ms() - t0);
        }
        printf("  the network alone, a call of %d frames: median %.2f ms, fastest %.2f ms; %.3f ms a frame\n", F, median(compute),
               *std::min_element(compute.begin(), compute.end()), median(compute) / F);
        printf("  with the copies to and from the device: median %.2f ms, fastest %.2f ms\n", median(whole),
               *std::min_element(whole.begin(), whole.end()));
        compare(out, io["output"].data);
        net.free();
        return 0;
    }

    int bench_whisper(const Options& opt, const lsg::Device& dev) {
        std::map<std::string, lsg::HostTensor> io;
        if (!lsg::read_host(opt.io, io) || !io.count("input") || !io.count("output")) {
            return 1;
        }
        lsg::Whisper net;
        double t0 = lsg::now_ms();
        if (!net.load(dev, opt.model) || !net.build(dev, opt.unet.flash_attn)) {
            return 1;
        }
        std::vector<float> out((size_t)ggml_nelements(net.output));
        if (!net.run(dev, io["input"].data.data(), out.data())) {
            return 1;
        }
        printf("whisper on %s: weights %.1f MiB, load and first run %.0f ms\n", ggml_backend_name(dev.backend),
               net.w.bytes() / 1048576.0, lsg::now_ms() - t0);
        compare(out, io["output"].data);
        for (int i = 0; i < opt.warmup; ++i) {
            net.run(dev, io["input"].data.data(), out.data());
        }
        std::vector<double> whole;
        for (int i = 0; i < opt.iters; ++i) {
            t0 = lsg::now_ms();
            net.run(dev, io["input"].data.data(), out.data());
            whole.push_back(lsg::now_ms() - t0);
        }
        printf("  a run on 30 seconds of sound, with the copies: median %.2f ms, fastest %.2f ms\n", median(whole),
               *std::min_element(whole.begin(), whole.end()));
        compare(out, io["output"].data);
        const std::vector<float>& ref = io["output"].data;
        for (int s = 0; s < lsg::Whisper::kStates; ++s) {
            double worst = 0, sum = 0, size = 0, worst_ref = 0;
            for (int t = 0; t < lsg::Whisper::kTokens; ++t) {
                for (int c = 0; c < lsg::Whisper::kDim; ++c) {
                    const size_t i = ((size_t)t * lsg::Whisper::kStates + s) * lsg::Whisper::kDim + c;
                    const double d = std::fabs((double)out[i] - ref[i]);
                    if (d > worst) {
                        worst     = d;
                        worst_ref = ref[i];
                    }
                    sum += d;
                    size += std::fabs(ref[i]);
                }
            }
            const double n = (double)lsg::Whisper::kTokens * lsg::Whisper::kDim;
            printf("  hidden state %d: mean difference %.5f of mean size %.4f, largest %.4f at a value of %.2f\n", s, sum / n, size / n,
                   worst, worst_ref);
        }
        net.free();
        return 0;
    }

    // (3, H, W) pictures in 0..1 are compared in grey levels.
    void compare_grey(const char* what, const std::vector<float>& got, const std::vector<float>& ref, double unit) {
        double max_abs = 0, sum_abs = 0;
        size_t bad = 0;
        for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
            if (!std::isfinite(got[i])) {
                ++bad;
                continue;
            }
            const double d = std::fabs((double)got[i] - ref[i]) * unit;
            max_abs        = std::max(max_abs, d);
            sum_abs += d;
        }
        printf("  %-8s largest difference %.4f, mean %.5f, not finite %zu\n", what, max_abs, sum_abs / (double)got.size(), bad);
    }

    int bench_fixer(const Options& opt, const lsg::Device& dev) {
        std::map<std::string, lsg::HostTensor> io;
        if (!lsg::read_host(opt.io, io) || !io.count("x") || !io.count("ref") || !io.count("out")) {
            return 1;
        }
        const lsg::HostTensor& x = io["x"];
        lsg::Fixer net;
        const double t_load = lsg::now_ms();
        if (!net.load(dev, opt.model) || !net.build(dev, (int)x.ne[0], (int)x.ne[1], true)) {
            return 1;
        }
        std::vector<float> out(x.data.size());
        if (!net.run(dev, x.data.data(), io["ref"].data.data(), out.data())) {
            return 1;
        }
        printf("fixer on %s: window %lldx%lld, weights %.2f MiB, load and first run %.0f ms, %d kernels\n",
               ggml_backend_name(dev.backend), (long long)x.ne[0], (long long)x.ne[1], net.w.bytes() / 1048576.0,
               lsg::now_ms() - t_load, dev.kernels);
        printf("  against PyTorch in single precision (pictures in grey levels, the offset in pixels):\n");
        compare_grey("out", out, io["out"].data, 255.0);
        const std::map<std::string, double> units = {{"offset", 1.0}, {"share", 1.0}, {"there", 255.0}, {"before", 255.0}, {"gap", 1.0}, {"use", 1.0}};
        for (const auto& tap : net.taps) {
            if (io.count(tap.first)) {
                compare_grey(tap.first.c_str(), lsg::read_f32(tap.second), io[tap.first].data, units.at(tap.first));
            }
        }

        if (!net.build(dev, (int)x.ne[0], (int)x.ne[1], false)) {
            return 1;
        }
        for (int i = 0; i < opt.warmup; ++i) {
            net.run(dev, x.data.data(), io["ref"].data.data(), out.data());
        }
        std::vector<double> whole, compute;
        for (int i = 0; i < opt.iters; ++i) {
            const double t0 = lsg::now_ms();
            ggml_backend_tensor_set(net.x, x.data.data(), 0, ggml_nbytes(net.x));
            ggml_backend_tensor_set(net.ref, io["ref"].data.data(), 0, ggml_nbytes(net.ref));
            const double t1 = lsg::now_ms();
            if (!net.g.compute(dev)) {
                return 1;
            }
            const double t2 = lsg::now_ms();
            ggml_backend_tensor_get(net.output, out.data(), 0, ggml_nbytes(net.output));
            whole.push_back(lsg::now_ms() - t0);
            compute.push_back(t2 - t1);
        }
        compare_grey("out", out, io["out"].data, 255.0);
        std::vector<double> sorted = compute;
        std::sort(sorted.begin(), sorted.end());
        printf("  one window: %.2f ms (median of %d, fastest %.2f), %.2f ms with the copies to and from the device\n",
               median(compute), opt.iters, sorted.front(), median(whole));
        net.free();
        return 0;
    }

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    bool list = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next           = [&]() -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s needs a value\n", a.c_str());
                exit(1);
            }
            return argv[++i];
        };
        if (a == "--net")
            opt.net = next();
        else if (a == "-m")
            opt.model = next();
        else if (a == "-i")
            opt.io = next();
        else if (a == "-d")
            opt.device = next();
        else if (a == "--batch")
            opt.batch = std::stoi(next());
        else if (a == "--warmup")
            opt.warmup = std::stoi(next());
        else if (a == "--iters")
            opt.iters = std::stoi(next());
        else if (a == "--im2col")
            opt.im2col = true;
        else if (a == "--no-fused")
            opt.unet.fused = false;
        else if (a == "--acc-f32")
            opt.unet.acc_f16 = false;
        else if (a == "--act-f32")
            opt.unet.act_f16 = false;
        else if (a == "--no-fa")
            opt.unet.flash_attn = false;
        else if (a == "--list")
            list = true;
        else {
            fprintf(stderr, "unknown option %s\n", a.c_str());
            return 1;
        }
    }
    if (list) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            printf("%s: %s\n", ggml_backend_dev_name(d), ggml_backend_dev_description(d));
        }
        return 0;
    }
    lsg::Device dev;
    if (!dev.open(opt.device)) {
        return 1;
    }
    int result = 1;
    if (opt.net == "face" || opt.net == "vaeencoder" || opt.net == "vaedecoder") {
        result = bench_convnet(opt, dev);
    } else if (opt.net == "unet") {
        result = bench_unet(opt, dev);
    } else if (opt.net == "whisper") {
        result = bench_whisper(opt, dev);
    } else if (opt.net == "fixer") {
        result = bench_fixer(opt, dev);
    } else {
        fprintf(stderr, "unknown network %s\n", opt.net.c_str());
    }
    dev.close();
    return result;
}
