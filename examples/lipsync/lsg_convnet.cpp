#include "lsg_convnet.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace lsg {

    bool ConvNet::load(const Device& dev, const std::string& path, const char* what) {
        name = what;
        return w.load(path, dev.backend);
    }

    namespace {

        // ONNX SAME_UPPER: the output has ceil(in / stride) cells and the odd cell of padding goes to the end.
        void same_upper(int64_t in, int k, int stride, int* begin, int* end) {
            const int64_t out   = (in + stride - 1) / stride;
            const int64_t total = std::max<int64_t>((out - 1) * stride + k - in, 0);
            *begin              = (int)(total / 2);
            *end                = (int)(total - total / 2);
        }

    }  // namespace

    bool ConvNet::build(const Device& dev, int width, int height, int channels, int batch, bool direct_conv) {
        g.free();
        in.free();
        in.begin(1);
        input = in.add("input", GGML_TYPE_F32, width, height, channels, batch);
        if (!in.alloc(dev.backend)) {
            return false;
        }

        const std::string program = w.text("program");
        if (program.empty()) {
            fprintf(stderr, "lsg: %s has no program\n", name.c_str());
            return false;
        }
        g.begin(1024);
        ggml_context* ctx = g.ctx;
        std::map<std::string, ggml_tensor*> t;

        // A convolution's bias waits for the layers that read it: a sum with another map and a ReLU
        // join it in one pass, as long as each result has a single reader.
        struct Open {
            ggml_tensor* x;
            ggml_tensor* bias;
            ggml_tensor* skip;
        };
        std::map<std::string, Open> open;
        std::map<std::string, int> readers;
        {
            std::istringstream scan(program);
            std::string l;
            while (std::getline(scan, l)) {
                std::istringstream s(l);
                std::string op, out, a, b;
                s >> op >> out >> a >> b;
                if (op == "output") {
                    readers[out] += 2;
                } else if (op == "add" || op == "cat") {
                    ++readers[a];
                    ++readers[b];
                } else if (op != "input") {
                    ++readers[a];
                }
            }
        }
        auto at = [&](const std::string& id) {
            auto pending = open.find(id);
            if (pending != open.end()) {
                t[id] = bias_act(ctx, dev, pending->second.x, pending->second.bias, pending->second.skip, false);
                open.erase(pending);
            }
            auto it = t.find(id);
            if (it == t.end()) {
                fprintf(stderr, "lsg: %s: %s is used before it is made\n", name.c_str(), id.c_str());
                exit(1);
            }
            return it->second;
        };

        output = nullptr;
        std::istringstream lines(program);
        std::string line;
        while (std::getline(lines, line)) {
            std::istringstream s(line);
            std::string op, out, a, b;
            s >> op >> out;
            if (op == "input") {
                t[out] = input;
            } else if (op == "output") {
                output = at(out);
            } else if (op == "conv") {
                std::string wn, bn;
                int stride, pt, pl, pb, pr;
                s >> a >> wn >> bn >> stride >> pt >> pl >> pb >> pr;
                ggml_tensor* x  = at(a);
                ggml_tensor* wt = w.get(wn);
                if (pt < 0) {
                    same_upper(x->ne[0], (int)wt->ne[0], stride, &pl, &pr);
                    same_upper(x->ne[1], (int)wt->ne[1], stride, &pt, &pb);
                }
                int p0 = pl, p1 = pt;
                if (pl != pr || pt != pb) {
                    x  = ggml_pad_ext(ctx, x, pl, pr, pt, pb, 0, 0, 0, 0);
                    p0 = p1 = 0;
                }
                x = direct_conv ? ggml_conv_2d_direct(ctx, wt, x, stride, stride, p0, p1, 1, 1)
                                : ggml_conv_2d(ctx, wt, x, stride, stride, p0, p1, 1, 1);
                if (bn == "-") {
                    t[out] = x;
                } else if (readers[out] == 1) {
                    open[out] = {x, w.get(bn), nullptr};
                } else {
                    t[out] = bias_act(ctx, dev, x, w.get(bn), nullptr, false);
                }
            } else if (op == "relu") {
                s >> a;
                auto pending = open.find(a);
                if (pending != open.end()) {
                    t[out] = bias_act(ctx, dev, pending->second.x, pending->second.bias, pending->second.skip, true);
                    open.erase(pending);
                } else {
                    t[out] = ggml_relu(ctx, at(a));
                }
            } else if (op == "tanh") {
                s >> a;
                t[out] = ggml_tanh(ctx, at(a));
            } else if (op == "add") {
                s >> a >> b;
                if (!open.count(a) || open[a].skip) {
                    std::swap(a, b);
                }
                auto pending = open.find(a);
                if (pending != open.end() && !pending->second.skip) {
                    const Open joined = {pending->second.x, pending->second.bias, at(b)};
                    open.erase(pending);
                    if (readers[out] == 1) {
                        open[out] = joined;
                    } else {
                        t[out] = bias_act(ctx, dev, joined.x, joined.bias, joined.skip, false);
                    }
                } else {
                    t[out] = ggml_add(ctx, at(a), at(b));
                }
            } else if (op == "cat") {
                s >> a >> b;
                t[out] = ggml_concat(ctx, at(a), at(b), 2);
            } else if (op == "pool") {
                s >> a;
                ggml_tensor* x = at(a);
                // SAME_UPPER leaves the padding out of the maximum. The networks pool values that have
                // been through a ReLU, so a zero column or row gives the same result.
                if ((x->ne[0] | x->ne[1]) & 1) {
                    x = ggml_pad(ctx, x, (int)(x->ne[0] & 1), (int)(x->ne[1] & 1), 0, 0);
                }
                t[out] = ggml_pool_2d(ctx, x, GGML_OP_POOL_MAX, 2, 2, 2, 2, 0, 0);
            } else if (op == "up2") {
                s >> a;
                t[out] = ggml_upscale(ctx, at(a), 2, GGML_SCALE_MODE_NEAREST);
            } else if (op == "scale") {
                float f;
                s >> a >> f;
                t[out] = ggml_scale(ctx, at(a), f);
            } else if (!op.empty()) {
                fprintf(stderr, "lsg: %s: unknown layer %s\n", name.c_str(), op.c_str());
                return false;
            }
        }
        if (!output) {
            return false;
        }
        return g.finish(dev, {output}, name.c_str());
    }

    bool ConvNet::run(const Device& dev, const float* in_data, float* out_data) {
        ggml_backend_tensor_set(input, in_data, 0, ggml_nbytes(input));
        if (!g.compute(dev)) {
            return false;
        }
        ggml_backend_tensor_get(output, out_data, 0, ggml_nbytes(output));
        return true;
    }

    void ConvNet::free() {
        g.free();
        in.free();
        w.free();
        input = output = nullptr;
    }

}  // namespace lsg
