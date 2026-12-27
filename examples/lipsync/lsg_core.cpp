#include "lsg_core.h"

#include "cs_ops.h"
#include "lsg_ops.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace lsg {

    double now_ms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    bool Device::open(const std::string& name) {
        backend = name.empty() ? ggml_backend_init_best() : ggml_backend_init_by_name(name.c_str(), nullptr);
        if (!backend) {
            fprintf(stderr, "lsg: no device %s\n", name.c_str());
            return false;
        }
        cpu     = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        kernels = cs_register_kernels(ggml_backend_get_device(backend)) +
                  lsg_register_kernels(ggml_backend_get_device(backend));
        fused   = !getenv("LSG_PLAIN") && lsg_bias_act_supported(backend);
        return cpu != nullptr;
    }

    void Device::close() {
        if (cpu) {
            ggml_backend_free(cpu);
        }
        if (backend) {
            ggml_backend_free(backend);
        }
        cpu = backend = nullptr;
    }

    bool Weights::load(const std::string& path, ggml_backend_t backend) {
        gguf_init_params params = {true, &meta};
        gguf                    = gguf_init_from_file(path.c_str(), params);
        if (!gguf) {
            fprintf(stderr, "lsg: cannot open %s\n", path.c_str());
            return false;
        }
        // An 8-bit tensor with a "<name>.w8" vector of step sizes (one for each slice of its highest
        // dimension) is a packed weight: the device gets it in half precision.
        const int64_t n = gguf_get_n_tensors(gguf);
        std::vector<int64_t> steps((size_t)n, -1);
        for (int64_t i = 0; i < n; ++i) {
            const char* name = gguf_get_tensor_name(gguf, i);
            ggml_tensor* t   = ggml_get_tensor(meta, name);
            if (t->type != GGML_TYPE_I8) {
                continue;
            }
            steps[(size_t)i] = gguf_find_tensor(gguf, (std::string(name) + ".w8").c_str());
            if (steps[(size_t)i] < 0) {
                continue;
            }
            t->type  = GGML_TYPE_F16;
            t->nb[0] = sizeof(ggml_fp16_t);
            for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                t->nb[d] = t->nb[d - 1] * (size_t)t->ne[d - 1];
            }
        }
        buffer = ggml_backend_alloc_ctx_tensors(meta, backend);
        if (!buffer) {
            fprintf(stderr, "lsg: cannot allocate the tensors of %s\n", path.c_str());
            return false;
        }
        ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) {
            return false;
        }
        const size_t data_offset = gguf_get_data_offset(gguf);
        auto read_at             = [&](int64_t i, void* to, size_t nbytes) {
#ifdef _WIN32
            _fseeki64(f, (int64_t)(data_offset + gguf_get_tensor_offset(gguf, i)), SEEK_SET);
#else
            fseeko(f, (off_t)(data_offset + gguf_get_tensor_offset(gguf, i)), SEEK_SET);
#endif
            return fread(to, 1, nbytes, f) == nbytes;
        };
        std::vector<uint8_t> staging;
        std::vector<float> step, row;
        std::vector<ggml_fp16_t> wide;
        bool ok = true;
        for (int64_t i = 0; i < n && ok; ++i) {
            const char* name = gguf_get_tensor_name(gguf, i);
            ggml_tensor* t   = ggml_get_tensor(meta, name);
            if (steps[(size_t)i] < 0) {
                const size_t nbytes = ggml_nbytes(t);
                staging.resize(nbytes);
                ok = read_at(i, staging.data(), nbytes);
                if (ok) {
                    ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
                }
            } else {
                const size_t count  = (size_t)ggml_nelements(t);
                const size_t slices = (size_t)ggml_nelements(ggml_get_tensor(meta, gguf_get_tensor_name(gguf, steps[(size_t)i])));
                const size_t each   = count / slices;
                staging.resize(count);
                step.resize(slices);
                wide.resize(count);
                row.resize(each);
                ok = read_at(i, staging.data(), count) && read_at(steps[(size_t)i], step.data(), slices * sizeof(float));
                for (size_t s = 0; s < slices && ok; ++s) {
                    const int8_t* q = (const int8_t*)staging.data() + s * each;
                    for (size_t j = 0; j < each; ++j) {
                        row[j] = (float)q[j] * step[s];
                    }
                    ggml_fp32_to_fp16_row(row.data(), wide.data() + s * each, (int64_t)each);
                }
                if (ok) {
                    ggml_backend_tensor_set(t, wide.data(), 0, count * sizeof(ggml_fp16_t));
                }
            }
            if (!ok) {
                fprintf(stderr, "lsg: short read for %s in %s\n", name, path.c_str());
            }
            tensors[name] = t;
        }
        fclose(f);
        return ok;
    }

    ggml_tensor* Weights::get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            fprintf(stderr, "lsg: missing tensor %s\n", name.c_str());
            exit(1);
        }
        return it->second;
    }

    std::string Weights::text(const char* key) const {
        const int64_t id = gguf_find_key(gguf, key);
        if (id < 0 || gguf_get_kv_type(gguf, id) != GGUF_TYPE_STRING) {
            return "";
        }
        return gguf_get_val_str(gguf, id);
    }

    void Weights::free() {
        if (buffer) {
            ggml_backend_buffer_free(buffer);
        }
        if (meta) {
            ggml_free(meta);
        }
        if (gguf) {
            gguf_free(gguf);
        }
        buffer = nullptr;
        meta   = nullptr;
        gguf   = nullptr;
        tensors.clear();
    }

    void Inputs::begin(int count) {
        ggml_init_params ip = {ggml_tensor_overhead() * (size_t)count, nullptr, true};
        ctx                 = ggml_init(ip);
    }

    ggml_tensor* Inputs::add(const char* name, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
        ggml_tensor* t = ggml_new_tensor_4d(ctx, type, ne0, ne1, ne2, ne3);
        ggml_set_name(t, name);
        return t;
    }

    bool Inputs::alloc(ggml_backend_t backend, bool constants) {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (buffer && constants) {
            ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        return buffer != nullptr;
    }

    void Inputs::free() {
        if (buffer) {
            ggml_backend_buffer_free(buffer);
        }
        if (ctx) {
            ggml_free(ctx);
        }
        buffer = nullptr;
        ctx    = nullptr;
    }

    void Graph::begin(int nodes) {
        size                = nodes;
        ggml_init_params cp = {ggml_tensor_overhead() * (size_t)nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true};
        ctx                 = ggml_init(cp);
        gf                  = ggml_new_graph_custom(ctx, nodes, false);
    }

    bool Graph::finish(const Device& dev, const std::vector<ggml_tensor*>& outputs, const char* what) {
        for (ggml_tensor* out : outputs) {
            ggml_set_output(out);
            ggml_build_forward_expand(gf, out);
        }
        int unsupported = 0;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor* node = ggml_graph_node(gf, i);
            if (!ggml_backend_supports_op(dev.backend, node) && unsupported++ < 8) {
                fprintf(stderr, "lsg: %s: %s (%s) [%lld %lld %lld %lld] is not supported on the device\n", what, ggml_op_desc(node),
                        node->name, (long long)node->ne[0], (long long)node->ne[1], (long long)node->ne[2], (long long)node->ne[3]);
            }
        }
        if (unsupported) {
            return false;
        }
        ggml_backend_t backends[2] = {dev.backend, dev.cpu};
        sched                      = ggml_backend_sched_new(backends, nullptr, 2, (size_t)size, false, false);
        if (!sched || !ggml_backend_sched_alloc_graph(sched, gf)) {
            fprintf(stderr, "lsg: %s: cannot allocate the graph\n", what);
            return false;
        }
        if (getenv("LSG_VERBOSE")) {
            int custom = 0;
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                custom += ggml_graph_node(gf, i)->op == GGML_OP_CUSTOM;
            }
            printf("%s: %d nodes (%d custom), %d splits, compute buffer %.1f MiB\n", what, ggml_graph_n_nodes(gf), custom,
                   ggml_backend_sched_get_n_splits(sched), ggml_backend_sched_get_buffer_size(sched, dev.backend) / 1048576.0);
        }
        return true;
    }

    bool Graph::compute(const Device& dev) {
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
        dev.sync();
        return true;
    }

    void Graph::free() {
        if (sched) {
            ggml_backend_sched_free(sched);
        }
        if (ctx) {
            ggml_free(ctx);
        }
        sched = nullptr;
        ctx   = nullptr;
        gf    = nullptr;
    }

    std::vector<float> read_f32(ggml_tensor* t) {
        std::vector<float> v((size_t)ggml_nelements(t));
        if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h(v.size());
            ggml_backend_tensor_get(t, h.data(), 0, ggml_nbytes(t));
            ggml_fp16_to_fp32_row(h.data(), v.data(), (int64_t)v.size());
        } else {
            GGML_ASSERT(t->type == GGML_TYPE_F32);
            ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
        }
        return v;
    }

    void write_f32(ggml_tensor* t, const float* data) {
        if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h((size_t)ggml_nelements(t));
            ggml_fp32_to_fp16_row(data, h.data(), (int64_t)h.size());
            ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
        } else {
            GGML_ASSERT(t->type == GGML_TYPE_F32);
            ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
        }
    }

    ggml_tensor* bias_act(ggml_context* ctx, const Device& dev, ggml_tensor* x, ggml_tensor* bias, ggml_tensor* skip, bool relu) {
        const bool plain_skip = !skip || (skip->type == GGML_TYPE_F32 && ggml_is_contiguous(skip) && ggml_are_same_shape(x, skip));
        if (dev.fused && x->type == GGML_TYPE_F32 && bias->type == GGML_TYPE_F32 && plain_skip) {
            return lsg_bias_act(ctx, x, bias, skip, relu);
        }
        x = ggml_add(ctx, x, ggml_reshape_4d(ctx, bias, 1, 1, bias->ne[0], 1));
        if (skip) {
            x = ggml_add(ctx, x, skip);
        }
        return relu ? ggml_relu(ctx, x) : x;
    }

    ggml_tensor* attention(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, int heads, bool flash_attn, bool exact_sums) {
        const int64_t C = q->ne[0], Lq = q->ne[1], N = q->ne[2], Lk = k->ne[1];
        const int64_t d   = C / heads;
        const float scale = 1.0f / std::sqrt((float)d);
        auto split        = [&](ggml_tensor* t, int64_t L) {
            t = ggml_view_4d(ctx, t, d, heads, L, N, t->nb[0] * d, t->nb[1], t->nb[2], 0);
            return ggml_permute(ctx, t, 0, 2, 1, 3);  // [d, L, heads, N]
        };
        q                = split(q, Lq);
        k                = split(k, Lk);
        v                = split(v, Lk);
        ggml_tensor* out = nullptr;
        if (flash_attn) {
            ggml_tensor* k16 = ggml_cast(ctx, k, GGML_TYPE_F16);
            ggml_tensor* v16 = ggml_cast(ctx, v, GGML_TYPE_F16);
            out              = ggml_flash_attn_ext(ctx, q, k16, v16, nullptr, scale, 0.0f, 0.0f);  // [d, heads, Lq, N]
            if (exact_sums) {
                ggml_prec_set_acc(out, GGML_PREC_F32);
            }
            if (!ggml_backend_supports_op(backend, out)) {
                out = ggml_flash_attn_ext(ctx, ggml_cast(ctx, q, GGML_TYPE_F32), k16, v16, nullptr, scale, 0.0f, 0.0f);
                if (exact_sums) {
                    ggml_prec_set_acc(out, GGML_PREC_F32);
                }
            }
            if (!ggml_backend_supports_op(backend, out)) {
                out = nullptr;
            }
        }
        if (!out) {
            ggml_tensor* kq = ggml_mul_mat(ctx, ggml_cont(ctx, k), ggml_cont(ctx, q));  // [Lk, Lq, heads, N]
            if (exact_sums) {
                ggml_prec_set_acc(kq, GGML_PREC_F32);
            }
            kq              = ggml_soft_max_ext(ctx, kq, nullptr, scale, 0.0f);
            ggml_tensor* vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 0, 2, 3));  // [Lk, d, heads, N]
            out             = ggml_mul_mat(ctx, vt, kq);                         // [d, Lq, heads, N]
            if (exact_sums) {
                ggml_prec_set_acc(out, GGML_PREC_F32);
            }
            out = ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3));
        }
        return ggml_reshape_3d(ctx, out, C, Lq, N);
    }

    ggml_tensor* part(ggml_context* ctx, ggml_tensor* t, int64_t C, int i) {
        return ggml_view_3d(ctx, t, C, t->ne[1], t->ne[2], t->nb[1], t->nb[2], (size_t)i * C * ggml_element_size(t));
    }

    bool read_host(const std::string& path, std::map<std::string, HostTensor>& out) {
        ggml_context* ctx       = nullptr;
        gguf_init_params params = {false, &ctx};
        gguf_context* gguf      = gguf_init_from_file(path.c_str(), params);
        if (!gguf) {
            fprintf(stderr, "lsg: cannot open %s\n", path.c_str());
            return false;
        }
        for (int64_t i = 0; i < gguf_get_n_tensors(gguf); ++i) {
            const char* name = gguf_get_tensor_name(gguf, i);
            ggml_tensor* t   = ggml_get_tensor(ctx, name);
            HostTensor& h    = out[name];
            for (int d = 0; d < 4; ++d) {
                h.ne[d] = t->ne[d];
            }
            h.data.resize((size_t)ggml_nelements(t));
            if (t->type == GGML_TYPE_F16) {
                ggml_fp16_to_fp32_row((const ggml_fp16_t*)t->data, h.data.data(), (int64_t)h.data.size());
            } else if (t->type == GGML_TYPE_F32) {
                memcpy(h.data.data(), t->data, ggml_nbytes(t));
            } else {
                fprintf(stderr, "lsg: %s in %s is neither single nor half precision\n", name, path.c_str());
                return false;
            }
        }
        gguf_free(gguf);
        ggml_free(ctx);
        return true;
    }

}  // namespace lsg
