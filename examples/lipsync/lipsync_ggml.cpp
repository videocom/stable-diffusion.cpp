#include "lipsync_ggml.h"

#include "lsg_pipeline.h"

#include <cstdio>

struct lsg_pipeline {
    lsg::Pipeline p;
};

void lsg_default_options(lsg_options* options) {
    *options              = {};
    options->closed_ref   = 1;
    options->batched      = 1;
    options->unet_kernels = 1;
}

int lsg_device_count(void) {
    return (int)ggml_backend_dev_count();
}

const char* lsg_device_name(int index) {
    return index >= 0 && index < lsg_device_count() ? ggml_backend_dev_name(ggml_backend_dev_get((size_t)index)) : "";
}

const char* lsg_device_description(int index) {
    return index >= 0 && index < lsg_device_count() ? ggml_backend_dev_description(ggml_backend_dev_get((size_t)index)) : "";
}

lsg_pipeline* lsg_open(const lsg_options* options, char* error, int error_size) {
    auto text = [](const char* s) { return std::string(s ? s : ""); };
    lsg::PipelineOptions o;
    o.device             = text(options->device);
    o.models             = text(options->models);
    o.unet               = text(options->unet);
    o.fixer_full         = text(options->fixer_full);
    o.fixer_reduced      = text(options->fixer_reduced);
    o.fixer_size         = options->fixer_size;
    o.closed_ref         = options->closed_ref != 0;
    o.batched            = options->batched != 0;
    o.unet_options.fused = options->unet_kernels != 0;
    lsg_pipeline* handle = new lsg_pipeline;
    if (!handle->p.open(o)) {
        if (error && error_size > 0) {
            snprintf(error, (size_t)error_size, "%s", handle->p.error().c_str());
        }
        handle->p.close();
        delete handle;
        return nullptr;
    }
    return handle;
}

void lsg_close(lsg_pipeline* pipeline) {
    if (pipeline) {
        pipeline->p.close();
        delete pipeline;
    }
}

const char* lsg_error(const lsg_pipeline* pipeline) {
    return pipeline->p.error().c_str();
}

const char* lsg_device(const lsg_pipeline* pipeline) {
    return pipeline->p.device_name();
}

int lsg_set_audio(lsg_pipeline* pipeline, const float* samples, int count, int* frames) {
    return pipeline->p.set_audio(samples, count, frames) ? 1 : 0;
}

int lsg_set_pauses(lsg_pipeline* pipeline, const float* weights, int count) {
    pipeline->p.set_pauses(weights, count);
    return 1;
}

int lsg_process(lsg_pipeline* pipeline, uint8_t* const* frames, int count, int width, int height, int stride, int bgr) {
    return pipeline->p.process(frames, count, width, height, stride, bgr != 0) ? 1 : 0;
}

int lsg_step_count(const lsg_pipeline* pipeline) {
    return (int)pipeline->p.times().size();
}

const char* lsg_step_name(const lsg_pipeline* pipeline, int index) {
    return pipeline->p.times()[(size_t)index].name.c_str();
}

double lsg_step_ms(const lsg_pipeline* pipeline, int index) {
    return pipeline->p.times()[(size_t)index].ms;
}

int lsg_step_runs(const lsg_pipeline* pipeline, int index) {
    return pipeline->p.times()[(size_t)index].runs;
}

void lsg_reset_steps(lsg_pipeline* pipeline) {
    pipeline->p.reset_times();
}
