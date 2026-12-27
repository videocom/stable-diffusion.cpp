#ifndef LIPSYNC_GGML_H
#define LIPSYNC_GGML_H

// The lip-sync pipeline on ggml as a library with a plain C interface: whole video frames and the
// new sound in, the frames with the mouth redrawn out.
//
//   lsg_options options;
//   lsg_default_options(&options);
//   options.models = "...";                       // the folder with the .gguf files
//   lsg_pipeline* p = lsg_open(&options, error, sizeof(error));
//   lsg_set_audio(p, samples, count, &frames);    // mono, 16 kHz, -1..1
//   lsg_process(p, pointers, 15, width, height, stride, 1);   // again for every 15 frames, in order
//   lsg_close(p);
//
// One pipeline is used from one thread at a time.

#include <stdint.h>

#if defined(_WIN32)
#if defined(LSG_BUILD)
#define LSG_API __declspec(dllexport)
#else
#define LSG_API __declspec(dllimport)
#endif
#else
#define LSG_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lsg_pipeline lsg_pipeline;

enum lsg_fixer_size {
    LSG_FIXER_AUTO    = 0,  // by the width of the face in the frame
    LSG_FIXER_FULL    = 1,  // the 448x320 window
    LSG_FIXER_REDUCED = 2,  // the 336x240 window
};

typedef struct lsg_options {
    const char* device;         // a name from lsg_device_name; NULL: the best device
    const char* models;         // folder with face, vaeencoder, vaedecoder, whisper, unet_s1 and pipeline .gguf
    const char* unet;           // another file for the UNet's weights, or NULL
    const char* fixer_full;     // the fixer's weights for the 448x320 window, or NULL for none
    const char* fixer_reduced;  // the fixer's weights for the 336x240 window, or NULL for none
    int fixer_size;             // lsg_fixer_size
    int closed_ref;             // 1: in a pause the reference is the source frame with the most closed mouth
    int batched;                // 1: the frames of a call go through encoder and decoder in one run each
    int unet_kernels;           // 1: the UNet uses the fused kernels where the device has them
} lsg_options;

LSG_API void lsg_default_options(lsg_options* options);

LSG_API int lsg_device_count(void);
LSG_API const char* lsg_device_name(int index);
LSG_API const char* lsg_device_description(int index);

// NULL on failure, with the reason in error.
LSG_API lsg_pipeline* lsg_open(const lsg_options* options, char* error, int error_size);
LSG_API void lsg_close(lsg_pipeline* pipeline);

// The functions below return 1 on success and 0 on failure; lsg_error says why.
LSG_API const char* lsg_error(const lsg_pipeline* pipeline);
LSG_API const char* lsg_device(const lsg_pipeline* pipeline);

// Starts a new clip. frames receives the number of video frames (25 a second) the sound lasts for.
LSG_API int lsg_set_audio(lsg_pipeline* pipeline, const float* samples, int count, int* frames);
// Optional, after lsg_set_audio: how far each video frame lies in a pause of the speech, 0 to 1.
LSG_API int lsg_set_pauses(lsg_pipeline* pipeline, const float* weights, int count);
// The next 1 to 15 frames of the clip, three bytes a pixel (bgr 1: blue first), changed in place.
// Every call but the last of a clip takes 15.
LSG_API int lsg_process(lsg_pipeline* pipeline, uint8_t* const* frames, int count, int width, int height, int stride, int bgr);

// Where the time went since the last lsg_reset_steps, step by step.
LSG_API int lsg_step_count(const lsg_pipeline* pipeline);
LSG_API const char* lsg_step_name(const lsg_pipeline* pipeline, int index);
LSG_API double lsg_step_ms(const lsg_pipeline* pipeline, int index);
LSG_API int lsg_step_runs(const lsg_pipeline* pipeline, int index);
LSG_API void lsg_reset_steps(lsg_pipeline* pipeline);

#ifdef __cplusplus
}
#endif

#endif
