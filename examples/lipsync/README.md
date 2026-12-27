# lipsync: a lip-sync pipeline on ggml

An experiment: the whole lip-sync pipeline as one library with a plain C interface, on ggml's
Vulkan backend. Whole video frames and the new sound go in, the frames with the mouth redrawn come
out, and the library reports the time of every step.

Steps: face detector, cut-out of the face (256x256), TAESD encoder, sound features (log-mel and
the Whisper tiny encoder), a one-run UNet on 16 frames a call (15 of them new), TAESD
decoder, paste, and an optional fixer that sharpens the mouth with the source frame as reference.

## Build

```
cmake -B build-vk -DSD_VULKAN=ON -DSD_BUILD_EXAMPLES=ON
cmake --build build-vk --config Release --target lipsync-cli lipsync-bench
```

| Target | What it is |
|---|---|
| `lipsync_ggml` | the shared library; interface in `lipsync_ggml.h` |
| `lipsync-cli` | runs a clip through the library and prints the step table |
| `lipsync-bench` | runs one network against a reference call and times it |

## Weight files

`lsg_options.models` names a folder with `face.gguf`, `vaeencoder.gguf`, `vaedecoder.gguf`,
`whisper.gguf`, `unet_s1.gguf` and `pipeline.gguf` (masks, starting latents, mel filters). The
fixer's files are given by path, one for each window size.

Matrices and kernels are in half precision. A file may store them as 8-bit integers instead, with
a vector `<name>.w8` of step sizes, one for each output channel; they are widened to half
precision when the file is loaded.

## Use

```
lipsync-cli --list
lipsync-cli --models DIR -d Vulkan0 --video frames.bgr --size 1920x1080 --audio sound.s16 \
            --fixer-full fixer_full.gguf --fixer-reduced fixer_reduced.gguf --out result.bgr
```

`frames.bgr` holds raw frames, three bytes a pixel, blue first. `sound.s16` is mono at 16 kHz in
16-bit samples. The video is taken as 25 frames a second.

## Layout

| File | What it holds |
|---|---|
| `lipsync_ggml.h`, `lipsync_ggml.cpp` | the C interface |
| `lsg_pipeline.*` | the steps around the networks: tracking, cut-out, scheduler, overlap between calls, paste, fixer windows |
| `lsg_convnet.*` | detector, encoder and decoder, built from a layer list in the weight file |
| `lsg_unet.*`, `lsg_whisper.*`, `lsg_fixer.*` | the other networks |
| `lsg_ops.*`, `vulkan/` | custom operators with Vulkan kernels: bias, skip and ReLU in one pass; Gaussian blur; the fixer's warp |
| `lsg_image.*` | similarity transform, resampling, log-mel |
| `lsg_core.*` | device, weight files, graphs |

The UNet uses the fused kernels of `examples/complexsync-unet`.

## Limits

- One configuration: one UNet run a call, no guidance.
- No voice detector: the caller gives the pause weights (`lsg_set_pauses`).
- Custom kernels exist for Vulkan only. The fixer needs them; the other networks fall back to
  ggml's own operators.
