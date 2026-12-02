// Copyright 2026 Sameeksha
//
// Host-side launchers for the custom CUDA kernels. Every launcher is
// asynchronous with respect to the host and enqueues work on `stream`, which
// lets several images be in flight at once on different streams.

#ifndef SRC_GPU_KERNELS_CUH_
#define SRC_GPU_KERNELS_CUH_

#include <cuda_runtime.h>

#include <cstdint>

namespace gpu_pipeline {

// Copies the Gaussian weights into __constant__ memory. Must be called once
// before any blur launch; `num_taps` must be odd and <= kMaxBlurTaps.
void UploadBlurWeights(const float* weights, int num_taps);

// Stage 1: interleaved RGB (channels == 3) or gray (channels == 1) -> luma.
void LaunchRgbToGray(const uint8_t* d_input, int channels, int num_pixels,
                     uint8_t* d_gray, cudaStream_t stream);

// Stage 2: histogram equalization, three kernels:
//   shared-memory privatized histogram -> parallel scan into a LUT -> LUT
//   lookup. `d_histogram` (256 uint32) is zeroed by the launcher.
//   `max_blocks` caps the histogram grid so each block amortizes its shared
//   histogram over many pixels (grid-stride loop).
void LaunchEqualize(const uint8_t* d_gray, int num_pixels, int max_blocks,
                    unsigned int* d_histogram, uint8_t* d_lut,
                    uint8_t* d_equalized, cudaStream_t stream);

// Stage 3: separable Gaussian blur (row pass into float scratch, column pass
// back to bytes), both passes using shared-memory tiles with halos.
void LaunchGaussianBlur(const uint8_t* d_input, int width, int height,
                        int radius, float* d_scratch, uint8_t* d_output,
                        cudaStream_t stream);

// Stage 4: Sobel gradient magnitude (threshold < 0) or binary edge map.
void LaunchSobel(const uint8_t* d_input, int width, int height,
                 int threshold, uint8_t* d_output, cudaStream_t stream);

}  // namespace gpu_pipeline

#endif  // SRC_GPU_KERNELS_CUH_
