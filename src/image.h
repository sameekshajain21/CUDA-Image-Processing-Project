// Copyright 2026 Sameeksha
//
// Plain-C++ image containers shared by the CPU and GPU code paths. This
// header intentionally has no CUDA dependency so it can be included from
// host-only translation units compiled with a regular C++ compiler.

#ifndef SRC_IMAGE_H_
#define SRC_IMAGE_H_

#include <cstdint>
#include <vector>

namespace gpu_pipeline {

// An 8-bit interleaved image. `channels` is always 1 (gray) or 3 (RGB) after
// loading; alpha channels are dropped by the loader.
struct Image {
  int width = 0;
  int height = 0;
  int channels = 0;
  std::vector<uint8_t> pixels;

  int64_t NumPixels() const {
    return static_cast<int64_t>(width) * static_cast<int64_t>(height);
  }
};

// The single-channel outputs produced by every stage of the pipeline.
// Stages that were not requested are left empty.
struct StageOutputs {
  std::vector<uint8_t> gray;       // Stage 1: luma conversion.
  std::vector<uint8_t> equalized;  // Stage 2: histogram equalization.
  std::vector<uint8_t> blurred;    // Stage 3: separable Gaussian blur.
  std::vector<uint8_t> edges;      // Stage 4: Sobel gradient magnitude.
};

}  // namespace gpu_pipeline

#endif  // SRC_IMAGE_H_
