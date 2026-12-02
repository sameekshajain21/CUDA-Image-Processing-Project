// Copyright 2026 Sameeksha
//
// Single-threaded CPU implementation of the exact same pipeline the GPU runs.
// It is used only for correctness checking (--verify) and to report the
// CPU-vs-GPU speedup; the actual workload is always processed on the GPU.

#ifndef SRC_CPU_REFERENCE_H_
#define SRC_CPU_REFERENCE_H_

#include <cstdint>
#include <vector>

#include "image.h"

namespace gpu_pipeline {

// Returns normalized 1-D Gaussian weights of length 2 * radius + 1 where
// radius = ceil(3 * sigma), clamped to kMaxBlurRadius. Both the CPU and the
// GPU path use these exact float values.
std::vector<float> MakeGaussianWeights(float sigma);

// Runs gray -> equalize -> blur -> Sobel on `input` and fills every field of
// `outputs`. `threshold` < 0 produces a gradient-magnitude image.
void RunCpuPipeline(const Image& input, const std::vector<float>& weights,
                    int threshold, StageOutputs* outputs);

// Summary of how two byte buffers differ.
struct DiffStats {
  int max_abs_diff = 0;
  int64_t mismatched = 0;
  bool size_mismatch = false;
};

DiffStats CompareBuffers(const std::vector<uint8_t>& expected,
                         const std::vector<uint8_t>& actual);

}  // namespace gpu_pipeline

#endif  // SRC_CPU_REFERENCE_H_
