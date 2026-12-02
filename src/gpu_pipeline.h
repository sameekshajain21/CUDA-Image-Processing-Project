// Copyright 2026 Sameeksha
//
// Batch processor that pushes many images through the GPU pipeline
//   RGB -> gray -> histogram equalization -> Gaussian blur -> Sobel edges
// using several CUDA streams, so the upload, kernels and download of
// different images overlap with each other and with decoding the next image
// on the CPU.
//
// The header is CUDA-free (pimpl) so main.cc compiles with a plain C++
// compiler.

#ifndef SRC_GPU_PIPELINE_H_
#define SRC_GPU_PIPELINE_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "image.h"

namespace gpu_pipeline {

struct PipelineConfig {
  int device_id = 0;
  int num_streams = 4;
  // Normalized Gaussian taps (odd length, <= kMaxBlurTaps).
  std::vector<float> blur_weights;
  // < 0: gradient magnitude, otherwise binary edge threshold.
  int edge_threshold = -1;
  // When false only `equalized` and `edges` are copied back to the host.
  bool return_all_stages = false;
};

struct GpuJobResult {
  int64_t job_id = 0;
  std::string name;
  int width = 0;
  int height = 0;
  // Time between the first and last operation of this job on its stream,
  // measured with CUDA events (includes H2D and D2H copies).
  float gpu_milliseconds = 0.0f;
  StageOutputs outputs;
};

class GpuBatchProcessor {
 public:
  using ResultCallback = std::function<void(GpuJobResult)>;

  // `on_result` is invoked on the calling thread, from Submit() or Flush(),
  // once a job's results are back in host memory.
  GpuBatchProcessor(const PipelineConfig& config, ResultCallback on_result);
  ~GpuBatchProcessor();

  GpuBatchProcessor(const GpuBatchProcessor&) = delete;
  GpuBatchProcessor& operator=(const GpuBatchProcessor&) = delete;

  // Enqueues `image` on the next stream (round robin). If that stream still
  // holds an earlier job, waits for it and delivers its result first.
  void Submit(int64_t job_id, const std::string& name, const Image& image);

  // Waits for every in-flight job and delivers the remaining results.
  void Flush();

  // Human-readable GPU name / SM count / memory, for the run log.
  std::string DeviceDescription() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gpu_pipeline

#endif  // SRC_GPU_PIPELINE_H_
