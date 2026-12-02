// Copyright 2026 Sameeksha

#include "gpu_pipeline.h"

#include <cuda_runtime.h>

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "cuda_check.h"
#include "gpu_kernels.cuh"
#include "pixel_ops.h"

namespace gpu_pipeline {

namespace {

// All buffers one stream needs to process one image. Buffers grow on demand
// and are reused for every later image on the same stream, so after warm-up
// the steady state performs no cudaMalloc / cudaMallocHost calls.
struct StreamSlot {
  cudaStream_t stream = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;

  int64_t capacity_pixels = 0;

  // Page-locked host staging buffers (required for truly async copies).
  uint8_t* h_input = nullptr;  // 3 bytes per pixel.
  uint8_t* h_gray = nullptr;
  uint8_t* h_equalized = nullptr;
  uint8_t* h_blurred = nullptr;
  uint8_t* h_edges = nullptr;

  uint8_t* d_input = nullptr;  // 3 bytes per pixel.
  uint8_t* d_gray = nullptr;
  uint8_t* d_equalized = nullptr;
  uint8_t* d_blurred = nullptr;
  uint8_t* d_edges = nullptr;
  float* d_scratch = nullptr;  // Row-pass output of the separable blur.
  unsigned int* d_histogram = nullptr;
  uint8_t* d_lut = nullptr;

  // Metadata of the job currently in flight on this stream.
  bool busy = false;
  int64_t job_id = 0;
  std::string name;
  int width = 0;
  int height = 0;
};

void FreeBuffers(StreamSlot* slot) {
  CUDA_CHECK(cudaFreeHost(slot->h_input));
  CUDA_CHECK(cudaFreeHost(slot->h_gray));
  CUDA_CHECK(cudaFreeHost(slot->h_equalized));
  CUDA_CHECK(cudaFreeHost(slot->h_blurred));
  CUDA_CHECK(cudaFreeHost(slot->h_edges));
  CUDA_CHECK(cudaFree(slot->d_input));
  CUDA_CHECK(cudaFree(slot->d_gray));
  CUDA_CHECK(cudaFree(slot->d_equalized));
  CUDA_CHECK(cudaFree(slot->d_blurred));
  CUDA_CHECK(cudaFree(slot->d_edges));
  CUDA_CHECK(cudaFree(slot->d_scratch));
  slot->h_input = slot->h_gray = slot->h_equalized = nullptr;
  slot->h_blurred = slot->h_edges = nullptr;
  slot->d_input = slot->d_gray = slot->d_equalized = nullptr;
  slot->d_blurred = slot->d_edges = nullptr;
  slot->d_scratch = nullptr;
  slot->capacity_pixels = 0;
}

// Grows the per-image buffers of an idle slot to hold `num_pixels`.
void EnsureCapacity(StreamSlot* slot, int64_t num_pixels) {
  if (num_pixels <= slot->capacity_pixels) return;
  FreeBuffers(slot);
  const size_t plane = static_cast<size_t>(num_pixels);
  CUDA_CHECK(cudaMallocHost(&slot->h_input, 3 * plane));
  CUDA_CHECK(cudaMallocHost(&slot->h_gray, plane));
  CUDA_CHECK(cudaMallocHost(&slot->h_equalized, plane));
  CUDA_CHECK(cudaMallocHost(&slot->h_blurred, plane));
  CUDA_CHECK(cudaMallocHost(&slot->h_edges, plane));
  CUDA_CHECK(cudaMalloc(&slot->d_input, 3 * plane));
  CUDA_CHECK(cudaMalloc(&slot->d_gray, plane));
  CUDA_CHECK(cudaMalloc(&slot->d_equalized, plane));
  CUDA_CHECK(cudaMalloc(&slot->d_blurred, plane));
  CUDA_CHECK(cudaMalloc(&slot->d_edges, plane));
  CUDA_CHECK(cudaMalloc(&slot->d_scratch, plane * sizeof(float)));
  slot->capacity_pixels = num_pixels;
}

void CopyToHostAsync(uint8_t* host, const uint8_t* device, size_t bytes,
                     cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost,
                             stream));
}

}  // namespace

struct GpuBatchProcessor::Impl {
  PipelineConfig config;
  ResultCallback on_result;
  cudaDeviceProp properties;
  int blur_radius = 0;
  int histogram_max_blocks = 0;
  std::vector<StreamSlot> slots;
  size_t next_slot = 0;

  // Waits for the job on `slot` and hands its result to the callback.
  void Complete(StreamSlot* slot) {
    CUDA_CHECK(cudaEventSynchronize(slot->stop));
    GpuJobResult result;
    result.job_id = slot->job_id;
    result.name = slot->name;
    result.width = slot->width;
    result.height = slot->height;
    CUDA_CHECK(cudaEventElapsedTime(&result.gpu_milliseconds, slot->start,
                                    slot->stop));
    const size_t plane = static_cast<size_t>(slot->width) * slot->height;
    result.outputs.equalized.assign(slot->h_equalized,
                                    slot->h_equalized + plane);
    result.outputs.edges.assign(slot->h_edges, slot->h_edges + plane);
    if (config.return_all_stages) {
      result.outputs.gray.assign(slot->h_gray, slot->h_gray + plane);
      result.outputs.blurred.assign(slot->h_blurred,
                                    slot->h_blurred + plane);
    }
    slot->busy = false;
    on_result(std::move(result));
  }
};

GpuBatchProcessor::GpuBatchProcessor(const PipelineConfig& config,
                                     ResultCallback on_result)
    : impl_(new Impl) {
  impl_->config = config;
  impl_->on_result = std::move(on_result);

  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if (config.device_id < 0 || config.device_id >= device_count) {
    std::fprintf(stderr, "Invalid --device %d (found %d CUDA device(s))\n",
                 config.device_id, device_count);
    std::exit(EXIT_FAILURE);
  }
  CUDA_CHECK(cudaSetDevice(config.device_id));
  CUDA_CHECK(cudaGetDeviceProperties(&impl_->properties, config.device_id));

  const int taps = static_cast<int>(config.blur_weights.size());
  if (taps % 2 == 0 || taps > kMaxBlurTaps) {
    std::fprintf(stderr, "Blur kernel must have an odd size <= %d\n",
                 kMaxBlurTaps);
    std::exit(EXIT_FAILURE);
  }
  UploadBlurWeights(config.blur_weights.data(), taps);
  impl_->blur_radius = taps / 2;
  // A few resident blocks per SM is enough to saturate the histogram;
  // more blocks would only add more global merges.
  impl_->histogram_max_blocks = 4 * impl_->properties.multiProcessorCount;

  impl_->slots.resize(config.num_streams);
  for (StreamSlot& slot : impl_->slots) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&slot.stream,
                                         cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&slot.start));
    CUDA_CHECK(cudaEventCreate(&slot.stop));
    CUDA_CHECK(cudaMalloc(&slot.d_histogram,
                          kHistogramBins * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&slot.d_lut, kHistogramBins));
  }
}

GpuBatchProcessor::~GpuBatchProcessor() {
  CUDA_CHECK(cudaDeviceSynchronize());
  for (StreamSlot& slot : impl_->slots) {
    FreeBuffers(&slot);
    CUDA_CHECK(cudaFree(slot.d_histogram));
    CUDA_CHECK(cudaFree(slot.d_lut));
    CUDA_CHECK(cudaEventDestroy(slot.start));
    CUDA_CHECK(cudaEventDestroy(slot.stop));
    CUDA_CHECK(cudaStreamDestroy(slot.stream));
  }
}

void GpuBatchProcessor::Submit(int64_t job_id, const std::string& name,
                               const Image& image) {
  const int64_t num_pixels = image.NumPixels();
  if (num_pixels <= 0 || 3 * num_pixels > INT_MAX ||
      (image.channels != 1 && image.channels != 3)) {
    std::fprintf(stderr, "Unsupported image %s (%dx%dx%d)\n", name.c_str(),
                 image.width, image.height, image.channels);
    std::exit(EXIT_FAILURE);
  }

  StreamSlot& slot = impl_->slots[impl_->next_slot];
  impl_->next_slot = (impl_->next_slot + 1) % impl_->slots.size();
  if (slot.busy) impl_->Complete(&slot);
  EnsureCapacity(&slot, num_pixels);

  slot.busy = true;
  slot.job_id = job_id;
  slot.name = name;
  slot.width = image.width;
  slot.height = image.height;

  const int n = static_cast<int>(num_pixels);
  const size_t input_bytes = image.pixels.size();
  std::memcpy(slot.h_input, image.pixels.data(), input_bytes);

  cudaStream_t stream = slot.stream;
  CUDA_CHECK(cudaEventRecord(slot.start, stream));
  CUDA_CHECK(cudaMemcpyAsync(slot.d_input, slot.h_input, input_bytes,
                             cudaMemcpyHostToDevice, stream));

  LaunchRgbToGray(slot.d_input, image.channels, n, slot.d_gray, stream);
  LaunchEqualize(slot.d_gray, n, impl_->histogram_max_blocks,
                 slot.d_histogram, slot.d_lut, slot.d_equalized, stream);
  LaunchGaussianBlur(slot.d_equalized, image.width, image.height,
                     impl_->blur_radius, slot.d_scratch, slot.d_blurred,
                     stream);
  LaunchSobel(slot.d_blurred, image.width, image.height,
              impl_->config.edge_threshold, slot.d_edges, stream);

  CopyToHostAsync(slot.h_equalized, slot.d_equalized, n, stream);
  CopyToHostAsync(slot.h_edges, slot.d_edges, n, stream);
  if (impl_->config.return_all_stages) {
    CopyToHostAsync(slot.h_gray, slot.d_gray, n, stream);
    CopyToHostAsync(slot.h_blurred, slot.d_blurred, n, stream);
  }
  CUDA_CHECK(cudaEventRecord(slot.stop, stream));
}

void GpuBatchProcessor::Flush() {
  // Starting at next_slot visits the slots from oldest to newest job.
  const size_t count = impl_->slots.size();
  for (size_t i = 0; i < count; ++i) {
    StreamSlot& slot = impl_->slots[(impl_->next_slot + i) % count];
    if (slot.busy) impl_->Complete(&slot);
  }
}

std::string GpuBatchProcessor::DeviceDescription() const {
  const cudaDeviceProp& p = impl_->properties;
  int runtime_version = 0;
  int driver_version = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
  CUDA_CHECK(cudaDriverGetVersion(&driver_version));
  std::ostringstream out;
  out << p.name << " (compute " << p.major << "." << p.minor << ", "
      << p.multiProcessorCount << " SMs, "
      << (p.totalGlobalMem >> 20) << " MiB, CUDA runtime "
      << runtime_version / 1000 << "." << (runtime_version % 1000) / 10
      << ", driver " << driver_version / 1000 << "."
      << (driver_version % 1000) / 10 << ")";
  return out.str();
}

}  // namespace gpu_pipeline
