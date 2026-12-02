// Copyright 2026 Sameeksha
//
// Custom CUDA kernels for the four pipeline stages. All per-pixel arithmetic
// lives in pixel_ops.h so that the CPU reference produces identical bytes.

#include "gpu_kernels.cuh"

#include <algorithm>

#include "cuda_check.h"
#include "pixel_ops.h"

namespace gpu_pipeline {

namespace {

// Elementwise kernels.
constexpr int kThreadsPerBlock = 256;

// Blur tiles: 32 x 8 threads, each block loads a halo of `radius` pixels.
constexpr int kBlurBlockX = 32;
constexpr int kBlurBlockY = 8;

// Sobel tiles: 16 x 16 threads plus a one-pixel halo.
constexpr int kSobelBlock = 16;
constexpr int kSobelTile = kSobelBlock + 2;

__constant__ float c_blur_weights[kMaxBlurTaps];

int DivUp(int a, int b) { return (a + b - 1) / b; }

// ---------------------------------------------------------------------------
// Stage 1: color conversion.
// ---------------------------------------------------------------------------
__global__ void RgbToGrayKernel(const uint8_t* __restrict__ input,
                                int channels, int num_pixels,
                                uint8_t* __restrict__ gray) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_pixels;
       i += blockDim.x * gridDim.x) {
    if (channels == 3) {
      const uint8_t* p = input + 3 * i;
      gray[i] = RgbToGray(p[0], p[1], p[2]);
    } else {
      gray[i] = input[i];
    }
  }
}

// ---------------------------------------------------------------------------
// Stage 2: histogram equalization.
// ---------------------------------------------------------------------------

// Each block accumulates into a private shared-memory histogram (cheap
// shared atomics, low contention) and merges it into the global histogram
// once at the end, instead of every pixel hitting global memory.
__global__ void HistogramKernel(const uint8_t* __restrict__ gray,
                                int num_pixels,
                                unsigned int* __restrict__ histogram) {
  __shared__ unsigned int local[kHistogramBins];
  for (int i = threadIdx.x; i < kHistogramBins; i += blockDim.x) {
    local[i] = 0;
  }
  __syncthreads();

  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_pixels;
       i += blockDim.x * gridDim.x) {
    atomicAdd(&local[gray[i]], 1u);
  }
  __syncthreads();

  for (int i = threadIdx.x; i < kHistogramBins; i += blockDim.x) {
    if (local[i] != 0) atomicAdd(&histogram[i], local[i]);
  }
}

// Launched with exactly one block of kHistogramBins threads. Computes the
// inclusive prefix sum (Hillis-Steele scan in shared memory), finds the
// smallest non-zero CDF value with a shared atomicMin, and writes the
// 256-entry equalization LUT.
__global__ void BuildEqualizationLutKernel(
    const unsigned int* __restrict__ histogram, uint8_t* __restrict__ lut) {
  __shared__ unsigned int cdf[kHistogramBins];
  __shared__ unsigned int cdf_min;
  const int t = threadIdx.x;

  cdf[t] = histogram[t];
  if (t == 0) cdf_min = 0xFFFFFFFFu;
  __syncthreads();

  for (int offset = 1; offset < kHistogramBins; offset <<= 1) {
    const unsigned int addend = t >= offset ? cdf[t - offset] : 0u;
    __syncthreads();
    cdf[t] += addend;
    __syncthreads();
  }

  if (cdf[t] != 0) atomicMin(&cdf_min, cdf[t]);
  __syncthreads();

  const unsigned int total = cdf[kHistogramBins - 1];
  lut[t] = EqualizedValue(t, cdf[t], cdf_min, total);
}

__global__ void ApplyLutKernel(const uint8_t* __restrict__ input,
                               const uint8_t* __restrict__ lut,
                               int num_pixels,
                               uint8_t* __restrict__ output) {
  __shared__ uint8_t shared_lut[kHistogramBins];
  for (int i = threadIdx.x; i < kHistogramBins; i += blockDim.x) {
    shared_lut[i] = lut[i];
  }
  __syncthreads();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_pixels;
       i += blockDim.x * gridDim.x) {
    output[i] = shared_lut[input[i]];
  }
}

// ---------------------------------------------------------------------------
// Stage 3: separable Gaussian blur.
// ---------------------------------------------------------------------------

// Row pass. Block covers kBlurBlockX x kBlurBlockY output pixels and loads
// (kBlurBlockX + 2 * radius) pixels per row into shared memory, so each input
// byte is read from global memory once per block instead of 2r+1 times.
__global__ void BlurRowsKernel(const uint8_t* __restrict__ input, int width,
                               int height, int radius,
                               float* __restrict__ output) {
  __shared__ float tile[kBlurBlockY][kBlurBlockX + 2 * kMaxBlurRadius];
  const int x = blockIdx.x * kBlurBlockX + threadIdx.x;
  const int y = blockIdx.y * kBlurBlockY + threadIdx.y;
  const int row = min(y, height - 1);
  const int tile_start = blockIdx.x * kBlurBlockX - radius;
  const int tile_width = kBlurBlockX + 2 * radius;

  for (int i = threadIdx.x; i < tile_width; i += kBlurBlockX) {
    const int src_x = ClampInt(tile_start + i, 0, width - 1);
    tile[threadIdx.y][i] = static_cast<float>(input[row * width + src_x]);
  }
  __syncthreads();

  if (x >= width || y >= height) return;
  float acc = 0.0f;
  for (int k = -radius; k <= radius; ++k) {
    acc = MulAdd(acc, c_blur_weights[k + radius],
                 tile[threadIdx.y][threadIdx.x + radius + k]);
  }
  output[y * width + x] = acc;
}

// Column pass over the float scratch produced by BlurRowsKernel.
__global__ void BlurColumnsKernel(const float* __restrict__ input, int width,
                                  int height, int radius,
                                  uint8_t* __restrict__ output) {
  __shared__ float tile[kBlurBlockY + 2 * kMaxBlurRadius][kBlurBlockX];
  const int x = blockIdx.x * kBlurBlockX + threadIdx.x;
  const int y = blockIdx.y * kBlurBlockY + threadIdx.y;
  const int column = min(x, width - 1);
  const int tile_start = blockIdx.y * kBlurBlockY - radius;
  const int tile_height = kBlurBlockY + 2 * radius;

  for (int i = threadIdx.y; i < tile_height; i += kBlurBlockY) {
    const int src_y = ClampInt(tile_start + i, 0, height - 1);
    tile[i][threadIdx.x] = input[src_y * width + column];
  }
  __syncthreads();

  if (x >= width || y >= height) return;
  float acc = 0.0f;
  for (int k = -radius; k <= radius; ++k) {
    acc = MulAdd(acc, c_blur_weights[k + radius],
                 tile[threadIdx.y + radius + k][threadIdx.x]);
  }
  output[y * width + x] = ClampToByte(acc);
}

// ---------------------------------------------------------------------------
// Stage 4: Sobel edge detection.
// ---------------------------------------------------------------------------
__global__ void SobelKernel(const uint8_t* __restrict__ input, int width,
                            int height, int threshold,
                            uint8_t* __restrict__ output) {
  __shared__ uint8_t tile[kSobelTile][kSobelTile];
  const int origin_x = blockIdx.x * kSobelBlock - 1;
  const int origin_y = blockIdx.y * kSobelBlock - 1;
  const int thread_id = threadIdx.y * kSobelBlock + threadIdx.x;

  // 18 x 18 = 324 tile pixels loaded cooperatively by 256 threads.
  for (int i = thread_id; i < kSobelTile * kSobelTile;
       i += kSobelBlock * kSobelBlock) {
    const int tx = i % kSobelTile;
    const int ty = i / kSobelTile;
    const int src_x = ClampInt(origin_x + tx, 0, width - 1);
    const int src_y = ClampInt(origin_y + ty, 0, height - 1);
    tile[ty][tx] = input[src_y * width + src_x];
  }
  __syncthreads();

  const int x = blockIdx.x * kSobelBlock + threadIdx.x;
  const int y = blockIdx.y * kSobelBlock + threadIdx.y;
  if (x >= width || y >= height) return;
  const int lx = threadIdx.x + 1;
  const int ly = threadIdx.y + 1;
  output[y * width + x] = SobelMagnitude(
      tile[ly - 1][lx - 1], tile[ly - 1][lx], tile[ly - 1][lx + 1],
      tile[ly][lx - 1], tile[ly][lx + 1], tile[ly + 1][lx - 1],
      tile[ly + 1][lx], tile[ly + 1][lx + 1], threshold);
}

int ElementwiseBlocks(int num_pixels) {
  // Grid-stride loops handle any remainder; 65535 keeps us well inside the
  // 1-D grid limit of every architecture.
  return std::min(DivUp(num_pixels, kThreadsPerBlock), 65535);
}

}  // namespace

void UploadBlurWeights(const float* weights, int num_taps) {
  CUDA_CHECK(cudaMemcpyToSymbol(c_blur_weights, weights,
                                num_taps * sizeof(float)));
}

void LaunchRgbToGray(const uint8_t* d_input, int channels, int num_pixels,
                     uint8_t* d_gray, cudaStream_t stream) {
  RgbToGrayKernel<<<ElementwiseBlocks(num_pixels), kThreadsPerBlock, 0,
                    stream>>>(d_input, channels, num_pixels, d_gray);
  CUDA_CHECK_LAUNCH();
}

void LaunchEqualize(const uint8_t* d_gray, int num_pixels, int max_blocks,
                    unsigned int* d_histogram, uint8_t* d_lut,
                    uint8_t* d_equalized, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(d_histogram, 0,
                             kHistogramBins * sizeof(unsigned int), stream));
  const int histogram_blocks =
      std::max(1, std::min(DivUp(num_pixels, kThreadsPerBlock), max_blocks));
  HistogramKernel<<<histogram_blocks, kThreadsPerBlock, 0, stream>>>(
      d_gray, num_pixels, d_histogram);
  CUDA_CHECK_LAUNCH();

  BuildEqualizationLutKernel<<<1, kHistogramBins, 0, stream>>>(d_histogram,
                                                               d_lut);
  CUDA_CHECK_LAUNCH();

  ApplyLutKernel<<<ElementwiseBlocks(num_pixels), kThreadsPerBlock, 0,
                   stream>>>(d_gray, d_lut, num_pixels, d_equalized);
  CUDA_CHECK_LAUNCH();
}

void LaunchGaussianBlur(const uint8_t* d_input, int width, int height,
                        int radius, float* d_scratch, uint8_t* d_output,
                        cudaStream_t stream) {
  const dim3 block(kBlurBlockX, kBlurBlockY);
  const dim3 grid(DivUp(width, kBlurBlockX), DivUp(height, kBlurBlockY));
  BlurRowsKernel<<<grid, block, 0, stream>>>(d_input, width, height, radius,
                                             d_scratch);
  CUDA_CHECK_LAUNCH();
  BlurColumnsKernel<<<grid, block, 0, stream>>>(d_scratch, width, height,
                                                radius, d_output);
  CUDA_CHECK_LAUNCH();
}

void LaunchSobel(const uint8_t* d_input, int width, int height,
                 int threshold, uint8_t* d_output, cudaStream_t stream) {
  const dim3 block(kSobelBlock, kSobelBlock);
  const dim3 grid(DivUp(width, kSobelBlock), DivUp(height, kSobelBlock));
  SobelKernel<<<grid, block, 0, stream>>>(d_input, width, height, threshold,
                                          d_output);
  CUDA_CHECK_LAUNCH();
}

}  // namespace gpu_pipeline
