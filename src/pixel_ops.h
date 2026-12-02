// Copyright 2026 Sameeksha
//
// Per-pixel math shared by the CUDA kernels and the CPU reference
// implementation. Every function here is compiled for both host and device,
// so the GPU output can be checked against the CPU output bit for bit.
//
// Bit-exactness rules followed in this file:
//   * Integer arithmetic wherever possible (luma, equalization LUT, Sobel).
//   * Floating-point multiply-adds use explicitly rounded intrinsics on the
//     device (__fmul_rn / __fadd_rn), which nvcc never fuses into FMA. The
//     host side is compiled with -ffp-contract=off for the same reason.
//   * Summation order is identical on host and device.

#ifndef SRC_PIXEL_OPS_H_
#define SRC_PIXEL_OPS_H_

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define PIPELINE_HOST_DEVICE __host__ __device__
#else
#define PIPELINE_HOST_DEVICE
#endif

namespace gpu_pipeline {

constexpr int kHistogramBins = 256;
constexpr int kMaxBlurRadius = 15;
constexpr int kMaxBlurTaps = 2 * kMaxBlurRadius + 1;

PIPELINE_HOST_DEVICE inline int ClampInt(int value, int low, int high) {
  return value < low ? low : (value > high ? high : value);
}

// Rounds a float to the nearest byte value, saturating to [0, 255].
PIPELINE_HOST_DEVICE inline uint8_t ClampToByte(float value) {
  if (value <= 0.0f) return 0;
  if (value >= 255.0f) return 255;
  return static_cast<uint8_t>(value + 0.5f);
}

// ITU-R BT.601 luma in 8.8 fixed point (77 + 150 + 29 == 256), so the result
// is exact and identical on every platform.
PIPELINE_HOST_DEVICE inline uint8_t RgbToGray(uint8_t r, uint8_t g,
                                              uint8_t b) {
  const int luma = 77 * r + 150 * g + 29 * b + 128;
  return static_cast<uint8_t>(luma >> 8);
}

// Classic histogram-equalization mapping for one bin.
//   bin     - the input intensity this LUT entry is for.
//   cdf     - inclusive cumulative histogram value at `bin`.
//   cdf_min - smallest non-zero CDF value (the CDF of the darkest pixel).
//   total   - number of pixels in the image (CDF of the last bin).
// Uses 64-bit integer math with round-to-nearest so it is exact.
PIPELINE_HOST_DEVICE inline uint8_t EqualizedValue(int bin, uint32_t cdf,
                                                   uint32_t cdf_min,
                                                   uint32_t total) {
  if (total <= cdf_min) {
    // Every pixel has the same intensity; equalization is undefined, so
    // leave the image unchanged.
    return static_cast<uint8_t>(bin);
  }
  if (cdf <= cdf_min) return 0;
  const uint64_t range = total - cdf_min;
  const uint64_t numerator =
      static_cast<uint64_t>(cdf - cdf_min) * 255u + range / 2u;
  return static_cast<uint8_t>(numerator / range);
}

// acc + weight * value with no FMA contraction on either host or device.
PIPELINE_HOST_DEVICE inline float MulAdd(float acc, float weight,
                                         float value) {
#ifdef __CUDA_ARCH__
  return __fadd_rn(acc, __fmul_rn(weight, value));
#else
  return acc + weight * value;
#endif
}

// Sobel gradient magnitude of the 3x3 neighbourhood
//   p00 p01 p02
//   p10  .  p12
//   p20 p21 p22
// If `threshold` is negative the clamped magnitude is returned, otherwise a
// binary edge map (255 where magnitude >= threshold, 0 elsewhere). The
// threshold test is done on squared integers so it is exact.
PIPELINE_HOST_DEVICE inline uint8_t SobelMagnitude(int p00, int p01, int p02,
                                                   int p10, int p12, int p20,
                                                   int p21, int p22,
                                                   int threshold) {
  const int gx = (p02 + 2 * p12 + p22) - (p00 + 2 * p10 + p20);
  const int gy = (p20 + 2 * p21 + p22) - (p00 + 2 * p01 + p02);
  const int squared = gx * gx + gy * gy;
  if (threshold >= 0) {
    return squared >= threshold * threshold ? 255 : 0;
  }
  // sqrtf is correctly rounded on the host and, without --use_fast_math, on
  // the device as well.
  return ClampToByte(sqrtf(static_cast<float>(squared)));
}

}  // namespace gpu_pipeline

#endif  // SRC_PIXEL_OPS_H_
