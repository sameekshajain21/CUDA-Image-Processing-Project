// Copyright 2026 Sameeksha
//
// Host-only unit tests for the shared pixel math and the CPU reference.
// Built and run with `make test`; needs no GPU. (The GPU path is checked
// against the same reference at runtime with --verify.)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#include "cpu_reference.h"
#include "image.h"
#include "pixel_ops.h"

namespace {

int g_failures = 0;

#define VERIFY_THAT(condition)                                           \
  do {                                                                   \
    if (!(condition)) {                                                  \
      std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__,     \
                   #condition);                                          \
      ++g_failures;                                                      \
    }                                                                    \
  } while (0)

using gpu_pipeline::Image;
using gpu_pipeline::StageOutputs;

void TestRgbToGray() {
  VERIFY_THAT(gpu_pipeline::RgbToGray(0, 0, 0) == 0);
  VERIFY_THAT(gpu_pipeline::RgbToGray(255, 255, 255) == 255);
  VERIFY_THAT(gpu_pipeline::RgbToGray(100, 100, 100) == 100);
  // Green dominates luma.
  VERIFY_THAT(gpu_pipeline::RgbToGray(0, 255, 0) >
              gpu_pipeline::RgbToGray(255, 0, 0));
}

void TestClampToByte() {
  VERIFY_THAT(gpu_pipeline::ClampToByte(-3.0f) == 0);
  VERIFY_THAT(gpu_pipeline::ClampToByte(300.0f) == 255);
  VERIFY_THAT(gpu_pipeline::ClampToByte(10.49f) == 10);
  VERIFY_THAT(gpu_pipeline::ClampToByte(10.5f) == 11);
}

void TestEqualizedValue() {
  // Two equally populated intensities map to the extremes.
  VERIFY_THAT(gpu_pipeline::EqualizedValue(50, 100, 100, 200) == 0);
  VERIFY_THAT(gpu_pipeline::EqualizedValue(60, 200, 100, 200) == 255);
  // Constant image: identity mapping.
  VERIFY_THAT(gpu_pipeline::EqualizedValue(77, 500, 500, 500) == 77);
}

void TestGaussianWeights() {
  const std::vector<float> weights = gpu_pipeline::MakeGaussianWeights(1.4f);
  VERIFY_THAT(weights.size() == 11);  // radius = ceil(4.2) = 5.
  const float sum = std::accumulate(weights.begin(), weights.end(), 0.0f);
  VERIFY_THAT(std::fabs(sum - 1.0f) < 1e-5f);
  VERIFY_THAT(weights[5] > weights[4] && weights[4] == weights[6]);
  VERIFY_THAT(gpu_pipeline::MakeGaussianWeights(100.0f).size() ==
              static_cast<size_t>(gpu_pipeline::kMaxBlurTaps));
}

void TestSobel() {
  // Flat neighbourhood: no gradient.
  VERIFY_THAT(gpu_pipeline::SobelMagnitude(9, 9, 9, 9, 9, 9, 9, 9, -1) == 0);
  // Vertical step 0 -> 100: gx = 400, clamped to 255.
  VERIFY_THAT(gpu_pipeline::SobelMagnitude(0, 0, 100, 0, 100, 0, 0, 100,
                                           -1) == 255);
  // Small step 0 -> 10: gx = 40.
  VERIFY_THAT(gpu_pipeline::SobelMagnitude(0, 0, 10, 0, 10, 0, 0, 10, -1) ==
              40);
  // Thresholding.
  VERIFY_THAT(gpu_pipeline::SobelMagnitude(0, 0, 10, 0, 10, 0, 0, 10, 40) ==
              255);
  VERIFY_THAT(gpu_pipeline::SobelMagnitude(0, 0, 10, 0, 10, 0, 0, 10, 41) ==
              0);
}

void TestCpuPipelineOnConstantImage() {
  Image image;
  image.width = 17;
  image.height = 9;
  image.channels = 3;
  image.pixels.assign(17 * 9 * 3, 123);
  StageOutputs outputs;
  gpu_pipeline::RunCpuPipeline(
      image, gpu_pipeline::MakeGaussianWeights(2.0f), -1, &outputs);
  VERIFY_THAT(outputs.gray.size() == 17u * 9u);
  for (size_t i = 0; i < outputs.edges.size(); ++i) {
    VERIFY_THAT(outputs.gray[i] == 123);
    VERIFY_THAT(outputs.equalized[i] == 123);  // Identity for constants.
    VERIFY_THAT(outputs.blurred[i] == 123);
    VERIFY_THAT(outputs.edges[i] == 0);
  }
}

void TestCpuPipelineStretchesContrast() {
  Image image;
  image.width = 64;
  image.height = 64;
  image.channels = 1;
  image.pixels.resize(64 * 64);
  for (int y = 0; y < 64; ++y) {
    for (int x = 0; x < 64; ++x) image.pixels[y * 64 + x] = 100 + x / 8;
  }
  StageOutputs outputs;
  gpu_pipeline::RunCpuPipeline(
      image, gpu_pipeline::MakeGaussianWeights(1.0f), -1, &outputs);
  int low = 255;
  int high = 0;
  for (uint8_t v : outputs.equalized) {
    low = v < low ? v : low;
    high = v > high ? v : high;
  }
  VERIFY_THAT(low == 0 && high == 255);
  const gpu_pipeline::DiffStats same =
      gpu_pipeline::CompareBuffers(outputs.edges, outputs.edges);
  VERIFY_THAT(same.mismatched == 0 && !same.size_mismatch);
}

}  // namespace

int main() {
  TestRgbToGray();
  TestClampToByte();
  TestEqualizedValue();
  TestGaussianWeights();
  TestSobel();
  TestCpuPipelineOnConstantImage();
  TestCpuPipelineStretchesContrast();
  if (g_failures == 0) {
    std::printf("All host tests passed.\n");
    return EXIT_SUCCESS;
  }
  std::printf("%d check(s) failed.\n", g_failures);
  return EXIT_FAILURE;
}
