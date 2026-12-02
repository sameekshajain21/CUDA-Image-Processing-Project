// Copyright 2026 Sameeksha

#include "cpu_reference.h"

#include <cmath>
#include <cstdlib>
#include <vector>

#include "pixel_ops.h"

namespace gpu_pipeline {

namespace {

void ToGray(const Image& input, std::vector<uint8_t>* gray) {
  const int64_t num_pixels = input.NumPixels();
  gray->resize(num_pixels);
  for (int64_t i = 0; i < num_pixels; ++i) {
    if (input.channels >= 3) {
      const uint8_t* p = &input.pixels[i * input.channels];
      (*gray)[i] = RgbToGray(p[0], p[1], p[2]);
    } else {
      (*gray)[i] = input.pixels[i * input.channels];
    }
  }
}

void Equalize(const std::vector<uint8_t>& gray,
              std::vector<uint8_t>* equalized) {
  uint32_t histogram[kHistogramBins] = {0};
  for (uint8_t value : gray) ++histogram[value];

  uint32_t cdf[kHistogramBins];
  uint32_t running = 0;
  uint32_t cdf_min = 0;
  for (int bin = 0; bin < kHistogramBins; ++bin) {
    running += histogram[bin];
    cdf[bin] = running;
    if (cdf_min == 0 && running > 0) cdf_min = running;
  }
  const uint32_t total = running;

  uint8_t lut[kHistogramBins];
  for (int bin = 0; bin < kHistogramBins; ++bin) {
    lut[bin] = EqualizedValue(bin, cdf[bin], cdf_min, total);
  }
  equalized->resize(gray.size());
  for (size_t i = 0; i < gray.size(); ++i) (*equalized)[i] = lut[gray[i]];
}

void Blur(const std::vector<uint8_t>& input, int width, int height,
          const std::vector<float>& weights, std::vector<uint8_t>* output) {
  const int radius = static_cast<int>(weights.size() / 2);
  std::vector<float> rows(input.size());
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      float acc = 0.0f;
      for (int k = -radius; k <= radius; ++k) {
        const int sx = ClampInt(x + k, 0, width - 1);
        acc = MulAdd(acc, weights[k + radius],
                     static_cast<float>(input[y * width + sx]));
      }
      rows[y * width + x] = acc;
    }
  }
  output->resize(input.size());
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      float acc = 0.0f;
      for (int k = -radius; k <= radius; ++k) {
        const int sy = ClampInt(y + k, 0, height - 1);
        acc = MulAdd(acc, weights[k + radius], rows[sy * width + x]);
      }
      (*output)[y * width + x] = ClampToByte(acc);
    }
  }
}

void Sobel(const std::vector<uint8_t>& input, int width, int height,
           int threshold, std::vector<uint8_t>* output) {
  output->resize(input.size());
  auto at = [&](int x, int y) -> int {
    return input[ClampInt(y, 0, height - 1) * width +
                 ClampInt(x, 0, width - 1)];
  };
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      (*output)[y * width + x] = SobelMagnitude(
          at(x - 1, y - 1), at(x, y - 1), at(x + 1, y - 1), at(x - 1, y),
          at(x + 1, y), at(x - 1, y + 1), at(x, y + 1), at(x + 1, y + 1),
          threshold);
    }
  }
}

}  // namespace

std::vector<float> MakeGaussianWeights(float sigma) {
  int radius = static_cast<int>(std::ceil(3.0f * sigma));
  radius = ClampInt(radius, 1, kMaxBlurRadius);
  std::vector<double> raw(2 * radius + 1);
  double sum = 0.0;
  for (int k = -radius; k <= radius; ++k) {
    raw[k + radius] = std::exp(-(k * k) / (2.0 * sigma * sigma));
    sum += raw[k + radius];
  }
  std::vector<float> weights(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) {
    weights[i] = static_cast<float>(raw[i] / sum);
  }
  return weights;
}

void RunCpuPipeline(const Image& input, const std::vector<float>& weights,
                    int threshold, StageOutputs* outputs) {
  ToGray(input, &outputs->gray);
  Equalize(outputs->gray, &outputs->equalized);
  Blur(outputs->equalized, input.width, input.height, weights,
       &outputs->blurred);
  Sobel(outputs->blurred, input.width, input.height, threshold,
        &outputs->edges);
}

DiffStats CompareBuffers(const std::vector<uint8_t>& expected,
                         const std::vector<uint8_t>& actual) {
  DiffStats stats;
  if (expected.size() != actual.size()) {
    stats.size_mismatch = true;
    return stats;
  }
  for (size_t i = 0; i < expected.size(); ++i) {
    const int diff = std::abs(static_cast<int>(expected[i]) -
                              static_cast<int>(actual[i]));
    if (diff != 0) {
      ++stats.mismatched;
      if (diff > stats.max_abs_diff) stats.max_abs_diff = diff;
    }
  }
  return stats;
}

}  // namespace gpu_pipeline
