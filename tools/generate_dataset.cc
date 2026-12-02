// Copyright 2026 Sameeksha
//
// Deterministic synthetic dataset generator. Produces low-contrast RGB scenes
// (gradients, filled shapes, rings, textured patches and sensor-like noise)
// that exercise every stage of the pipeline: equalization has a narrow
// histogram to stretch, and there are plenty of edges for Sobel to find.
//
// Example:
//   bin/generate_dataset --output data/small --count 500 --width 256
//       --height 256 --seed 1

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "image_io.h"

namespace {

struct GeneratorOptions {
  std::string output_dir;
  std::string prefix = "synthetic";
  int count = 100;
  int width = 256;
  int height = 256;
  unsigned int seed = 1;
};

struct Color {
  float r, g, b;
};

class Canvas {
 public:
  Canvas(int width, int height)
      : width_(width), height_(height), data_(3 * width * height, 0.0f) {}

  void Blend(int x, int y, const Color& c, float alpha) {
    float* p = &data_[3 * (y * width_ + x)];
    p[0] += alpha * (c.r - p[0]);
    p[1] += alpha * (c.g - p[1]);
    p[2] += alpha * (c.b - p[2]);
  }

  float* At(int x, int y) { return &data_[3 * (y * width_ + x)]; }
  int width() const { return width_; }
  int height() const { return height_; }

  std::vector<uint8_t> ToBytes(float low, float range) const {
    std::vector<uint8_t> bytes(data_.size());
    for (size_t i = 0; i < data_.size(); ++i) {
      const float v = low + range * std::clamp(data_[i], 0.0f, 255.0f) /
                                255.0f;
      bytes[i] = static_cast<uint8_t>(std::lround(std::clamp(v, 0.0f,
                                                             255.0f)));
    }
    return bytes;
  }

 private:
  int width_;
  int height_;
  std::vector<float> data_;
};

Color RandomColor(std::mt19937* rng) {
  std::uniform_real_distribution<float> channel(20.0f, 235.0f);
  return {channel(*rng), channel(*rng), channel(*rng)};
}

void DrawBackground(Canvas* canvas, std::mt19937* rng) {
  std::uniform_real_distribution<float> angle(0.0f, 6.2831853f);
  const float a = angle(*rng);
  const Color c0 = RandomColor(rng);
  const Color c1 = RandomColor(rng);
  const float dx = std::cos(a) / canvas->width();
  const float dy = std::sin(a) / canvas->height();
  for (int y = 0; y < canvas->height(); ++y) {
    for (int x = 0; x < canvas->width(); ++x) {
      const float t = std::clamp(0.5f + dx * (x - canvas->width() / 2) +
                                     dy * (y - canvas->height() / 2),
                                 0.0f, 1.0f);
      float* p = canvas->At(x, y);
      p[0] = c0.r + t * (c1.r - c0.r);
      p[1] = c0.g + t * (c1.g - c0.g);
      p[2] = c0.b + t * (c1.b - c0.b);
    }
  }
}

void DrawShape(Canvas* canvas, std::mt19937* rng) {
  const int w = canvas->width();
  const int h = canvas->height();
  const int min_side = std::min(w, h);
  std::uniform_int_distribution<int> kind(0, 3);
  std::uniform_int_distribution<int> cx_dist(0, w - 1);
  std::uniform_int_distribution<int> cy_dist(0, h - 1);
  std::uniform_int_distribution<int> size_dist(min_side / 20, min_side / 4);
  std::uniform_real_distribution<float> alpha_dist(0.6f, 1.0f);
  std::uniform_real_distribution<float> freq_dist(0.05f, 0.3f);

  const int shape = kind(*rng);
  const int cx = cx_dist(*rng);
  const int cy = cy_dist(*rng);
  const int size = std::max(2, size_dist(*rng));
  const int size2 = std::max(2, size_dist(*rng));
  const Color color = RandomColor(rng);
  const float alpha = alpha_dist(*rng);
  const float frequency = freq_dist(*rng);

  const int x0 = std::max(0, cx - std::max(size, size2));
  const int x1 = std::min(w - 1, cx + std::max(size, size2));
  const int y0 = std::max(0, cy - std::max(size, size2));
  const int y1 = std::min(h - 1, cy + std::max(size, size2));
  for (int y = y0; y <= y1; ++y) {
    for (int x = x0; x <= x1; ++x) {
      const float dx = static_cast<float>(x - cx);
      const float dy = static_cast<float>(y - cy);
      const float r = std::sqrt(dx * dx + dy * dy);
      bool inside = false;
      float shade = 1.0f;
      switch (shape) {
        case 0:  // Filled disc.
          inside = r <= size;
          break;
        case 1:  // Rectangle.
          inside = std::abs(dx) <= size && std::abs(dy) <= size2;
          break;
        case 2:  // Ring.
          inside = r <= size && r >= 0.6f * size;
          break;
        default:  // Striped (textured) rectangle.
          inside = std::abs(dx) <= size && std::abs(dy) <= size2;
          shade = 0.5f + 0.5f * std::sin(frequency * (dx + dy));
          break;
      }
      if (inside) {
        const Color shaded = {color.r * shade, color.g * shade,
                              color.b * shade};
        canvas->Blend(x, y, shaded, alpha);
      }
    }
  }
}

void AddNoise(Canvas* canvas, std::mt19937* rng) {
  std::normal_distribution<float> noise(0.0f, 6.0f);
  for (int y = 0; y < canvas->height(); ++y) {
    for (int x = 0; x < canvas->width(); ++x) {
      float* p = canvas->At(x, y);
      p[0] += noise(*rng);
      p[1] += noise(*rng);
      p[2] += noise(*rng);
    }
  }
}

bool ParseArgs(int argc, char** argv, GeneratorOptions* options) {
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    const std::string value = argv[i + 1];
    if (flag == "--output") {
      options->output_dir = value;
    } else if (flag == "--prefix") {
      options->prefix = value;
    } else if (flag == "--count") {
      options->count = std::atoi(value.c_str());
    } else if (flag == "--width") {
      options->width = std::atoi(value.c_str());
    } else if (flag == "--height") {
      options->height = std::atoi(value.c_str());
    } else if (flag == "--seed") {
      options->seed = static_cast<unsigned int>(std::atoi(value.c_str()));
    } else {
      return false;
    }
  }
  return argc % 2 == 1 && !options->output_dir.empty() &&
         options->count > 0 && options->width >= 16 &&
         options->height >= 16;
}

}  // namespace

int main(int argc, char** argv) {
  GeneratorOptions options;
  if (!ParseArgs(argc, argv, &options)) {
    std::fprintf(stderr,
                 "Usage: %s --output DIR [--count N] [--width W] "
                 "[--height H] [--seed S] [--prefix NAME]\n",
                 argv[0]);
    return EXIT_FAILURE;
  }
  std::string error;
  if (!gpu_pipeline::MakeDirectories(options.output_dir, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return EXIT_FAILURE;
  }

  for (int index = 0; index < options.count; ++index) {
    std::mt19937 rng(options.seed * 1000003u + index);
    Canvas canvas(options.width, options.height);
    DrawBackground(&canvas, &rng);
    std::uniform_int_distribution<int> shape_count(6, 18);
    const int shapes = shape_count(rng);
    for (int s = 0; s < shapes; ++s) DrawShape(&canvas, &rng);
    AddNoise(&canvas, &rng);

    // Squash the dynamic range so histogram equalization has work to do.
    std::uniform_real_distribution<float> low_dist(30.0f, 110.0f);
    std::uniform_real_distribution<float> range_dist(50.0f, 110.0f);
    const std::vector<uint8_t> bytes =
        canvas.ToBytes(low_dist(rng), range_dist(rng));

    char name[256];
    std::snprintf(name, sizeof(name), "%s_%04d.png", options.prefix.c_str(),
                  index);
    const std::string path = options.output_dir + "/" + name;
    if (!gpu_pipeline::SavePng(path, options.width, options.height, 3, bytes,
                               &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return EXIT_FAILURE;
    }
  }
  std::printf("Wrote %d images of %dx%d to %s\n", options.count,
              options.width, options.height, options.output_dir.c_str());
  return EXIT_SUCCESS;
}
