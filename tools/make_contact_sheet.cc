// Copyright 2026 Sameeksha
//
// Builds a single PNG "contact sheet" for the proof-of-execution artifacts:
// one row per image showing  input | equalized | edges , taken from a run of
// batch_edge_pipeline. Uses only the CPU (it just arranges existing files).
//
// Example:
//   bin/make_contact_sheet --input data/small --results output/small
//       --output output/small_contact_sheet.png --rows 12 --cell 160

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "image.h"
#include "image_io.h"

namespace {

using gpu_pipeline::Image;

constexpr int kGutter = 4;
constexpr int kColumns = 3;

struct SheetOptions {
  std::string input_dir;
  std::string results_dir;
  std::string output_path;
  int rows = 12;
  int cell = 160;
};

// Box-filter resize of `src` to fit inside cell x cell, converted to RGB and
// pasted centered into `sheet` at (left, top).
void Paste(const Image& src, int cell, int left, int top, int sheet_width,
           std::vector<uint8_t>* sheet) {
  const float scale = std::min(static_cast<float>(cell) / src.width,
                               static_cast<float>(cell) / src.height);
  const int dw = std::max(1, static_cast<int>(src.width * scale));
  const int dh = std::max(1, static_cast<int>(src.height * scale));
  const int offset_x = left + (cell - dw) / 2;
  const int offset_y = top + (cell - dh) / 2;
  for (int y = 0; y < dh; ++y) {
    const int sy0 = y * src.height / dh;
    const int sy1 = std::max(sy0 + 1, (y + 1) * src.height / dh);
    for (int x = 0; x < dw; ++x) {
      const int sx0 = x * src.width / dw;
      const int sx1 = std::max(sx0 + 1, (x + 1) * src.width / dw);
      int sum[3] = {0, 0, 0};
      int count = 0;
      for (int sy = sy0; sy < sy1; ++sy) {
        for (int sx = sx0; sx < sx1; ++sx) {
          const uint8_t* p =
              &src.pixels[(sy * src.width + sx) * src.channels];
          for (int c = 0; c < 3; ++c) {
            sum[c] += p[src.channels == 3 ? c : 0];
          }
          ++count;
        }
      }
      uint8_t* out =
          &(*sheet)[3 * ((offset_y + y) * sheet_width + offset_x + x)];
      for (int c = 0; c < 3; ++c) out[c] = static_cast<uint8_t>(sum[c] / count);
    }
  }
}

bool ParseArgs(int argc, char** argv, SheetOptions* options) {
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    const std::string value = argv[i + 1];
    if (flag == "--input") {
      options->input_dir = value;
    } else if (flag == "--results") {
      options->results_dir = value;
    } else if (flag == "--output") {
      options->output_path = value;
    } else if (flag == "--rows") {
      options->rows = std::atoi(value.c_str());
    } else if (flag == "--cell") {
      options->cell = std::atoi(value.c_str());
    } else {
      return false;
    }
  }
  return argc % 2 == 1 && !options->input_dir.empty() &&
         !options->results_dir.empty() && !options->output_path.empty() &&
         options->rows > 0 && options->cell >= 16;
}

}  // namespace

int main(int argc, char** argv) {
  SheetOptions options;
  if (!ParseArgs(argc, argv, &options)) {
    std::fprintf(stderr,
                 "Usage: %s --input DIR --results DIR --output FILE.png "
                 "[--rows N] [--cell PIXELS]\n",
                 argv[0]);
    return EXIT_FAILURE;
  }
  std::vector<std::string> inputs;
  std::string error;
  if (!gpu_pipeline::ListImageFiles(options.input_dir, &inputs, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return EXIT_FAILURE;
  }

  // Collect rows whose outputs exist.
  std::vector<std::vector<Image>> rows;
  for (const std::string& path : inputs) {
    if (static_cast<int>(rows.size()) >= options.rows) break;
    const std::string stem = gpu_pipeline::FileStem(path);
    const std::string candidates[kColumns] = {
        path, options.results_dir + "/" + stem + "_equalized.png",
        options.results_dir + "/" + stem + "_edges.png"};
    std::vector<Image> row(kColumns);
    bool ok = true;
    for (int c = 0; c < kColumns && ok; ++c) {
      ok = gpu_pipeline::LoadImage(candidates[c], &row[c], &error);
    }
    if (ok) rows.push_back(std::move(row));
  }
  if (rows.empty()) {
    std::fprintf(stderr, "No processed images found in %s\n",
                 options.results_dir.c_str());
    return EXIT_FAILURE;
  }

  const int cell = options.cell;
  const int width = kColumns * cell + (kColumns + 1) * kGutter;
  const int height = static_cast<int>(rows.size()) * cell +
                     (static_cast<int>(rows.size()) + 1) * kGutter;
  std::vector<uint8_t> sheet(3 * width * height, 255);
  for (size_t r = 0; r < rows.size(); ++r) {
    for (int c = 0; c < kColumns; ++c) {
      Paste(rows[r][c], cell, kGutter + c * (cell + kGutter),
            kGutter + static_cast<int>(r) * (cell + kGutter), width, &sheet);
    }
  }
  if (!gpu_pipeline::SavePng(options.output_path, width, height, 3, sheet,
                             &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return EXIT_FAILURE;
  }
  std::printf("Wrote contact sheet with %zu rows to %s\n", rows.size(),
              options.output_path.c_str());
  return EXIT_SUCCESS;
}
