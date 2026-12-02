// Copyright 2026 Sameeksha

#include "cli_options.h"

#include <cerrno>
#include <cstdlib>
#include <sstream>
#include <string>

#include "pixel_ops.h"

namespace gpu_pipeline {

namespace {

bool ParseInt(const std::string& text, int* value) {
  if (text.empty()) return false;
  char* end = nullptr;
  errno = 0;
  const long parsed = std::strtol(text.c_str(), &end, 10);  // NOLINT
  if (errno != 0 || *end != '\0' || parsed < -1000000000L ||
      parsed > 1000000000L) {
    return false;
  }
  *value = static_cast<int>(parsed);
  return true;
}

bool ParseFloat(const std::string& text, float* value) {
  if (text.empty()) return false;
  char* end = nullptr;
  errno = 0;
  const float parsed = std::strtof(text.c_str(), &end);
  if (errno != 0 || *end != '\0') return false;
  *value = parsed;
  return true;
}

}  // namespace

std::string UsageText(const char* program_name) {
  std::ostringstream out;
  out << "Usage: " << program_name << " --input DIR [options]\n"
      << "\n"
      << "Runs every image in DIR through a CUDA pipeline:\n"
      << "  RGB->gray, histogram equalization, Gaussian blur, Sobel edges.\n"
      << "\n"
      << "Options:\n"
      << "  -i, --input DIR      Directory of input images (required).\n"
      << "  -o, --output DIR     Output directory (default: output).\n"
      << "  -s, --sigma F        Gaussian sigma, 0 < F <= 5 (default 1.4).\n"
      << "  -t, --threshold N    Binary edge threshold 0..1500; -1 writes\n"
      << "                       the gradient magnitude (default -1).\n"
      << "      --streams N      CUDA streams in flight, 1..32 (default 4).\n"
      << "      --device N       CUDA device index (default 0).\n"
      << "      --max-images N   Process at most N images (default all).\n"
      << "      --save-count N   Write outputs for the first N images only;\n"
      << "                       all images are still processed (default\n"
      << "                       all).\n"
      << "      --save-stages    Also write the gray and blurred stages.\n"
      << "      --verify N       Check the first N GPU results byte-for-byte\n"
      << "                       against the CPU reference; -1 = all.\n"
      << "      --log PATH       Run log (default OUTPUT/run_log.txt).\n"
      << "      --csv PATH       Per-image metrics (default\n"
      << "                       OUTPUT/metrics.csv).\n"
      << "  -h, --help           Show this message.\n";
  return out.str();
}

bool ParseCliOptions(int argc, char** argv, CliOptions* options,
                     std::string* error) {
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "-h" || flag == "--help") {
      options->show_help = true;
      return true;
    }
    if (flag == "--save-stages") {
      options->save_all_stages = true;
      continue;
    }
    if (i + 1 >= argc) {
      *error = "missing value for " + flag;
      return false;
    }
    const std::string value = argv[++i];
    bool ok = true;
    if (flag == "-i" || flag == "--input") {
      options->input_dir = value;
    } else if (flag == "-o" || flag == "--output") {
      options->output_dir = value;
    } else if (flag == "--log") {
      options->log_path = value;
    } else if (flag == "--csv") {
      options->csv_path = value;
    } else if (flag == "-s" || flag == "--sigma") {
      ok = ParseFloat(value, &options->sigma);
    } else if (flag == "-t" || flag == "--threshold") {
      ok = ParseInt(value, &options->threshold);
    } else if (flag == "--streams") {
      ok = ParseInt(value, &options->num_streams);
    } else if (flag == "--device") {
      ok = ParseInt(value, &options->device_id);
    } else if (flag == "--max-images") {
      ok = ParseInt(value, &options->max_images);
    } else if (flag == "--save-count") {
      ok = ParseInt(value, &options->save_count);
    } else if (flag == "--verify") {
      ok = ParseInt(value, &options->verify_count);
    } else {
      *error = "unknown option " + flag;
      return false;
    }
    if (!ok) {
      *error = "invalid value '" + value + "' for " + flag;
      return false;
    }
  }

  if (options->input_dir.empty()) {
    *error = "--input is required";
    return false;
  }
  if (!(options->sigma > 0.0f) ||
      options->sigma > kMaxBlurRadius / 3.0f) {
    *error = "--sigma must be in (0, 5]";
    return false;
  }
  if (options->threshold < -1 || options->threshold > 1500) {
    *error = "--threshold must be -1 or in [0, 1500]";
    return false;
  }
  if (options->num_streams < 1 || options->num_streams > 32) {
    *error = "--streams must be in [1, 32]";
    return false;
  }
  if (options->max_images < -1 || options->save_count < -1 ||
      options->verify_count < -1) {
    *error = "--max-images, --save-count and --verify must be >= -1";
    return false;
  }
  if (options->log_path.empty()) {
    options->log_path = options->output_dir + "/run_log.txt";
  }
  if (options->csv_path.empty()) {
    options->csv_path = options->output_dir + "/metrics.csv";
  }
  return true;
}

}  // namespace gpu_pipeline
