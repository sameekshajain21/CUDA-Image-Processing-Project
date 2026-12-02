// Copyright 2026 Sameeksha
//
// Command-line parsing for the batch_edge_pipeline executable.

#ifndef SRC_CLI_OPTIONS_H_
#define SRC_CLI_OPTIONS_H_

#include <string>

namespace gpu_pipeline {

struct CliOptions {
  std::string input_dir;
  std::string output_dir = "output";
  std::string log_path;  // Defaults to <output_dir>/run_log.txt.
  std::string csv_path;  // Defaults to <output_dir>/metrics.csv.
  float sigma = 1.4f;
  int threshold = -1;
  int num_streams = 4;
  int device_id = 0;
  int max_images = -1;  // -1: all images in the directory.
  int save_count = -1;  // -1: save outputs of every image.
  int verify_count = 0;  // Number of images to check against the CPU.
  bool save_all_stages = false;
  bool show_help = false;
};

// Parses argv into `options`. Returns false and fills `error` on invalid
// input. Applies defaults that depend on other options (log and csv paths).
bool ParseCliOptions(int argc, char** argv, CliOptions* options,
                     std::string* error);

std::string UsageText(const char* program_name);

}  // namespace gpu_pipeline

#endif  // SRC_CLI_OPTIONS_H_
