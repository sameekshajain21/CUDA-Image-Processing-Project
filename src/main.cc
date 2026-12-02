// Copyright 2026 Sameeksha
//
// batch_edge_pipeline: loads a directory of images, runs each one through the
// CUDA pipeline (gray -> equalize -> blur -> Sobel) with multiple streams,
// writes the results as PNG, and records a run log plus per-image metrics as
// proof of execution. Optionally verifies GPU output against a CPU reference.

#include <chrono>  // NOLINT(build/c++11)
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cli_options.h"
#include "cpu_reference.h"
#include "gpu_pipeline.h"
#include "image.h"
#include "image_io.h"

namespace gpu_pipeline {
namespace {

using Clock = std::chrono::steady_clock;

double MillisecondsSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

std::string Format(const char* format, ...) {
  char buffer[1024];
  va_list args;
  va_start(args, format);
  std::vsnprintf(buffer, sizeof(buffer), format, args);
  va_end(args);
  return buffer;
}

std::string Timestamp() {
  const std::time_t now = std::time(nullptr);
  char buffer[64];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S",
                std::localtime(&now));  // NOLINT(runtime/threadsafe_fn)
  return buffer;
}

// Writes every line to stdout and to the run-log file.
class RunLogger {
 public:
  bool Open(const std::string& path, std::string* error) {
    file_.open(path);
    if (!file_) {
      *error = "cannot open log file " + path;
      return false;
    }
    return true;
  }

  void Line(const std::string& text) {
    std::printf("%s\n", text.c_str());
    std::fflush(stdout);
    file_ << text << '\n';
    file_.flush();
  }

 private:
  std::ofstream file_;
};

struct RunStats {
  int64_t images_processed = 0;
  int64_t images_failed = 0;
  int64_t images_saved = 0;
  int64_t total_pixels = 0;
  double gpu_ms_sum = 0.0;
  double decode_ms = 0.0;
  double save_ms = 0.0;
  // Verification.
  int64_t images_verified = 0;
  int64_t verification_failures = 0;
  double verify_cpu_ms = 0.0;
  double verify_gpu_ms = 0.0;
  double verify_wall_ms = 0.0;  // Excluded from throughput numbers.
};

// Everything the result callback needs.
class ResultHandler {
 public:
  ResultHandler(const CliOptions& options, const std::vector<float>& weights,
                int64_t total_jobs, RunLogger* logger, std::ofstream* csv,
                RunStats* stats)
      : options_(options),
        weights_(weights),
        total_jobs_(total_jobs),
        logger_(logger),
        csv_(csv),
        stats_(stats) {}

  bool NeedsVerification(int64_t job_id) const {
    return options_.verify_count < 0 || job_id < options_.verify_count;
  }

  void RememberInput(int64_t job_id, Image image) {
    pending_inputs_[job_id] = std::move(image);
  }

  void Handle(GpuJobResult result) {
    ++stats_->images_processed;
    stats_->total_pixels +=
        static_cast<int64_t>(result.width) * result.height;
    stats_->gpu_ms_sum += result.gpu_milliseconds;

    const bool save = options_.save_count < 0 ||
                      result.job_id < options_.save_count;
    if (save) SaveOutputs(result);

    std::string verdict = "-";
    if (NeedsVerification(result.job_id)) {
      verdict = Verify(result) ? "PASS" : "FAIL";
    }

    logger_->Line(Format(
        "[%5lld/%lld] %-28s %5dx%-5d gpu %8.3f ms  saved=%s  verify=%s",
        static_cast<long long>(result.job_id + 1),  // NOLINT(runtime/int)
        static_cast<long long>(total_jobs_),        // NOLINT(runtime/int)
        result.name.c_str(), result.width, result.height,
        result.gpu_milliseconds, save ? "yes" : "no", verdict.c_str()));
    (*csv_) << result.job_id << ',' << result.name << ',' << result.width
            << ',' << result.height << ','
            << Format("%.4f", result.gpu_milliseconds) << ','
            << (save ? 1 : 0) << ',' << verdict << '\n';
  }

 private:
  void SaveOutputs(const GpuJobResult& result) {
    const Clock::time_point start = Clock::now();
    const std::string base = options_.output_dir + "/" + result.name;
    std::vector<std::pair<std::string, const std::vector<uint8_t>*>> files =
        {{base + "_equalized.png", &result.outputs.equalized},
         {base + "_edges.png", &result.outputs.edges}};
    if (options_.save_all_stages) {
      files.push_back({base + "_gray.png", &result.outputs.gray});
      files.push_back({base + "_blurred.png", &result.outputs.blurred});
    }
    for (const auto& file : files) {
      std::string error;
      if (!SavePng(file.first, result.width, result.height, 1, *file.second,
                   &error)) {
        logger_->Line("WARNING: " + error);
      }
    }
    ++stats_->images_saved;
    stats_->save_ms += MillisecondsSince(start);
  }

  bool Verify(const GpuJobResult& result) {
    const Clock::time_point wall_start = Clock::now();
    auto it = pending_inputs_.find(result.job_id);
    if (it == pending_inputs_.end()) return false;

    StageOutputs expected;
    const Clock::time_point cpu_start = Clock::now();
    RunCpuPipeline(it->second, weights_, options_.threshold, &expected);
    const double cpu_ms = MillisecondsSince(cpu_start);
    pending_inputs_.erase(it);

    bool passed = true;
    const std::pair<const char*, std::pair<const std::vector<uint8_t>*,
                                           const std::vector<uint8_t>*>>
        stages[] = {
            {"gray", {&expected.gray, &result.outputs.gray}},
            {"equalized", {&expected.equalized, &result.outputs.equalized}},
            {"blurred", {&expected.blurred, &result.outputs.blurred}},
            {"edges", {&expected.edges, &result.outputs.edges}},
        };
    for (const auto& stage : stages) {
      const std::vector<uint8_t>& actual = *stage.second.second;
      if (actual.empty()) continue;  // Stage not copied back.
      const DiffStats diff = CompareBuffers(*stage.second.first, actual);
      if (diff.size_mismatch || diff.mismatched != 0) {
        passed = false;
        logger_->Line(Format(
            "  VERIFY FAIL %s stage %s: %lld pixels differ, max |diff| %d",
            result.name.c_str(), stage.first,
            static_cast<long long>(diff.mismatched),  // NOLINT(runtime/int)
            diff.max_abs_diff));
      }
    }
    ++stats_->images_verified;
    if (!passed) ++stats_->verification_failures;
    stats_->verify_cpu_ms += cpu_ms;
    stats_->verify_gpu_ms += result.gpu_milliseconds;
    stats_->verify_wall_ms += MillisecondsSince(wall_start);
    return passed;
  }

  const CliOptions& options_;
  const std::vector<float>& weights_;
  const int64_t total_jobs_;
  RunLogger* logger_;
  std::ofstream* csv_;
  RunStats* stats_;
  std::unordered_map<int64_t, Image> pending_inputs_;
};

void LogSummary(const RunStats& stats, double wall_ms, RunLogger* logger) {
  const double pipeline_ms = wall_ms - stats.verify_wall_ms;
  const double megapixels = stats.total_pixels / 1.0e6;
  logger->Line("");
  logger->Line("================ Summary ================");
  logger->Line(Format("Images processed on GPU : %lld",
                      static_cast<long long>(  // NOLINT(runtime/int)
                          stats.images_processed)));
  logger->Line(Format("Images failed to load   : %lld",
                      static_cast<long long>(  // NOLINT(runtime/int)
                          stats.images_failed)));
  logger->Line(Format("Images with saved output: %lld",
                      static_cast<long long>(  // NOLINT(runtime/int)
                          stats.images_saved)));
  logger->Line(Format("Total pixels            : %.2f MPix", megapixels));
  logger->Line(Format("Wall time (end to end)  : %.1f ms", wall_ms));
  logger->Line(Format("  of which decode       : %.1f ms", stats.decode_ms));
  logger->Line(Format("  of which PNG writes   : %.1f ms", stats.save_ms));
  logger->Line(Format("  of which CPU verify   : %.1f ms",
                      stats.verify_wall_ms));
  logger->Line(Format("Sum of per-image GPU ms : %.1f ms", stats.gpu_ms_sum));
  if (pipeline_ms > 0.0) {
    logger->Line(Format("Throughput (excl. verify): %.1f images/s, "
                        "%.1f MPix/s",
                        stats.images_processed / (pipeline_ms / 1000.0),
                        megapixels / (pipeline_ms / 1000.0)));
  }
  if (stats.images_verified > 0) {
    logger->Line(Format(
        "Verification            : %lld/%lld images bit-exact vs CPU",
        static_cast<long long>(  // NOLINT(runtime/int)
            stats.images_verified - stats.verification_failures),
        static_cast<long long>(stats.images_verified)));  // NOLINT
    if (stats.verify_gpu_ms > 0.0) {
      logger->Line(Format(
          "CPU reference vs GPU    : %.1f ms vs %.1f ms (%.1fx speedup, "
          "GPU time incl. transfers)",
          stats.verify_cpu_ms, stats.verify_gpu_ms,
          stats.verify_cpu_ms / stats.verify_gpu_ms));
    }
  }
}

int Run(int argc, char** argv) {
  CliOptions options;
  std::string error;
  if (!ParseCliOptions(argc, argv, &options, &error)) {
    std::fprintf(stderr, "Error: %s\n\n%s", error.c_str(),
                 UsageText(argv[0]).c_str());
    return EXIT_FAILURE;
  }
  if (options.show_help) {
    std::printf("%s", UsageText(argv[0]).c_str());
    return EXIT_SUCCESS;
  }

  if (!MakeDirectories(options.output_dir, &error)) {
    std::fprintf(stderr, "Error: %s\n", error.c_str());
    return EXIT_FAILURE;
  }

  RunLogger logger;
  if (!logger.Open(options.log_path, &error)) {
    std::fprintf(stderr, "Error: %s\n", error.c_str());
    return EXIT_FAILURE;
  }
  std::ofstream csv(options.csv_path);
  if (!csv) {
    std::fprintf(stderr, "Error: cannot open %s\n", options.csv_path.c_str());
    return EXIT_FAILURE;
  }
  csv << "job_id,name,width,height,gpu_ms,saved,verify\n";

  std::vector<std::string> files;
  if (!ListImageFiles(options.input_dir, &files, &error)) {
    std::fprintf(stderr, "Error: %s\n", error.c_str());
    return EXIT_FAILURE;
  }
  if (options.max_images >= 0 &&
      files.size() > static_cast<size_t>(options.max_images)) {
    files.resize(options.max_images);
  }
  if (files.empty()) {
    std::fprintf(stderr, "Error: no images found in %s\n",
                 options.input_dir.c_str());
    return EXIT_FAILURE;
  }

  std::string command_line = argv[0];
  for (int i = 1; i < argc; ++i) command_line += std::string(" ") + argv[i];

  PipelineConfig config;
  config.device_id = options.device_id;
  config.num_streams = options.num_streams;
  config.blur_weights = MakeGaussianWeights(options.sigma);
  config.edge_threshold = options.threshold;
  config.return_all_stages =
      options.save_all_stages || options.verify_count != 0;

  RunStats stats;
  ResultHandler handler(options, config.blur_weights,
                        static_cast<int64_t>(files.size()), &logger, &csv,
                        &stats);
  GpuBatchProcessor processor(
      config, [&handler](GpuJobResult result) {
        handler.Handle(std::move(result));
      });

  logger.Line("========== CUDA batch edge pipeline ==========");
  logger.Line("Started      : " + Timestamp());
  logger.Line("Command      : " + command_line);
  logger.Line("GPU          : " + processor.DeviceDescription());
  logger.Line(Format("Input        : %s (%zu images)",
                     options.input_dir.c_str(), files.size()));
  logger.Line("Output       : " + options.output_dir);
  logger.Line(Format("Pipeline     : gray -> equalize -> blur(sigma=%.2f, "
                     "%zu taps) -> sobel(%s)",
                     options.sigma, config.blur_weights.size(),
                     options.threshold < 0
                         ? "magnitude"
                         : Format("threshold=%d", options.threshold).c_str()));
  logger.Line(Format("Streams      : %d", options.num_streams));
  logger.Line("");

  const Clock::time_point wall_start = Clock::now();
  int64_t job_id = 0;
  for (const std::string& path : files) {
    Image image;
    const Clock::time_point decode_start = Clock::now();
    const bool loaded = LoadImage(path, &image, &error);
    stats.decode_ms += MillisecondsSince(decode_start);
    if (!loaded) {
      ++stats.images_failed;
      logger.Line("WARNING: skipping " + path + ": " + error);
      continue;
    }
    if (handler.NeedsVerification(job_id)) {
      handler.RememberInput(job_id, image);
    }
    processor.Submit(job_id, FileStem(path), image);
    ++job_id;
  }
  processor.Flush();
  const double wall_ms = MillisecondsSince(wall_start);

  LogSummary(stats, wall_ms, &logger);
  logger.Line("Finished     : " + Timestamp());
  logger.Line("Log          : " + options.log_path);
  logger.Line("Metrics CSV  : " + options.csv_path);

  return stats.verification_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace
}  // namespace gpu_pipeline

int main(int argc, char** argv) { return gpu_pipeline::Run(argc, argv); }
