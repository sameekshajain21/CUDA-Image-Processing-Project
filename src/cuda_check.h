// Copyright 2026 Sameeksha
//
// Error checking for CUDA runtime calls. Following the Google C++ style guide
// (no exceptions), a failed call prints the failing expression and location
// and terminates the process.

#ifndef SRC_CUDA_CHECK_H_
#define SRC_CUDA_CHECK_H_

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace gpu_pipeline {

inline void CheckCuda(cudaError_t status, const char* expression,
                      const char* file, int line) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA error at %s:%d\n  %s\n  -> %s (%s)\n", file,
                 line, expression, cudaGetErrorString(status),
                 cudaGetErrorName(status));
    std::exit(EXIT_FAILURE);
  }
}

}  // namespace gpu_pipeline

#define CUDA_CHECK(expression) \
  ::gpu_pipeline::CheckCuda((expression), #expression, __FILE__, __LINE__)

// Checks for launch-configuration errors right after a kernel launch.
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

#endif  // SRC_CUDA_CHECK_H_
