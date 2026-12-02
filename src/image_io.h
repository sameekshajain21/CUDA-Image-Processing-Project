// Copyright 2026 Sameeksha
//
// Image file input/output built on the single-header stb libraries in lib/.
// Supported inputs: PNG, JPEG, BMP, TGA, GIF (first frame), PGM/PPM.
// Outputs are always written as PNG.

#ifndef SRC_IMAGE_IO_H_
#define SRC_IMAGE_IO_H_

#include <cstdint>
#include <string>
#include <vector>

#include "image.h"

namespace gpu_pipeline {

// Loads `path` into `image`. RGBA is reduced to RGB and gray+alpha to gray,
// so `image->channels` is always 1 or 3. Returns false and fills `error` on
// failure.
bool LoadImage(const std::string& path, Image* image, std::string* error);

// Writes an 8-bit PNG. `channels` must be 1, 3 or 4.
bool SavePng(const std::string& path, int width, int height, int channels,
             const std::vector<uint8_t>& pixels, std::string* error);

// Returns the image files (by extension) directly inside `directory`, sorted
// by name so runs are reproducible. Returns false if the directory cannot be
// read.
bool ListImageFiles(const std::string& directory,
                    std::vector<std::string>* files, std::string* error);

// "data/foo/bar.png" -> "bar".
std::string FileStem(const std::string& path);

// Creates `path` and any missing parents (like mkdir -p).
bool MakeDirectories(const std::string& path, std::string* error);

}  // namespace gpu_pipeline

#endif  // SRC_IMAGE_IO_H_
