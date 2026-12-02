// Copyright 2026 Sameeksha

#include "image_io.h"

#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_FAILURE_USERMSG
#include "stb_image.h"  // NOLINT(build/include_subdir)
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"  // NOLINT(build/include_subdir)

namespace gpu_pipeline {

namespace {

std::string ToLower(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return text;
}

std::string Extension(const std::string& path) {
  const size_t slash = path.find_last_of('/');
  const size_t dot = path.find_last_of('.');
  if (dot == std::string::npos ||
      (slash != std::string::npos && dot < slash)) {
    return "";
  }
  return path.substr(dot);
}

bool IsRegularFile(const std::string& path) {
  struct stat info;
  return stat(path.c_str(), &info) == 0 && S_ISREG(info.st_mode);
}

bool IsDirectory(const std::string& path) {
  struct stat info;
  return stat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
}

bool HasImageExtension(const std::string& path) {
  static const char* const kImageExtensions[] = {
      ".png", ".jpg", ".jpeg", ".bmp", ".tga",
      ".gif", ".pgm", ".ppm", ".pnm"};
  const std::string extension = ToLower(Extension(path));
  for (const char* known : kImageExtensions) {
    if (extension == known) return true;
  }
  return false;
}

}  // namespace

bool LoadImage(const std::string& path, Image* image, std::string* error) {
  int width = 0;
  int height = 0;
  int file_channels = 0;
  if (!stbi_info(path.c_str(), &width, &height, &file_channels)) {
    *error = std::string("cannot read header: ") + stbi_failure_reason();
    return false;
  }
  const int wanted_channels = file_channels >= 3 ? 3 : 1;
  stbi_uc* data = stbi_load(path.c_str(), &width, &height, &file_channels,
                            wanted_channels);
  if (data == nullptr) {
    *error = std::string("cannot decode: ") + stbi_failure_reason();
    return false;
  }
  image->width = width;
  image->height = height;
  image->channels = wanted_channels;
  const size_t num_bytes = static_cast<size_t>(width) * height *
                           wanted_channels;
  image->pixels.assign(data, data + num_bytes);
  stbi_image_free(data);
  return true;
}

bool SavePng(const std::string& path, int width, int height, int channels,
             const std::vector<uint8_t>& pixels, std::string* error) {
  const size_t expected = static_cast<size_t>(width) * height * channels;
  if (pixels.size() != expected) {
    *error = "pixel buffer has the wrong size";
    return false;
  }
  if (!stbi_write_png(path.c_str(), width, height, channels, pixels.data(),
                      width * channels)) {
    *error = "stbi_write_png failed for " + path;
    return false;
  }
  return true;
}

bool ListImageFiles(const std::string& directory,
                    std::vector<std::string>* files, std::string* error) {
  DIR* dir = opendir(directory.c_str());
  if (dir == nullptr) {
    *error = "cannot open directory '" + directory +
             "': " + std::strerror(errno);
    return false;
  }
  files->clear();
  while (const dirent* entry = readdir(dir)) {
    const std::string path = directory + "/" + entry->d_name;
    if (HasImageExtension(path) && IsRegularFile(path)) {
      files->push_back(path);
    }
  }
  closedir(dir);
  std::sort(files->begin(), files->end());
  return true;
}

std::string FileStem(const std::string& path) {
  const size_t slash = path.find_last_of('/');
  std::string name =
      slash == std::string::npos ? path : path.substr(slash + 1);
  const size_t dot = name.find_last_of('.');
  if (dot != std::string::npos && dot > 0) name.resize(dot);
  return name;
}

bool MakeDirectories(const std::string& path, std::string* error) {
  if (path.empty()) return true;
  size_t position = 0;
  while (position != std::string::npos) {
    position = path.find('/', position + 1);
    const std::string prefix = path.substr(0, position);
    if (prefix.empty() || IsDirectory(prefix)) continue;
    if (mkdir(prefix.c_str(), 0755) != 0 && errno != EEXIST) {
      *error = "cannot create '" + prefix + "': " + std::strerror(errno);
      return false;
    }
  }
  return true;
}

}  // namespace gpu_pipeline
