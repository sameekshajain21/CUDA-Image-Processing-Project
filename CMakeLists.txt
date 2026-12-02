# Alternative to the Makefile:
#   cmake -S . -B build-cmake && cmake --build build-cmake -j
# Override GPU architectures with -DCMAKE_CUDA_ARCHITECTURES=75 etc.
cmake_minimum_required(VERSION 3.18)
project(cuda_batch_edge_pipeline LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 60 70 75 80)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Keep the CPU reference free of FMA contraction so --verify is bit-exact.
set(HOST_FLAGS -Wall -Wextra -ffp-contract=off)

add_library(image_io STATIC src/image_io.cc)
target_include_directories(image_io PUBLIC src lib)
target_compile_options(image_io PRIVATE -Wno-unused-function
                                        -Wno-missing-field-initializers)

add_library(cpu_reference STATIC src/cpu_reference.cc)
target_include_directories(cpu_reference PUBLIC src)
target_compile_options(cpu_reference PRIVATE ${HOST_FLAGS})

add_executable(batch_edge_pipeline
  src/main.cc
  src/cli_options.cc
  src/gpu_pipeline.cu
  src/gpu_kernels.cu)
target_compile_options(batch_edge_pipeline PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${HOST_FLAGS}>
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
target_link_libraries(batch_edge_pipeline PRIVATE image_io cpu_reference)

add_executable(generate_dataset tools/generate_dataset.cc)
target_link_libraries(generate_dataset PRIVATE image_io)

add_executable(make_contact_sheet tools/make_contact_sheet.cc)
target_link_libraries(make_contact_sheet PRIVATE image_io)

enable_testing()
add_executable(pixel_ops_test tests/pixel_ops_test.cc)
target_compile_options(pixel_ops_test PRIVATE ${HOST_FLAGS})
target_link_libraries(pixel_ops_test PRIVATE cpu_reference)
add_test(NAME pixel_ops_test COMMAND pixel_ops_test)

set_target_properties(batch_edge_pipeline generate_dataset make_contact_sheet
  pixel_ops_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)
