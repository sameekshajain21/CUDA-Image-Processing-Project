# Build for the CUDA batch edge pipeline.
#
#   make            build everything (needs nvcc)
#   make tools      build only the CPU helper tools (dataset generator,
#                   contact sheet) - no CUDA needed
#   make test       build and run the host unit tests - no CUDA needed
#   make lint       run cpplint (Google C++ style) over the sources
#   make run        build and execute ./run.sh
#   make clean
#
# Override the GPU architectures if needed, e.g.  make GENCODE="-arch=sm_75"

NVCC     ?= nvcc
CXX      ?= g++
BIN_DIR  := bin
OBJ_DIR  := build

GENCODE  ?= -gencode arch=compute_60,code=sm_60 \
            -gencode arch=compute_70,code=sm_70 \
            -gencode arch=compute_75,code=sm_75 \
            -gencode arch=compute_80,code=sm_80 \
            -gencode arch=compute_80,code=compute_80

INCLUDES := -Isrc -Ilib
# -ffp-contract=off keeps the CPU reference free of fused multiply-adds so it
# matches the GPU bit for bit (the device code uses __fmul_rn/__fadd_rn).
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -ffp-contract=off $(INCLUDES)
NVCCFLAGS := -O3 -std=c++17 -lineinfo $(GENCODE) $(INCLUDES) \
             -Xcompiler -Wall
LDLIBS   :=

PIPELINE := $(BIN_DIR)/batch_edge_pipeline
GENERATOR := $(BIN_DIR)/generate_dataset
SHEET    := $(BIN_DIR)/make_contact_sheet
TEST     := $(BIN_DIR)/pixel_ops_test

HOST_OBJS := $(OBJ_DIR)/main.o $(OBJ_DIR)/cli_options.o \
             $(OBJ_DIR)/cpu_reference.o $(OBJ_DIR)/image_io.o
CUDA_OBJS := $(OBJ_DIR)/gpu_pipeline.o $(OBJ_DIR)/gpu_kernels.o

.PHONY: all tools test lint run clean

all: $(PIPELINE) tools

tools: $(GENERATOR) $(SHEET)

$(PIPELINE): $(HOST_OBJS) $(CUDA_OBJS) | $(BIN_DIR)
	$(NVCC) $(GENCODE) -o $@ $^ $(LDLIBS)

$(GENERATOR): $(OBJ_DIR)/generate_dataset.o $(OBJ_DIR)/image_io.o | $(BIN_DIR)
	$(CXX) -o $@ $^ $(LDLIBS)

$(SHEET): $(OBJ_DIR)/make_contact_sheet.o $(OBJ_DIR)/image_io.o | $(BIN_DIR)
	$(CXX) -o $@ $^ $(LDLIBS)

$(TEST): $(OBJ_DIR)/pixel_ops_test.o $(OBJ_DIR)/cpu_reference.o | $(BIN_DIR)
	$(CXX) -o $@ $^

test: $(TEST)
	./$(TEST)

$(OBJ_DIR)/%.o: src/%.cc src/*.h | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: src/%.cu src/*.h src/*.cuh | $(OBJ_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: tools/%.cc src/*.h | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: tests/%.cc src/*.h | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# stb is third-party code; don't drown our own warnings in its warnings.
$(OBJ_DIR)/image_io.o: CXXFLAGS += -Wno-unused-function \
                                   -Wno-missing-field-initializers

$(BIN_DIR) $(OBJ_DIR):
	mkdir -p $@

lint:
	cpplint --recursive --extensions=cc,h,cu,cuh src tools tests

run: all
	./run.sh

clean:
	rm -rf $(BIN_DIR) $(OBJ_DIR)
