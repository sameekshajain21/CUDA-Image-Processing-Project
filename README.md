# CUDA Batch Edge Pipeline

GPU batch image processing for the *CUDA at Scale for the Enterprise*
independent project.

## Overview

`batch_edge_pipeline` takes a directory of images (hundreds of small images or
tens of large ones) and runs every image through a four-stage pipeline built
from **custom CUDA kernels**:

```
RGB image ──► 1. grayscale ──► 2. histogram equalization ──► 3. Gaussian blur ──► 4. Sobel edges
               (BT.601 luma)    (histogram → scan → LUT)       (separable, tiled)    (magnitude or
                                                                                      binary map)
```

The result is a contrast-normalized, noise-suppressed edge map for each
image. The same chain is a common preprocessing step before feature
extraction, OCR or object detection. The interesting part is doing it **at
scale**:

* **Several CUDA streams in flight.** Each stream owns a set of
  page-locked host buffers and device buffers. While image *n* is on the
  GPU, the CPU is already decoding image *n+1* and enqueuing it on the next
  stream, so host→device copies, kernels and device→host copies of
  different images overlap.
* **No allocations in the steady state.** Buffers grow once to the largest
  image a stream has seen and are reused for every later image.
* **Bit-exact verification.** A CPU reference implementation shares the
  per-pixel math with the kernels (`src/pixel_ops.h`). With `--verify N`
  the first *N* GPU results are compared byte for byte against it, and the
  run log reports the CPU-vs-GPU speedup.
* **Proof of execution built in.** Each run writes a timestamped log
  (GPU model, command line, one line per image, summary), a per-image CSV
  with GPU times, the output PNGs and contact sheets.

The CPU is used only to decode and encode files and to check correctness.
All image processing in the pipeline runs on the GPU.

## The kernels

All kernels are in `src/gpu_kernels.cu`.

| Stage | Kernel(s) | GPU techniques used |
|---|---|---|
| Grayscale | `RgbToGrayKernel` | Grid-stride loop; fixed-point luma `(77R+150G+29B+128)>>8`, so results are exact |
| Histogram | `HistogramKernel` | **Privatized histograms in shared memory.** Each block counts into its own 256-bin shared histogram with cheap shared atomics, then merges into global memory once. Grid is capped at 4 blocks/SM so the merge cost is amortized |
| CDF → LUT | `BuildEqualizationLutKernel` | One 256-thread block runs a **Hillis–Steele inclusive scan** in shared memory, a shared `atomicMin` finds the first non-zero CDF value, and integer math builds the 256-entry LUT |
| Apply LUT | `ApplyLutKernel` | LUT staged in shared memory |
| Gaussian blur | `BlurRowsKernel`, `BlurColumnsKernel` | **Separable** (2·(2r+1) instead of (2r+1)² taps per pixel); weights in **`__constant__` memory** (all threads read the same tap, so the constant cache broadcasts it); 32×8 **shared-memory tiles with a halo** of `r` pixels, so each input pixel is read from global memory once per block, not 2r+1 times; float intermediate between the passes to avoid double rounding |
| Sobel | `SobelKernel` | 16×16 tile + 1-pixel halo (18×18) loaded cooperatively into shared memory; the threshold test compares squared integers |

Borders use clamp-to-edge in every stage.

### Making the GPU and CPU agree to the last bit

Floating-point blur results usually differ slightly between GPU and CPU,
because `nvcc` fuses `a*b+c` into a single FMA instruction (one rounding)
while the CPU rounds twice. One grey level of difference after the blur can
become several levels after Sobel, so a tolerance-based check would hide
real bugs. To make the comparison exact:

* the device code uses `__fmul_rn` / `__fadd_rn`, which `nvcc` never fuses,
* the host code is compiled with `-ffp-contract=off`,
* both sides sum the taps in the same order with the same float weights,
* everything else (luma, LUT, Sobel threshold) is integer arithmetic, and
  `sqrtf` is correctly rounded on both sides as long as `--use_fast_math`
  is off.

As a result, `--verify` asserts that **zero** pixels differ. To check the
check, I deliberately shifted the blur halo by one pixel. Every verified
image then failed, with differences of up to 150 grey levels.

## Code Organization

```bin/```
Executables built by `make`: `batch_edge_pipeline` (the GPU program),
`generate_dataset`, `make_contact_sheet` and `pixel_ops_test`. Git-ignored.

```data/```
Input images. They are not committed: `run.sh` regenerates the synthetic
sets deterministically, and `scripts/download_sipi.sh` fetches real
photographs from USC-SIPI. See `data/README.md`.

```lib/```
Third-party single-header libraries: `stb_image.h` and
`stb_image_write.h` (public domain / MIT) for image I/O.

```src/```
| File | Purpose |
|---|---|
| `main.cc` | Program flow: list → decode → submit to GPU → save/verify/log |
| `cli_options.{h,cc}` | Command-line parsing and validation |
| `gpu_pipeline.{h,cu}` | `GpuBatchProcessor`: streams, pinned buffers, events, result callback (CUDA-free header via pimpl) |
| `gpu_kernels.{cuh,cu}` | The CUDA kernels and their launchers |
| `pixel_ops.h` | `__host__ __device__` per-pixel math shared by GPU and CPU |
| `cpu_reference.{h,cc}` | Single-threaded reference pipeline for `--verify` |
| `image_io.{h,cc}` | PNG/JPEG/BMP/PGM… loading and PNG writing, directory listing |
| `cuda_check.h` | `CUDA_CHECK` error handling (no exceptions, per the Google style guide) |

```tools/```
CPU-only helpers: `generate_dataset.cc` (deterministic synthetic scenes) and
`make_contact_sheet.cc` (*input | equalized | edges* grids for the proof
images).

```tests/```
`pixel_ops_test.cc`: host unit tests for the shared math and the CPU
reference (`make test`, no GPU needed).

```scripts/```
`download_sipi.sh` + `convert_to_png.py` (optional real-photo dataset) and
`summarize_results.sh` (collects the logged numbers into
`output/RESULTS.md`).

```output/```
Proof-of-execution artifacts committed after a run (see below).

```README.md```
This file.

```INSTALL```
Requirements and build steps for Linux, Windows (WSL/CMake) and macOS.

```Makefile``` / ```CMakeLists.txt```
Two ways to build. `make lint` runs `cpplint` (Google C++ style;
`CPPLINT.cfg` sets the options) and passes cleanly.

```run_in_colab.ipynb```
Runs the whole project on a free Google Colab GPU: upload the zip, choose
Run all, and download the results.

```run.sh```
One command that builds everything, prepares the data, runs all
experiments and collects the artifacts. With arguments it simply forwards
them to the pipeline.

## Building and running

```bash
make            # needs nvcc; e.g. make GENCODE="-arch=sm_75" for a T4
make test       # host unit tests
./run.sh        # full demo → output/
```

To run your own images:

```bash
./bin/batch_edge_pipeline --input path/to/images --output output/mine \
    --streams 4 --sigma 1.4 --verify 10
```

### Command-line interface

```
Usage: batch_edge_pipeline --input DIR [options]
  -i, --input DIR      Directory of input images (required).
  -o, --output DIR     Output directory (default: output).
  -s, --sigma F        Gaussian sigma, 0 < F <= 5 (default 1.4).
  -t, --threshold N    Binary edge threshold 0..1500; -1 writes
                       the gradient magnitude (default -1).
      --streams N      CUDA streams in flight, 1..32 (default 4).
      --device N       CUDA device index (default 0).
      --max-images N   Process at most N images (default all).
      --save-count N   Write outputs for the first N images only;
                       all images are still processed (default all).
      --save-stages    Also write the gray and blurred stages.
      --verify N       Check the first N GPU results byte-for-byte
                       against the CPU reference; -1 = all.
      --log PATH       Run log (default OUTPUT/run_log.txt).
      --csv PATH       Per-image metrics (default OUTPUT/metrics.csv).
  -h, --help           Show this message.
```

For each input `name.png` the program writes `name_equalized.png` and
`name_edges.png` (plus `name_gray.png` and `name_blurred.png` with
`--save-stages`). The exit code is non-zero if any verified image differs
from the CPU reference.

## Proof of execution

`./run.sh` performs these runs. Each is a **single execution of the program
over a whole directory**:

| Run | Data | Purpose |
|---|---|---|
| `output/small/` | 500 × 256×256 RGB | Many small images; first 25 verified against the CPU, first 100 outputs saved |
| `output/large/` | 20 × 2048×2048 RGB (84 MPix) | Few large images; 2 verified, 3 saved (to keep the repository small) |
| `output/small_threshold/` | 500 × 256×256 | Binary edge maps (`--threshold 90`) |
| `output/sipi/` | USC-SIPI photos | Only if `scripts/download_sipi.sh` was run; all verified |
| `output/stream_scaling.csv` | 500 small | Throughput with 1, 2, 4 and 8 streams |

Artifacts to look at:

* `output/*/run_log.txt`: GPU model and driver, exact command, one line per
  image (size, GPU ms, saved?, verify result), summary with throughput.
* `output/*/metrics.csv`: the same per-image data in machine-readable form.
* `output/*_contact_sheet.png`: *input | equalized | edges* for several
  images.
* `output/gpu_info.txt`: `nvidia-smi` and `nvcc --version` of the machine.
* `output/RESULTS.md`: all summary numbers collected in one page.

## Results and discussion

The measured numbers from the GPU run (throughput, stream sweep, CPU-vs-GPU
speedup, verification) are in **[`output/RESULTS.md`](output/RESULTS.md)**,
generated automatically from the run logs by `scripts/summarize_results.sh`.
How to read them:

* **Throughput.** Compare MPix/s between the small and large sets. Each image
  launches 7 kernels plus a memset and 3–5 copies, whatever its size. For a
  256×256 image (65k pixels) that fixed per-image cost is large relative to
  the work, so the large set is expected to reach a much higher MPix/s.
* **Streams.** `stream_scaling.csv` shows throughput for 1, 2, 4 and 8
  streams. More streams let the copies and kernels of different images
  overlap, until the single CPU thread that decodes PNGs becomes the
  bottleneck. The log's "of which decode" line shows how much of the wall
  time that is.
* **CPU vs GPU.** The "CPU reference vs GPU" line compares the
  single-threaded CPU pipeline with the GPU time per image, including
  transfers. The speedup is expected to be much larger for the 2048² images,
  where the kernels dominate and the transfer overhead is amortized.
* **Correctness.** The "Verification" line reports how many checked images
  matched the CPU reference exactly. The program exits with an error if any
  pixel differs.

## Lessons learned

* **"Exact" GPU vs CPU comparison is a design decision, not a given.** FMA
  contraction alone can make the blur differ by 1 LSB, and Sobel amplifies
  that. `nvcc -ptx -Isrc src/gpu_kernels.cu` lets you check
  that the blur kernels contain no `fma.rn.f32` instructions. Sharing the math in one `__host__ __device__` header and
  using explicitly rounded intrinsics made bit-exact testing possible,
  which then caught off-by-one halo bugs immediately.
* **Shared-memory privatization matters for histograms.** Naive global
  `atomicAdd` per pixel serializes heavily on images with narrow histograms
  (exactly the low-contrast images that need equalization). A private
  shared-memory histogram per block, merged once, avoids that.
* **Batch throughput is a pipeline problem.** For many small images the
  kernels themselves are only a small part of the time. Pinned memory,
  async copies, several streams and reusing buffers are what keep the GPU
  busy, and the per-stage timing in the log makes it clear when the CPU
  (decode / PNG encode) becomes the bottleneck instead.
* **Halo tiles need care at borders and for wide filters.** With σ = 5 the
  blur radius (15) is larger than the tile height (8), so the cooperative
  load loop must handle more halo rows than there are threads in that
  dimension. The odd-sized test images (97×61, 33×130, 1×1) exist to cover
  exactly these cases.

## Data sources

* Synthetic scenes from `tools/generate_dataset.cc` (deterministic seeds).
* Optional: [USC-SIPI Image Database](https://sipi.usc.edu/database/)
  (*misc*, *textures*, *aerials* volumes).
