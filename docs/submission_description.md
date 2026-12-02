# Short description for the peer-review submission

*(Paste into the "short text description" field as is. The measured numbers
are in `output/RESULTS.md`, which `./run.sh` generates.)*

---

**CUDA Batch Edge Pipeline**

I built a command-line tool that processes a whole directory of images on the
GPU. Each image goes through four stages, all written as custom CUDA kernels:
grayscale conversion, histogram equalization, separable Gaussian blur and
Sobel edge detection. The equalization uses three kernels: a shared-memory
privatized histogram, a parallel (Hillis–Steele) scan that builds the lookup
table, and a LUT pass. The blur uses constant-memory weights and
shared-memory tiles with halos. Sobel also uses shared-memory tiles.

To get throughput on many images, the program keeps several CUDA streams in
flight, each with its own pinned host buffers and reusable device buffers.
Copies and kernels of different images therefore overlap with each other and
with decoding the next image on the CPU.

I ran it on 500 small (256×256) images and on 20 large (2048×2048) images,
each in a single execution, plus a sweep over 1, 2, 4 and 8 streams. The
throughput, stream-scaling and CPU-vs-GPU speedup numbers are in
`output/RESULTS.md`.

For correctness, a CPU reference implementation shares its per-pixel math
with the kernels. I avoided FMA contraction (`__fmul_rn`/`__fadd_rn` on the
GPU, `-ffp-contract=off` on the CPU), so the GPU output can be checked **bit
for bit** rather than within a tolerance. The run fails if any verified pixel
differs.

The main challenges were getting the halo loading right for wide blur
kernels (radius 15 is larger than the tile height) and making the GPU and
CPU results agree exactly. Proof of execution: run logs with one line per
image, per-image CSV metrics, `nvidia-smi` output and contact sheets
(*input | equalized | edges*) are in `output/`.
