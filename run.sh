#!/usr/bin/env bash
# Builds the project and produces all proof-of-execution artifacts.
#
#   ./run.sh                 full demo: build, generate data, run the small and
#                            large batches, stream-scaling sweep, contact sheets
#   ./run.sh --input DIR ... build, then run batch_edge_pipeline with exactly
#                            the arguments given (see --help)
#
# Tunables (environment variables):
#   SMALL_COUNT (500)  SMALL_SIZE (256)  LARGE_COUNT (20)  LARGE_SIZE (2048)
#   STREAMS (4)
set -euo pipefail
cd "$(dirname "$0")"

SMALL_COUNT="${SMALL_COUNT:-500}"
SMALL_SIZE="${SMALL_SIZE:-256}"
LARGE_COUNT="${LARGE_COUNT:-20}"
LARGE_SIZE="${LARGE_SIZE:-2048}"
STREAMS="${STREAMS:-4}"
PIPELINE=./bin/batch_edge_pipeline

echo ">>> Building"
make all

if [[ $# -gt 0 ]]; then
  exec "${PIPELINE}" "$@"
fi

mkdir -p output

echo ">>> Recording GPU / toolchain information"
{
  echo "# Collected by run.sh on $(date)"
  nvidia-smi || echo "nvidia-smi not available"
  echo
  nvcc --version || echo "nvcc not on PATH"
} > output/gpu_info.txt 2>&1

echo ">>> Preparing datasets"
if [[ -z "$(ls -A data/small 2>/dev/null)" ]]; then
  ./bin/generate_dataset --output data/small --count "${SMALL_COUNT}" \
      --width "${SMALL_SIZE}" --height "${SMALL_SIZE}" --seed 1 --prefix small
fi
if [[ -z "$(ls -A data/large 2>/dev/null)" ]]; then
  ./bin/generate_dataset --output data/large --count "${LARGE_COUNT}" \
      --width "${LARGE_SIZE}" --height "${LARGE_SIZE}" --seed 2 \
      --prefix large
fi

echo ">>> Run 1: many small images"
"${PIPELINE}" --input data/small --output output/small \
    --streams "${STREAMS}" --sigma 1.4 --verify 25 --save-count 100

echo ">>> Run 2: tens of large images"
"${PIPELINE}" --input data/large --output output/large \
    --streams "${STREAMS}" --sigma 2.0 --verify 2 --save-count 3

echo ">>> Run 3: binary edge maps (threshold) on the small set"
"${PIPELINE}" --input data/small --output output/small_threshold \
    --streams "${STREAMS}" --sigma 1.4 --threshold 90 --save-count 12

# Optional: real photographs from the USC-SIPI database
# (see scripts/download_sipi.sh).
if [[ -n "$(ls -A data/sipi 2>/dev/null)" ]]; then
  echo ">>> Run 4: USC-SIPI photographs"
  "${PIPELINE}" --input data/sipi --output output/sipi \
      --streams "${STREAMS}" --verify -1 --save-count 12
fi

echo ">>> Stream-count sweep (outputs not saved, timing only)"
{
  echo "streams,images_per_second,mpix_per_second"
  for s in 1 2 4 8; do
    "${PIPELINE}" --input data/small --output "output/scaling/streams_${s}" \
        --streams "${s}" --save-count 0 > /dev/null
    grep "Throughput" "output/scaling/streams_${s}/run_log.txt" |
        sed -E "s/.*: ([0-9.]+) images\/s, ([0-9.]+) MPix\/s/${s},\1,\2/"
  done
} | tee output/stream_scaling.csv

echo ">>> Building contact sheets"
./bin/make_contact_sheet --input data/small --results output/small \
    --output output/small_contact_sheet.png --rows 10 --cell 160
./bin/make_contact_sheet --input data/large --results output/large \
    --output output/large_contact_sheet.png --rows 3 --cell 360
./bin/make_contact_sheet --input data/small \
    --results output/small_threshold \
    --output output/threshold_contact_sheet.png --rows 6 --cell 160
if [[ -d output/sipi ]]; then
  ./bin/make_contact_sheet --input data/sipi --results output/sipi \
      --output output/sipi_contact_sheet.png --rows 8 --cell 200
fi

./scripts/summarize_results.sh

echo ">>> Done. Proof-of-execution artifacts are in output/:"
ls output
