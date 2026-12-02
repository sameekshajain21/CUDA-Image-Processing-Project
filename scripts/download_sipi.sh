#!/usr/bin/env bash
# Optional: downloads real photographs from the USC-SIPI image database
# (https://sipi.usc.edu/database/) into data/sipi as PNG files.
# SIPI ships TIFFs, which stb_image cannot read, so they are converted with
# Pillow (pip install pillow).
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p data/sipi_raw data/sipi
for volume in misc textures aerials; do
  if [[ ! -f "data/sipi_raw/${volume}.tar.gz" ]]; then
    wget -q --show-progress -O "data/sipi_raw/${volume}.tar.gz" \
        "https://sipi.usc.edu/database/${volume}.tar.gz"
  fi
  tar -xzf "data/sipi_raw/${volume}.tar.gz" -C data/sipi_raw
done

python3 scripts/convert_to_png.py data/sipi_raw data/sipi
echo "SIPI images ready in data/sipi ($(ls data/sipi | wc -l) files)"
