# Data

Input images are not committed; they are reproduced on demand.

| Folder        | Created by                     | Contents                                          |
|---------------|--------------------------------|---------------------------------------------------|
| `data/small/` | `run.sh` → `bin/generate_dataset` | 500 RGB images, 256×256 (seed 1)               |
| `data/large/` | `run.sh` → `bin/generate_dataset` | 20 RGB images, 2048×2048 (seed 2)              |
| `data/sipi/`  | `scripts/download_sipi.sh`     | USC-SIPI *misc*, *textures* and *aerials* volumes, converted to PNG (optional) |

The synthetic generator is deterministic: the same seed always yields the
same images, so anyone can reproduce the exact inputs behind the logs in
`output/`. Each scene is a random gradient plus 6–18 shapes (discs,
rectangles, rings, striped patches) with sensor-like Gaussian noise, and the
final intensity range is squashed to 50–110 grey levels. That low contrast
gives histogram equalization real work to do, and the shapes give the Sobel
stage plenty of edges.

Any folder of PNG/JPEG/BMP/TGA/PGM/PPM files can be used instead:

```
./bin/batch_edge_pipeline --input /path/to/your/images --output output/mine
```
