# Artifact evaluation

Reproduce the main paper results with the GreenPeas CLI.

## Prerequisites

- NVIDIA Blackwell GPU and a working CUDA toolkit
- CMake ≥ 3.27 and Ninja
- Dev container (recommended): reopen the repo in the GreenPeas container from VS Code

## Build the CLI

1. From the repository root, source the setup script with the Blackwell GPU compute capability: `120`:

   ```sh
   source ./scripts/setup.sh 120
   ```

   This exports `CMAKE_ARGS` with `-DGP_USE_CUDA=ON` and `-DGP_CUDA_ARCHITECTURES=120`.

2. Configure and build:

   ```sh
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release $CMAKE_ARGS
   cmake --build build --target gp
   ```

## Run the CLI

List commands:

```sh
./build/gp --help
```

Subcommands:

| Command | Figure |
| --- | --- |
| `single-level-compile` | Fig. 3 (a)|
| `single-level-decode` | Fig. 3 (b) and (c) |
| `multi-level-compile` | Fig. 6 (a) |
| `multi-level-decode` | Fig. 6 (b) and (c) |

Example:

```sh
./build/gp single-level-compile -n 10000 --code surface --distances 3 5 7 9
./build/gp single-level-compile -n 10000 --code bb --distances 6 10 12
./build/gp multi-level-decode -n 10000 --distances 4 6 -jd 32 -jc 8
```

Each subcommand writes a CSV under `ae/results/`:

| Command | Output |
| --- | --- |
| `single-level-compile` | `ae/results/single_level_compile_surface.csv` or `ae/results/single_level_compile_bb.csv` |
| `single-level-decode` | `ae/results/single_level_decode_surface.csv` or `ae/results/single_level_decode_bb.csv` |
| `multi-level-compile` | `ae/results/multi_level_compile.csv` |
| `multi-level-decode` | `ae/results/multi_level_decode.csv` |
