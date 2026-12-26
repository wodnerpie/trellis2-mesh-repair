# TRELLIS.2 Mesh Repair

A standalone C++20 post-processing tool for repairing geometry-only GLB exports from
[TRELLIS.2](https://github.com/microsoft/TRELLIS.2). It fixes inconsistent triangle winding,
reconstructs crease-aware smooth normals, fills tiny pinholes, and conservatively closes short
surface cracks while preserving the original vertex colours and surface detail.

The native executable has no Python runtime dependency. It reads and writes GLB files itself and
runs on Windows with MSVC, MinGW-w64 GCC, or LLVM clang-cl.

## Why this exists

Raw O-Voxel geometry is double-sided and does not carry an explicit normal channel. When an export
recomputes smooth normals across triangles whose winding disagrees, the normals oscillate and
produce dense shading grain. Small boundary gaps and cracks can also remain as dark pinholes.

This tool repairs those geometry issues without rebuilding, smoothing, repainting, or globally
decimating the mesh. Existing valid triangles, vertex colours, and fine surface shape are kept;
repairs only add small patches where conservative topology and intersection checks permit them.

## Features

- Native GLB reader/writer and validator; never overwrites the input file.
- Shared-edge winding repair with parity propagation, closed-component volume orientation, and
  source-normal alignment for open components.
- Non-destructive filling of small simple boundary loops and conservative bridging of short
  non-simple cracks, including coordinated edge-connected patches.
- Strict safety gates for introduced non-manifold topology, non-adjacent triangle intersections,
  duplicate/degenerate triangles, and vertex-link (face-fan) validity.
- Crease-aware smooth normals (30° default) with optional normal splitting.
- Deterministic multithreaded implementation using OpenMP and precise floating-point semantics
  (no fast-math).
- Windows Job Object hard 8 GiB process memory guard, with peak RSS reported in statistics.

## Building

Requirements: Windows, CMake 3.24+, and at least one of:

- MinGW-w64 GCC (recommended for the enhanced profile; tested with GCC 15.1),
- MSVC 2022 C++ tools + Ninja,
- LLVM clang-cl + lld-link + LLVM `libomp` + Ninja.

The convenience script detects Visual Studio with `vswhere` and searches the normal tool paths.
Tool paths can be overridden with environment variables:

| Variable | Purpose |
| --- | --- |
| `TRELLIS_CMAKE` | `cmake.exe` |
| `TRELLIS_NINJA` | `ninja.exe` |
| `TRELLIS_MINGW_BIN` | directory containing `g++.exe`, `mingw32-make.exe`, and runtime DLLs |
| `TRELLIS_LLVM_BIN` | directory containing `clang-cl.exe`, `lld-link.exe`, `llvm-lib.exe` |
| `TRELLIS_VCVARS` | Visual Studio `vcvars64.bat` |

From PowerShell at the repository root:

```powershell
# GCC (recommended for enhanced mode)
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Toolchain gcc

# Other toolchains
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Toolchain msvc
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Toolchain clangcl
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Toolchain all
```

Executables are written to `bin\<toolchain>\trellis_clean.exe`. The script also copies the needed
OpenMP runtime DLLs next to GCC and clang-cl builds. Use `-Clean` to force a fresh build directory.

Equivalent CMake options are `TRELLIS_NATIVE_FAST` (target-specific SIMD), `TRELLIS_NATIVE_LTO`
(link-time optimization), and `TRELLIS_NATIVE_OPENMP`. Floating-point flags remain precise; the
project does not enable `-ffast-math`, `-Ofast`, or `/fp:fast`.

## Usage

```text
trellis_clean.exe <input.glb> <output.glb> [options]
```

Basic use with the default `enhanced` profile:

```powershell
.\bin\gcc\trellis_clean.exe input.glb repaired.glb
```

Write machine-readable processing statistics:

```powershell
.\bin\gcc\trellis_clean.exe input.glb repaired.glb --stats repaired.stats.json
```

The input is never modified, and the same path cannot be used for input and output. The output is
a new GLB with the same geometry/colour layout, repaired indices, an updated generator marker, and
recomputed unit normals.

### Options

```text
--profile enhanced|v4          default enhanced; v4 mirrors the Python reference pipeline
--fast 1|0                     deterministic fast engine (default 1); 0 is serial/reference mode
--threads N                    OpenMP workers; 0 = auto (capped at 8), explicit N overrides
--no-reorient
--polish N
--remove-geometric-duplicates
--weld-tolerance X
--crease-angle X               default 30 degrees
--consistency-threshold X
--no-hole-fill
--max-hole-edges N             default 128
--max-hole-diagonal X          fraction of model bbox diagonal; default 0.05
--no-crack-bridge
--bridge-max-edges N           default 16
--bridge-max-diagonal X        default 0.012
--bridge-radius X              default 0.0030
--bridge-depth X               default 0.0025
--bridge-normal-dot X          default 0.3
--bridge-passes N              default 8 for enhanced, 2 for v4
--bridge-tangent-dot X
--bridge-side-ratio X
--converge 0|1
--weld-input 0|1
--canonical-vertices 0|1
--stats FILE
--quiet
```

Use `--profile v4` to run the earlier Python-compatible behavior; `enhanced` is the default
quality/safety profile. The two profiles produce different geometry, so choose one consistently
when processing a batch.

### Supported input

The cleaner accepts the simple vertex-coloured mesh layout written by TRELLIS.2 mesh-only
workflows: one indexed `TRIANGLES` primitive with `POSITION`, `NORMAL`, and `COLOR_0`. It rejects
textures/images, skins, animations, cameras, morph targets, extensions, external buffers, and
other unsupported data before writing any output. This keeps the preservation rules explicit.

## How it works

The default `enhanced` pipeline:

1. **Preprocess and normalize.** Validate the GLB, remove degenerate duplicate faces and unused
   vertices, and establish a deterministic vertex order.
2. **Repair winding.** Build shared-edge constraints, propagate consistent orientation using a
   maximum-priority spanning forest, orient closed components outward by signed volume, and align
   open components with the supplied normals.
3. **Close small defects.** Fill small simple boundary loops with a colour-averaged centroid fan.
   For short non-simple boundary chains, evaluate single bridges and coordinated two-triangle
   edge patches. A bridge must not create a disconnected face fan or non-manifold edge, and
   accepted additions are tested against a strict triangle-triangle intersection gate.
4. **Fixed-point closure.** Re-run canonicalized, same-rules closure until no more safe faces are
   accepted. This makes a second pass over an output a no-op through actual candidate evaluation,
   not a marker-based skip.
5. **Rebuild normals.** Compute crease-aware smooth normals; split vertices only where smoothing
   groups need different normals. Colours and colour encoding are preserved.

The Python implementation in `python/` is included as a readable reference for the algorithm and
the `v4` compatibility profile. The C++ core is self-contained and uses only the C++ standard
library plus OpenMP where enabled.

## Usage notes and limitations

- This is a conservative geometry repair tool, not a watertight remesher. Large holes, natural
  openings, intentional gaps, and some very small residuals are left untouched when closing them
  would be unsafe or require destructive changes.
- Existing vertex positions and colours are preserved by the repair stages, but normal
  reconstruction may duplicate vertices at sharp creases, and canonicalization may reorder vertex
  and index arrays.
- The 8 GiB guard is a Windows process-memory guard. Very large meshes can still take substantial
  I/O time, and peak RSS includes the in-memory mesh and spatial index.
- The tool processes geometry only. Texture maps and full PBR materials are outside its scope;
  use a mesh-with-colour export.
- Results and performance depend on mesh structure, density, hardware, and compiler. Benchmarks
  below are from one test host and are not a guarantee.

## Performance and tests

Measured on the six-model benchmark suite used during development (three repeats; end-to-end wall
time including GLB read, repair, and write; medians). Python reference is the `python/`
implementation; native is the GCC `enhanced` build. Peak memory is working set in GiB.

| Model | Python reference | C++ enhanced | C++ peak RSS |
| --- | ---: | ---: | ---: |
| typewriter | 27.33 s | 7.05 s | 1.72 GiB |
| farmer | 22.64 s | 5.38 s | 1.17 GiB |
| chair | 20.58 s | 6.98 s | 1.05 GiB |
| windmill | 18.78 s | 4.92 s | 1.12 GiB |
| pineapple | 9.64 s | 1.99 s | 0.59 GiB |
| canyon | 36.66 s | 13.80 s | 1.97 GiB |
| **Aggregate** | **135.63 s** | **40.13 s** | max **1.97 GiB** |

For comparison, the same final source with GCC produced a 40.13 s aggregate, clang-cl produced
44.07 s, and MSVC produced 51.54 s for the enhanced profile. All three toolchains produced
byte-identical outputs on the benchmark suite.

Regression tests are included for both implementations:

```powershell
# Python dependencies: numpy, scipy
python python\test_clean_glb.py
python tests\test_native.py --exe bin\gcc\trellis_clean.exe
```

The native suite contains 31 tests covering winding repair, crease normals, hole-fill thresholds,
crack bridging, coordinated patches, vertex-link safety, normal-split inputs, and idempotence.
During the six-model evaluation, all outputs passed Khronos glTF validation with zero errors or
warnings and the preservation audit reported no missing original triangles, no duplicate or
degenerate output triangles, no new non-manifold edges, and no detected new triangle
intersections. Those results are specific to that test set.

## Repository layout

```text
CMakeLists.txt          CMake build definition
build.ps1               Windows build helper
src/                    Native C++20 engine and CLI
python/                 Python reference implementation and its tests
tests/                  Native executable regression tests
LICENSE                 MIT license
```

## License and attribution

MIT. See [LICENSE](LICENSE).

This is an independent post-processing project and is not affiliated with or endorsed by
Microsoft. [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) is a separate MIT-licensed project;
no TRELLIS.2 model weights or upstream toolkit code are bundled here.
