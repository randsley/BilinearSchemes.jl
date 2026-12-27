# Performance

When does `fastmul!` beat `mul!`, by how much, and with which cut-off? Every number on this
page is the time of `fastmul!` divided by the time of `mul!` with the same element type and
the same BLAS library on the same machine (below 1 is faster). Most of it comes from an
Apple M1; a [second machine](@ref perf-znver3), an x86-64 laptop running Windows, checks
the main results with OpenBLAS and Intel MKL, and two NVIDIA GPUs
([RTX 3080 Laptop](@ref perf-cuda), [Tesla T4](@ref perf-t4)) test CUDA. Other machines and BLAS libraries will have
other cross-over points, so treat the default cut-off as a starting point and measure on
yours.

## Summary

Square matrices, on an Apple M1 unless another GPU is named:

| Element type, BLAS | Strassen–Winograd first beats `mul!` at | Best measured | Best cut-off |
|---|---|---|---|
| Float64, OpenBLAS, 1 thread | N = 1024 (0.94) | 0.69 at N = 8192 | 256–512 |
| Float32, OpenBLAS, 1 thread | N = 1024 (0.94) | 0.72 at N = 8192 | 512 |
| Float64, OpenBLAS, 4 threads | N = 3000 (0.96) | 0.80 at N = 8192 | 1024–2048 |
| Float32, OpenBLAS, 4 threads | N = 4096 (0.94) | 0.84 at N = 8192 | 2048 |
| Float64, Apple Accelerate | N = 4096 (0.93)¹ | 0.85 at N = 8192 | 1024 |
| Float32, Apple Accelerate | never up to N = 8192 (1.01 at best) | – | – |
| BigFloat (generic `mul!`) | N = 128 (0.97)² | see [BigFloat](@ref perf-bigfloat) | 64 |
| Float32, M1 GPU (Metal) | N = 16384 (0.83–0.88)³ | 0.83 at N = 16384 | 4096 |
| Float16, M1 GPU (Metal) | N = 16384 (0.46–0.48)³ | see [GPU](@ref perf-gpu) | 2048 |
| Float64, RTX 3080 Laptop GPU (CUDA) | N = 1024 (0.88) | 0.71 at N = 8192–16384 | 512–2048 |
| Float32, Float16, RTX 3080 Laptop GPU (CUDA) | never up to N = 16384 | – | – |
| Float64, Tesla T4 GPU (CUDA) | N = 4096 (0.89)⁴ | 0.80 at N = 8192 | 2048 |
| Float32, Tesla T4 GPU (CUDA) | N = 8192 (0.93) | 0.93 at N = 8192 | 2048–4096 |
| Float16, Tesla T4 GPU (CUDA) | never up to N = 8192 | – | – |
| Number field ℚ(∛2), AbstractAlgebra | N = 64 (0.87) | 0.48 at N = 256 (control 0.73) | 16 |
| GF(p), AbstractAlgebra (generic) | N = 128 (0.89) | 0.60 at N = 512 | 32 |
| Nemo `ZZMatrix`, `fpMatrix` (FLINT) | never up to N = 1024 | – | – |

¹ It is also 0.96 at N = 2048 but 1.01 at N = 3000: Accelerate's own speed varies with
the size (233–342 GFLOP/s here), which makes its cross-over ragged.
² Within the 3% treated here as noise; the clear gain at N = 256 is mostly from blocking,
not from the scheme (see below).
³ Two runs; GPU timings varied by about 5% between runs. For Float16 at N = 8192 the
apparent gain (0.37) is all blocking: Metal's own `mul!` slows down at that size.
⁴ It is also 0.95 at N = 1024 but 1.04 at N = 2048, each measured in one session only.

- **On the CPU, Strassen–Winograd is the best scheme throughout this range.** The ⟨4,4,4⟩:48 scheme
  `dps48(:accurate_261)` (one level, then Strassen–Winograd below it) catches up with it at
  N = 8192 but never passes it. Its rank-48 step saves more multiplications per level
  (48/64 against 49/64 for two Strassen levels), but it needs 319 block additions per
  level, with sharing, against 15.
- **Sharing common subexpressions pays.** Strassen–Winograd with sharing (15 additions per
  level) beats it without (24) by 2–5% everywhere it matters; for the 48 scheme the gain is
  larger (319 against 752 additions).
- **More BLAS threads move the cross-over up**, and with eight threads on the x86-64
  machine, beyond N = 8192. The leaf products run on all threads, but
  the block additions of the schemes run on one by default: with four BLAS threads they are
  39% of the time of Strassen–Winograd at N = 4096, against 15% with one (see
  [Where the time goes](@ref perf-overhead)). Threading them too did not help at the best
  cut-offs ([Threaded block additions](@ref perf-threads)).
- **Accelerate is a harder baseline.** It runs Float32 at about 0.9–1.3 TFLOP/s on this
  machine, and no scheme beats it for Float32 in this range.

## Default cut-off

[`plan_fastmul`](@ref) splits a problem only while every block after the split has at
least `cutoff` rows and columns. From the sweeps below, the default for BLAS element types
is 512 with one BLAS thread and 256 per thread otherwise (1024 with four threads), read from
`BLAS.get_num_threads()` when the plan is built; for other element types it is 64. On the
x86-64 machine with eight threads (default 2048), 2048 was also the best cut-off tried at
N ≥ 4096, though no cut-off beat `mul!` there; with one thread, 512 was best for Float64
and 1024 for Float32 (0.80 against 0.84 at N = 8192).

## Setup

- Apple M1 (4 performance and 4 efficiency cores), 16 GB, macOS 27.2.1.
- Julia 1.13.3. OpenBLAS 0.3.30 (Julia's default), run with `BLAS.set_num_threads(1)` and
  with its default of 4 threads. Apple Accelerate through AppleAccelerate.jl 0.8.3, with
  its own threading.
- `A` and `B` are `N × N` with standard normal entries; `C` is preallocated and the plan is
  built before timing, so `fastmul!(C, A, B, plan)` allocates nothing and planning is not
  timed. Each configuration is timed as the minimum over at least 3 runs (2 above 5 s)
  after a warm-up run.
- Run-to-run variation: four fresh processes timing Float64 at N = 2048 on one thread gave
  spreads of 0.7% for `mul!` and 0.3% for Strassen–Winograd. Ratios below 0.97 are shown in
  bold as clear gains; anything between 0.97 and 1.03 is a tie.
- For each scheme the cut-offs 64, 128, …, 2048 were tried (4, 8, …, 64 for BigFloat); a
  cut-off that gives the same number of levels as a smaller one is the same plan and is not
  repeated. At N = 8192 with one thread only the most promising configurations were run.
- Raw results: `benchmark/results/apple-m1.csv` (machine description in `apple-m1.txt`). Reproduce with the commands at the end.

Each table gives, per scheme, the best ratio over the cut-offs tried, with the cut-off and
the number of levels in brackets. "48 + SW" is one level of `dps48(:accurate_261)` and then
Strassen–Winograd. Every column uses sharing except the last.

## OpenBLAS, one thread

### Float64

| N | `mul!` GFLOP/s | Strassen–Winograd | Strassen | 48 accurate_261 | 48 + SW | Strassen–Winograd, no sharing |
|---|---|---|---|---|---|---|
| 256 | 48.1 | 1.08 (128, 1) | 1.13 (128, 1) | 1.90 (64, 1) | 1.89 (64, 1) | 1.14 (128, 1) |
| 512 | 49.1 | 0.99 (256, 1) | 0.99 (256, 1) | 1.30 (64, 1) | 1.30 (128, 1) | 1.00 (256, 1) |
| 1024 | 48.6 | **0.94 (256, 2)** | 0.97 (512, 1) | 1.13 (128, 1) | 1.11 (256, 1) | 0.98 (512, 1) |
| 2048 | 48.2 | **0.87 (256, 3)** | **0.90 (512, 2)** | **0.96 (256, 1)** | **0.93 (256, 2)** | **0.91 (512, 2)** |
| 3000 | 48.5 | **0.85 (512, 2)** | **0.88 (512, 2)** | **0.89 (256, 1)** | **0.89 (512, 1)** | **0.88 (512, 2)** |
| 4096 | 48.4 | **0.78 (256, 4)** | **0.81 (512, 3)** | **0.85 (512, 1)** | **0.80 (256, 3)** | **0.83 (512, 3)** |
| 8192 | 47.9 | **0.69 (256, 5)** | – | **0.74 (256, 2)** | **0.69 (256, 4)** | – |

Strassen–Winograd with sharing, by cut-off:

| N | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| 512 | 1.31 | 1.06 | 0.99 | | | |
| 1024 | 1.24 | 1.01 | 0.94 | 0.95 | | |
| 2048 | 1.14 | 0.94 | 0.87 | 0.88 | 0.91 | |
| 3000 | 1.10 | 0.93 | 0.87 | 0.85 | 0.90 | |
| 4096 | 1.02 | 0.84 | 0.78 | 0.79 | 0.82 | 0.89 |
| 8192 | | | 0.69 | 0.69 | 0.72 | |

### Float32

| N | `mul!` GFLOP/s | Strassen–Winograd | Strassen | 48 accurate_261 | 48 + SW | Strassen–Winograd, no sharing |
|---|---|---|---|---|---|---|
| 256 | 93.7 | 1.13 (128, 1) | 1.21 (128, 1) | 2.44 (64, 1) | 2.43 (64, 1) | 1.24 (128, 1) |
| 512 | 96.7 | 1.00 (256, 1) | 1.04 (256, 1) | 1.47 (64, 1) | 1.47 (128, 1) | 1.05 (256, 1) |
| 1024 | 97.6 | **0.94 (512, 1)** | **0.95 (512, 1)** | 1.15 (128, 1) | 1.15 (256, 1) | **0.95 (512, 1)** |
| 2048 | 97.2 | **0.88 (512, 2)** | **0.90 (512, 2)** | 0.98 (256, 1) | 0.98 (512, 1) | **0.91 (512, 2)** |
| 3000 | 97.0 | **0.89 (512, 2)** | **0.91 (512, 2)** | **0.95 (256, 1)** | **0.95 (512, 1)** | **0.92 (512, 2)** |
| 4096 | 97.2 | **0.80 (512, 3)** | **0.82 (512, 3)** | **0.86 (512, 1)** | **0.82 (512, 2)** | **0.84 (512, 3)** |
| 8192 | 97.3 | **0.72 (512, 4)** | – | **0.80 (256, 2)** | **0.72 (512, 3)** | – |

## OpenBLAS, four threads

### Float64

| N | `mul!` GFLOP/s | Strassen–Winograd | Strassen | 48 accurate_261 | 48 + SW | Strassen–Winograd, no sharing |
|---|---|---|---|---|---|---|
| 256 | 169.5 | 1.58 (128, 1) | 1.78 (128, 1) | 6.82 (64, 1) | 6.82 (64, 1) | 1.83 (128, 1) |
| 512 | 179.1 | 1.21 (256, 1) | 1.30 (256, 1) | 2.80 (64, 1) | 2.81 (128, 1) | 1.32 (256, 1) |
| 1024 | 178.6 | 1.15 (512, 1) | 1.25 (512, 1) | 2.19 (128, 1) | 2.21 (256, 1) | 1.25 (512, 1) |
| 2048 | 158.8 | 1.02 (1024, 1) | 1.07 (1024, 1) | 1.41 (256, 1) | 1.41 (512, 1) | 1.05 (1024, 1) |
| 3000 | 146.7 | **0.96 (1024, 1)** | 0.97 (1024, 1) | 1.17 (256, 1) | 1.15 (512, 1) | 0.97 (1024, 1) |
| 4096 | 151.9 | **0.91 (1024, 2)** | **0.97 (2048, 1)** | 1.05 (512, 1) | 1.07 (1024, 1) | **0.95 (2048, 1)** |
| 8192 | 144.5 | **0.80 (2048, 2)** | **0.80 (2048, 2)** | **0.80 (1024, 1)** | **0.81 (1024, 2)** | **0.81 (2048, 2)** |

Strassen–Winograd with sharing, by cut-off:

| N | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| 1024 | 4.67 | 1.96 | 1.42 | 1.15 | | |
| 2048 | 3.80 | 1.73 | 1.30 | 1.11 | 1.02 | |
| 3000 | 2.57 | 1.57 | 1.20 | 1.01 | 0.96 | |
| 4096 | 3.26 | 1.51 | 1.15 | 0.99 | 0.91 | 0.92 |
| 8192 | 2.74 | 1.31 | 1.06 | 0.89 | 0.80 | 0.80 |

### Float32

| N | `mul!` GFLOP/s | Strassen–Winograd | Strassen | 48 accurate_261 | 48 + SW | Strassen–Winograd, no sharing |
|---|---|---|---|---|---|---|
| 256 | 335.8 | 1.87 (128, 1) | 2.18 (128, 1) | 8.75 (64, 1) | 8.90 (64, 1) | 2.29 (128, 1) |
| 512 | 359.0 | 1.32 (256, 1) | 1.45 (256, 1) | 3.60 (64, 1) | 3.56 (128, 1) | 1.50 (256, 1) |
| 1024 | 362.2 | 1.11 (512, 1) | 1.19 (512, 1) | 2.24 (128, 1) | 2.24 (256, 1) | 1.17 (512, 1) |
| 2048 | 340.6 | 1.03 (1024, 1) | 1.09 (1024, 1) | 1.53 (256, 1) | 1.53 (512, 1) | 1.08 (1024, 1) |
| 3000 | 317.2 | 0.99 (1024, 1) | 1.02 (1024, 1) | 1.32 (256, 1) | 1.31 (512, 1) | 1.02 (1024, 1) |
| 4096 | 320.2 | **0.94 (2048, 1)** | 0.98 (2048, 1) | 1.11 (512, 1) | 1.16 (1024, 1) | 0.97 (2048, 1) |
| 8192 | 294.8 | **0.84 (2048, 2)** | **0.84 (2048, 2)** | **0.86 (1024, 1)** | **0.86 (2048, 1)** | **0.85 (2048, 2)** |

## Apple Accelerate

### Float64

| N | `mul!` GFLOP/s | Strassen–Winograd | Strassen | 48 accurate_261 | 48 + SW | Strassen–Winograd, no sharing |
|---|---|---|---|---|---|---|
| 256 | 341.7 | 2.28 (128, 1) | 2.70 (128, 1) | 9.63 (64, 1) | 9.64 (64, 1) | 2.83 (128, 1) |
| 512 | 259.1 | 1.20 (256, 1) | 1.27 (256, 1) | 3.39 (64, 1) | 3.37 (128, 1) | 1.35 (256, 1) |
| 1024 | 290.8 | 1.50 (512, 1) | 1.57 (512, 1) | 2.76 (128, 1) | 2.76 (256, 1) | 1.67 (512, 1) |
| 2048 | 241.2 | **0.96 (1024, 1)** | 0.99 (1024, 1) | 1.67 (256, 1) | 1.67 (512, 1) | 1.02 (1024, 1) |
| 3000 | 268.6 | 1.01 (1024, 1) | 1.04 (1024, 1) | 1.55 (256, 1) | 1.55 (512, 1) | 1.05 (1024, 1) |
| 4096 | 235.3 | **0.93 (1024, 2)** | **0.95 (2048, 1)** | 1.06 (512, 1) | 1.07 (1024, 1) | **0.95 (2048, 1)** |
| 8192 | 233.6 | **0.85 (1024, 3)** | **0.87 (2048, 2)** | **0.91 (1024, 1)** | **0.90 (1024, 2)** | **0.88 (2048, 2)** |

### Float32

| N | `mul!` GFLOP/s | Strassen–Winograd | Strassen | 48 accurate_261 | 48 + SW | Strassen–Winograd, no sharing |
|---|---|---|---|---|---|---|
| 256 | 1268.2 | 4.38 (128, 1) | 5.66 (128, 1) | 27.28 (64, 1) | 27.27 (64, 1) | 6.03 (128, 1) |
| 512 | 1348.1 | 2.40 (256, 1) | 2.86 (256, 1) | 11.04 (64, 1) | 11.06 (128, 1) | 3.04 (256, 1) |
| 1024 | 1006.8 | 1.40 (512, 1) | 1.48 (512, 1) | 4.37 (128, 1) | 4.37 (256, 1) | 1.54 (512, 1) |
| 2048 | 947.5 | 1.50 (1024, 1) | 1.51 (1024, 1) | 2.75 (256, 1) | 2.74 (512, 1) | 1.61 (1024, 1) |
| 3000 | 975.2 | 1.15 (1024, 1) | 1.24 (1024, 1) | 2.47 (256, 1) | 2.42 (512, 1) | 1.25 (1024, 1) |
| 4096 | 895.2 | 1.04 (2048, 1) | 1.07 (2048, 1) | 1.74 (512, 1) | 1.74 (1024, 1) | 1.09 (2048, 1) |
| 8192 | 906.6 | 1.01 (2048, 2) | 1.07 (2048, 2) | 1.18 (1024, 1) | 1.19 (2048, 1) | 1.10 (2048, 2) |

## [BigFloat](@id perf-bigfloat)

`BigFloat` (256-bit precision) has no BLAS, so the leaves use Julia's generic `mul!`, and
every arithmetic operation allocates. Timings depend on the state of the heap: inside one
long-running process, `mul!` at N = 256 took 3.4 s, against 1.2 s on its first call in a
fresh process, even with `GC.gc()` before every run. So each configuration below was timed
in its own process (`benchmark/bigfloat.jl`), with `GC.gc()` before every run.

Even so, generic `mul!` slows from 24 to 10 MFLOP/s between N = 128 and N = 256, and any
blocking at all avoids that. The **control** column separates the two effects: it runs the
classical ⟨2,2,2⟩ scheme (8 products, no saving) through the same driver, so it has the same
blocks as Strassen–Winograd and no fast arithmetic.

| N | `mul!` MFLOP/s | Strassen–Winograd | Strassen | 48 accurate_261 | classical ⟨2,2,2⟩ (control) | Strassen–Winograd, no sharing |
|---|---|---|---|---|---|---|
| 64 | 24.6 | 1.02 (32, 1) | 1.03 (32, 1) | 1.37 (16, 1) | 1.08 (32, 1) | 1.06 (32, 1) |
| 128 | 24.0 | 0.97 (64, 1) | 0.99 (64, 1) | 1.14 (16, 1) | 1.07 (64, 1) | 1.04 (64, 1) |
| 256 | 10.4 | **0.38 (64, 2)** | **0.40 (64, 2)** | **0.42 (32, 1)** | **0.47 (64, 2)** | **0.41 (64, 2)** |

Against the control, Strassen–Winograd takes 0.38 / 0.47 ≈ 0.81 of the time at N = 256
with two levels, close to the 49/64 ≈ 0.77 of the multiplications it keeps. That, not the
0.38 against plain `mul!`, is the fair measure of what the scheme saves; the rest is
`mul!`'s own slowdown on large generic matrices.

## [GPU (Apple M1, Metal)](@id perf-gpu)

`fastmul!` runs on GPU arrays with no GPU-specific code in the package: a plan built from
GPU arrays (`plan_fastmul(scheme, A, B)` with `A`, `B` Metal.jl `MtlArray`s or CUDA.jl
`CuArray`s) keeps its workspace on the GPU, combines blocks with broadcasts (one fused
kernel per combination) and uses the array type's own `mul!` at the leaves, here Metal
Performance Shaders (MPS). The tests run this path with JLArrays.jl, GPUArrays' reference
array type. It does **not** fuse the block additions into the matrix-multiplication kernel,
which is what fast Strassen implementations on GPUs do (below).

Setup: the M1's 8-core GPU, Metal.jl 1.13, Julia 1.13.3. Apple GPUs have no Float64, so
Float32 and Float16. Every timed run ends with `Metal.synchronize()`. Errors are
normwise, in units of `eps(T)`, against a Float64 product on the CPU. Script:
`benchmark/gpu/metal.jl` (its own environment, so the CPU benchmarks never load Metal.jl);
raw results in `benchmark/results/apple-m1-metal.csv` and `apple-m1-metal-control.csv`.

### Float32

| N | MPS `mul!` GFLOP/s | Strassen–Winograd | Strassen | 48 accurate_261 | 48 + SW | Strassen–Winograd, no sharing |
|---|---|---|---|---|---|---|
| 1024 | 1760 | 1.62 (512, 1) | 1.66 (512, 1) | 5.12 (256, 1) | 5.12 (256, 1) | 1.80 (512, 1) |
| 2048 | 1865 | 1.24 (1024, 1) | 1.26 (1024, 1) | 2.53 (256, 1) | 2.57 (512, 1) | 1.30 (1024, 1) |
| 4096 | 1800 | 1.04 (2048, 1) | 1.06 (2048, 1) | 1.61 (512, 1) | 1.61 (1024, 1) | 1.09 (2048, 1) |
| 8192 | 1862 | 0.99 (4096, 1) | 1.01 (4096, 1) | 1.24 (1024, 1) | 1.27 (2048, 1) | 1.01 (4096, 1) |
| 16384 | 1746–1767 | **0.83–0.88 (4096, 2)** | – | – | – | **0.91 (4096, 2)** |

At N = 16384 the classical ⟨2,2,2⟩ control (same blocks, no fast arithmetic) takes 0.95
of the time of `mul!` with two levels, so of Strassen–Winograd's gain most comes from the
scheme: 0.88 / 0.95 ≈ 0.92 of the control, against 49/64 ≈ 0.77 of the multiplications.
The difference is the cost of the unfused additions. Errors: 0.15 eps for MPS `mul!`;
0.28 eps for one level of Strassen–Winograd, 0.53 for two, 3.5 for five.

### Float16

| N | MPS `mul!` GFLOP/s | Strassen–Winograd | Strassen | 48 accurate_261 | 48 + SW | Strassen–Winograd, no sharing |
|---|---|---|---|---|---|---|
| 1024 | 1889 | 1.47 (512, 1) | 1.59 (512, 1) | 4.51 (256, 1) | 4.53 (256, 1) | 1.63 (512, 1) |
| 2048 | 2339 | 1.20 (1024, 1) | 1.28 (1024, 1) | 2.47 (256, 1) | 2.46 (512, 1) | 1.29 (1024, 1) |
| 4096 | 2441 | 1.02 (2048, 1) | 1.06 (2048, 1) | 1.72 (512, 1) | 1.68 (1024, 1) | 1.06 (2048, 1) |
| 8192 | 922–945 | 0.37–0.41 (2048, 2) | 0.39 (2048, 2) | 0.43 (1024, 1) | 0.43 (2048, 1) | 0.39–0.40 (2048, 2) |
| 16384 | 1248–1261 | 0.46–0.48 (2048, 3) | – | – | – | 0.51 (2048, 3) |

MPS's own Float16 `mul!` slows from about 2.4 to 0.9–1.3 TFLOP/s above N = 4096, and any
blocking avoids that. The control shows how much: at N = 8192 the classical ⟨2,2,2⟩
control is as fast as Strassen–Winograd (0.39 of `mul!`), so the scheme gains nothing
there; at N = 16384 the control takes 0.73 and Strassen–Winograd 0.475, so the scheme
itself takes 0.65 of the control's time with three levels (0.67 of the multiplications).
The errors of MPS's Float16 `mul!` are 0.01 eps(Float16), which suggests it accumulates in
higher precision (not checked); Strassen–Winograd's additions are done in Float16 and
reach 0.56 eps at five levels.

### Reading these results

- On this GPU, with unfused additions, Strassen–Winograd pays off only at N = 16384 for
  Float32, and the cut-off must be large (2048–4096, one or two levels). The
  default cut-off is not tuned for GPUs: pass `cutoff` (4096 for Float32 on this machine).
- The GPU makes the products so fast that the memory-bound block additions dominate, as
  the CPU study found with more threads. The published GPU implementations that beat the
  vendor libraries write their own kernels to cut that memory traffic: Li, Ranka and Sahni
  [Li2011](@cite) on early NVIDIA GPUs, and, fusing the additions into the
  multiplication kernel, the SubCuber compiler for CUDA [Jangda2026](@cite) and DropSW on
  Apple M1 Pro and M4 Pro GPUs in FP16/BF16 [Andersen2026](@cite), which reports a
  cross-over near N = 2000–2500. This package does not write GPU kernels; its GPU support is meant for
  correctness on GPU arrays and for exact or generic types, not to compete with those.
- On Julia 1.10, loading GPUArrays (as CUDA.jl, Metal.jl and JLArrays.jl do) makes
  LinearAlgebra's `BLAS.gemm!` on views allocate 64 bytes per call, so `fastmul!` on CPU
  arrays then allocates 64 bytes per leaf product instead of none. Julia 1.13 is not
  affected.

## [GPU (NVIDIA RTX 3080 Laptop, CUDA)](@id perf-cuda)

The same study as on the M1's GPU, on the Windows laptop's NVIDIA GeForce RTX 3080 Laptop
GPU (16 GB, CUDA.jl 6.6, cuBLAS 13.10, driver for CUDA 13.5, default math mode: no TF32),
with `benchmark/gpu/cuda/cuda.jl`: `fastmul!` on `CuArray`s against CUDA.jl's `mul!`
(cuBLAS), the block additions as broadcasts. Float64 runs at about 0.29 TFLOP/s on this
GPU, Float32 at 9–12 and Float16 (tensor cores) at 50–68.

**Measuring.** A laptop GPU changes power state by itself: `benchmark/gpu/cuda/diagnose.jl`
saw stretches of seconds in which every product ran at about 1 TFLOP/s instead of 9–50,
for full arrays and views alike, typically after the GPU had idled while the CPU computed the
reference product. Three runs (`znver3-cuda.csv`, `-cuda-warm.csv`, `-cuda-v3.csv`, the
later ones with a warm-up and with `mul!` timed next to each scheme) gave consistent
Float64 results but Float32 and Float16 ratios at N ≤ 4096 anywhere from 0.16 to 1.6. The
table therefore takes, for every configuration, the fastest time over the three runs (a
slower power state can only add time) and divides it by the fastest `mul!`. Best cut-off and
levels in brackets.

| N | Float64 | Float32 | Float16 |
|---|---|---|---|
| 1024 | **0.88** (Strassen, 512, 1) | 1.96 | 3.6 |
| 2048 | **0.89** (SW, 512, 2) | 1.27 | 1.24¹ |
| 4096 | **0.81** (SW, 512, 3) | 1.07 (SW, 2048, 1) | –¹ |
| 8192 | **0.71** (48 + SW, 512, 3; SW 0.71) | 1.22 | 1.37 |
| 16384 | **0.71** (SW, 2048, 3) | 1.08 (SW, 2048, 3) | 1.25 (SW, 4096, 2) |

¹ cuBLAS's Float16 product at N = 2048 and 4096 never reached in these runs the 45–55
TFLOP/s that `diagnose.jl` measured for it in steady state (27 and 19 at best), so the
ratios against it would be too low. Against the diagnostic's steady-state rate, the best
scheme is about 2 times slower at 2048 and about 1.2 times at 4096.

- **Float64 gains as on a CPU**: 0.71 from N = 8192, consistent across all three runs to
  1%. With products this slow, the memory-bound additions cost little. The ⟨4,4,4⟩:48
  scheme ties with Strassen–Winograd (0.710 against 0.714 at N = 8192). Largest error:
  1.85 eps(Float64) for four levels of Strassen–Winograd.
- **Float32 and Float16 do not gain.** cuBLAS's products are fast enough that the separate
  addition passes decide, as on the M1's GPU ([GPU (Apple M1, Metal)](@ref perf-gpu)). The
  published gains on NVIDIA GPUs come from fusing the additions into the multiplication
  kernel [Jangda2026](@cite), which this package does not do.
- This GPU, like other consumer NVIDIA GPUs, runs Float64 at a small fraction of its
  Float32 rate. On GPUs with fast Float64 (NVIDIA's A100 and H100, for example), Float64
  products behave more like Float32 here, so the Float64 gain should not be expected to
  carry over (not measured).

## [GPU (NVIDIA Tesla T4, CUDA)](@id perf-t4)

The same study on a Tesla T4 (16 GB) of Google Colab (Julia 1.13.5, CUDA.jl 6.6, cuBLAS
13.11), run with `benchmark/gpu/cuda/colab_run.py`. The T4 is a data-centre GPU, but its
Float64 is slow too: `mul!` reaches about 0.25 TFLOP/s in Float64, 3–5 in Float32 and
20–32 in Float16. N = 4096 and 8192 in Float64 and Float32 were measured in three separate
sessions, the rest in one (`colab-t4-cuda.csv`, `-run2.csv`, `-run3.csv`). As above, the
table divides the fastest time of a configuration over all runs by the fastest `mul!`.

| N | Float64 | Float32 | Float16 |
|---|---|---|---|
| 1024¹ | **0.95** (SW, 512, 1) | 1.68 | 3.1 |
| 2048¹ | 1.04 (SW, 512, 2) | 1.35 | 1.85 |
| 4096 | **0.89** (SW, 2048, 1) | 1.05 (Strassen, 2048, 1) | 2.2¹ |
| 8192 | **0.80** (SW, 2048, 2) | **0.93** (Strassen, 4096, 1) | 1.14¹ |

¹ One session only.

- **Float64 gains from N = 4096**, as on the RTX 3080 but by less. Within each session the
  best ratio was 0.89 at N = 4096 all three times, and 0.78–0.82 at N = 8192, where
  Strassen–Winograd, Strassen and the ⟨4,4,4⟩:48 scheme are within 1% of each other.
  `mul!` itself varied by at most 6%. Largest error: 1.83 eps(Float64), for five levels of
  Strassen–Winograd; 0.53 for the fastest configuration.
- **Float32 gains a little at N = 8192**: 0.91, 0.91 and 0.93 within the three sessions,
  with one or two levels. `mul!` varied by 13–15% within a session, more than the gain,
  so a single timing can show anything from a clear gain to a loss. At N = 4096 no scheme
  beat the fastest `mul!` in any session.
- **Float16 does not gain**, though it comes close at N = 8192.

## [Matrices over rings (AbstractAlgebra, Nemo)](@id perf-rings)

`fastmul` on AbstractAlgebra and Nemo matrices (see [Matrices over rings](rings.md)),
against the ring's own product (`*`, classical for generic matrices, FLINT's for Nemo's
`ZZMatrix` and `fpMatrix`) and against AbstractAlgebra's generic Strassen
(`AbstractAlgebra.Strassen.mul!`), which was given the same cut-offs. Apple M1, Julia
1.13.3, Nemo 0.58.0, AbstractAlgebra 0.52.0. Entries are random: number-field and
polynomial coefficients in −9…9, field elements uniform.

Ring elements allocate, so, as for BigFloat, every case ran in its own process
(`benchmark/rings.jl`) with `GC.gc()` before every run. Each time is divided by the median,
over all processes for that ring and size, of the ring's own product (one process timed it
20% slow). In brackets: the best cut-off tried (16, 32, 64 for generic matrices; 64, 128,
256 for FLINT) and the number of levels. Raw results: `benchmark/results/rings-apple-m1.csv`.

- **Over number fields and polynomial rings**, where an element product is expensive,
  Strassen–Winograd gains as it does for BigFloat: 0.70–0.77 at N = 128, and 0.48 over
  ℚ(∛2) at N = 256. There the ring's own product slows down (the control, with the same
  blocks and no fast arithmetic, is at 0.73), so the fair measure is against the control at
  the same cut-off: 0.51 / 0.73 ≈ 0.70 for three levels, against (7/8)³ ≈ 0.67. It is as
  fast as or faster than `AbstractAlgebra.Strassen` at its best cut-off (0.48 against 0.56
  at N = 256).
- **Over AbstractAlgebra's GF(p)**, whose elements are cheap, `AbstractAlgebra.Strassen` is
  5–10% faster (0.54 against 0.60 at N = 512). Most of our time is in the leaf products, and
  multiplying blocks that are views costs about 5% more per product than multiplying
  ordinary matrices, which `AbstractAlgebra.Strassen` uses for its temporaries.
- **The ⟨4,4,4⟩:48 scheme does not pay here.** Over ℚ-based rings its coefficients 1/2 and
  1/4 put fractions into the combined blocks, so the elements grow and every later product
  costs more (0.99–1.85). Over GF(p), where elements keep their size, it ties with
  Strassen–Winograd (0.60 at N = 512).
- **Over FLINT's own matrix types, use FLINT.** FLINT multiplies `ZZMatrix` and `fpMatrix`
  with fast methods of its own, and every recursive scheme on top of it is slower: about
  1.0 at N = 256 for GF(p), and 2–4.5 times slower otherwise (1.7–4.2 times for
  `AbstractAlgebra.Strassen`).
- Sharing common subexpressions helps by 0–3%.

### Number field ℚ(∛2) (degree 3)

| N | ring's `*` (s) | `AbstractAlgebra.Strassen` | Strassen–Winograd | SW, no sharing | Strassen | 48 + SW | classical ⟨2,2,2⟩ (control) |
|---|---|---|---|---|---|---|---|
| 64 | 0.0206 | **0.91 (16, 2)** | **0.87 (16, 2)** | **0.90 (16, 2)** | **0.89 (16, 2)** | 1.84 (16, 1) | 1.04 (32, 1) |
| 128 | 0.171 | **0.80 (32, 2)** | **0.75 (16, 3)** | **0.78 (16, 3)** | **0.78 (16, 3)** | 1.56 (16, 2) | 1.00 (32, 2) |
| 256 | 1.89 | **0.56 (32, 3)** | **0.48 (16, 4)** | **0.50 (16, 4)** | **0.50 (16, 4)** | 0.99 (16, 3) | **0.73 (32, 3)** |

### Number field ℚ(2^(1/8)) (degree 8)

| N | ring's `*` (s) | `AbstractAlgebra.Strassen` | Strassen–Winograd | SW, no sharing | Strassen | 48 + SW | classical ⟨2,2,2⟩ (control) |
|---|---|---|---|---|---|---|---|
| 64 | 0.042 | **0.86 (16, 2)** | **0.88 (16, 2)** | **0.89 (16, 2)** | **0.87 (16, 2)** | 1.44 (16, 1) | 1.04 (32, 1) |
| 128 | 0.335 | **0.79 (32, 2)** | **0.77 (16, 3)** | **0.79 (16, 3)** | **0.79 (16, 3)** | 1.25 (16, 2) | 1.02 (32, 2) |

### Polynomials ℤ[y] of degree 8 (generic)

| N | ring's `*` (s) | `AbstractAlgebra.Strassen` | Strassen–Winograd | SW, no sharing | Strassen | classical ⟨2,2,2⟩ (control) |
|---|---|---|---|---|---|---|
| 64 | 0.0393 | **0.82 (16, 2)** | **0.82 (16, 2)** | **0.84 (16, 2)** | **0.82 (16, 2)** | 0.99 (16, 2) |
| 128 | 0.326 | **0.71 (16, 3)** | **0.70 (16, 3)** | **0.73 (16, 3)** | **0.71 (16, 3)** | **0.96 (16, 3)** |

### GF(p), p = 2³¹ − 1, AbstractAlgebra (generic)

| N | ring's `*` (s) | `AbstractAlgebra.Strassen` | Strassen–Winograd | SW, no sharing | Strassen | 48 + SW | classical ⟨2,2,2⟩ (control) |
|---|---|---|---|---|---|---|---|
| 128 | 0.0139 | **0.82 (16, 3)** | **0.89 (32, 2)** | **0.91 (32, 2)** | **0.89 (32, 2)** | 1.01 (32, 1) | 1.06 (64, 1) |
| 256 | 0.117 | **0.69 (16, 4)** | **0.76 (32, 3)** | **0.78 (32, 3)** | **0.76 (32, 3)** | **0.81 (32, 2)** | 1.05 (64, 2) |
| 512 | 1.07 | **0.54 (16, 5)** | **0.60 (32, 4)** | **0.60 (32, 4)** | **0.59 (32, 4)** | **0.60 (32, 3)** | 1.02 (32, 4) |

### Integers, Nemo `ZZMatrix` (FLINT)

| N | ring's `*` (s) | `AbstractAlgebra.Strassen` | Strassen–Winograd | SW, no sharing | Strassen | classical ⟨2,2,2⟩ (control) |
|---|---|---|---|---|---|---|
| 256 | 0.000645 | 2.08 (128, 1) | 2.58 (128, 1) | 2.83 (128, 1) | 2.72 (128, 1) | 2.00 (128, 1) |
| 512 | 0.00318 | 1.69 (256, 1) | 2.07 (256, 1) | 2.26 (256, 1) | 2.20 (256, 1) | 1.67 (256, 1) |
| 1024 | 0.0162 | 2.77 (256, 2) | 3.53 (256, 2) | 3.94 (256, 2) | 3.78 (256, 2) | 2.98 (256, 2) |

### GF(p), p = 2³¹ − 1, Nemo `fpMatrix` (FLINT)

| N | ring's `*` (s) | `AbstractAlgebra.Strassen` | Strassen–Winograd | SW, no sharing | Strassen | 48 + SW | classical ⟨2,2,2⟩ (control) |
|---|---|---|---|---|---|---|---|
| 256 | 0.00637 | 0.99 (64, 2) | 1.03 (128, 1) | 1.05 (128, 1) | 1.05 (128, 1) | 1.24 (64, 1) | 1.12 (128, 1) |
| 512 | 0.0154 | 2.90 (64, 3) | 3.00 (256, 1) | 2.99 (256, 1) | 2.99 (256, 1) | 3.35 (128, 1) | 3.35 (256, 1) |
| 1024 | 0.0757 | 4.21 (64, 4) | 4.33 (256, 2) | 4.38 (256, 2) | 4.38 (256, 2) | 4.54 (256, 1) | 5.48 (256, 2) |

## [Second machine: AMD Ryzen 9 5900HX, Windows](@id perf-znver3)

- AMD Ryzen 9 5900HX (Zen 3, `znver3`), 8 cores and 16 hardware threads, 32 GB DDR4-3200;
  a laptop on mains power with the manufacturer's performance power plan. Windows 11 Pro
  25H2.
- Julia 1.13.4. OpenBLAS (Julia's default) with 1 thread and with 8 threads; Intel MKL
  through MKL.jl 0.9 with 8 threads.
- Same method as above. Raw results: `benchmark/results/znver3.csv` (machine description
  in `znver3.txt`, time split in `overhead-znver3.txt`).

| Element type, BLAS | Strassen–Winograd first beats `mul!` at | Best measured | Best cut-off |
|---|---|---|---|
| Float64, OpenBLAS, 1 thread | N = 2048 (0.92) | 0.74 at N = 8192 | 512 |
| Float32, OpenBLAS, 1 thread | N = 2048 (0.97) | 0.80 at N = 8192 | 1024 |
| Float64, OpenBLAS, 8 threads | never up to N = 8192 (1.01 at best) | – | – |
| Float32, OpenBLAS, 8 threads | never up to N = 8192 (1.06 at best) | – | – |
| Float64, MKL, 8 threads | never up to N = 8192 (1.08 at best) | – | – |
| Float32, MKL, 8 threads | never up to N = 8192 (0.98 at N = 8192, a tie) | – | – |
| BigFloat (generic `mul!`) | N = 128 (0.96) | 0.58 at N = 256 (control 0.73) | 32–64 |

- **With one thread the picture matches the M1**, with the cross-over one size later
  (N = 2048 against 1024) and slightly smaller gains (0.74 against 0.69 at N = 8192). The
  order of the schemes is the same: Strassen–Winograd first, then one level of the 48
  scheme with Strassen–Winograd below it, and sharing helps by 2–5%.
- **With eight threads nothing wins up to N = 8192**, on either library. The additions run
  on one thread while the leaf products use eight, so they are half the time of
  Strassen–Winograd at N = 4096 and over three quarters for the 48 scheme (see
  [Where the time goes](@ref perf-overhead)). The best cut-off at N ≥ 4096 is the largest
  tried, 2048, which is also what the default rule gives with eight threads (256 per
  thread); 4096 was not tried.
- **The eight-thread timings are noisy.** The speed of `mul!` itself varies by a factor of
  two between neighbouring sizes (OpenBLAS Float32: 453 GFLOP/s at N = 512, 751 at 2048,
  529 at 4096), probably because a laptop's clock follows its temperature, and Strassen
  scores 0.97 at Float32 N = 4096 where Strassen–Winograd, with fewer additions, scores
  1.18. Read those ratios to about ±10%; the conclusion (no clear gain) does not depend on
  it.
- **BigFloat** repeats the M1 result: against the classical ⟨2,2,2⟩ control,
  Strassen–Winograd takes 0.58 / 0.73 ≈ 0.79 of the time at N = 256 with two levels,
  close to the 49/64 ≈ 0.77 of the multiplications it keeps.

### Float64, OpenBLAS, one thread

| N | `mul!` GFLOP/s | Strassen–Winograd | Strassen | 48 accurate_261 | 48 + SW | Strassen–Winograd, no sharing |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 54.8 | 1.13 (128, 1) | 1.20 (128, 1) | 2.19 (64, 1) | 2.19 (64, 1) | 1.20 (128, 1) |
| 512 | 54.6 | 1.00 (256, 1) | 1.00 (256, 1) | 1.49 (64, 1) | 1.57 (128, 1) | 1.02 (256, 1) |
| 1024 | 50.7 | 1.04 (512, 1) | 0.98 (512, 1) | 1.21 (128, 1) | 1.18 (256, 1) | 1.05 (512, 1) |
| 2048 | 49.9 | **0.92 (512, 2)** | **0.96 (1024, 1)** | 1.10 (256, 1) | 1.02 (512, 1) | **0.97 (1024, 1)** |
| 3000 | 55.1 | **0.91 (512, 2)** | **0.94 (1024, 1)** | 0.99 (256, 1) | 0.99 (512, 1) | **0.93 (1024, 1)** |
| 4096 | 50.1 | **0.82 (512, 3)** | **0.85 (1024, 2)** | **0.88 (512, 1)** | **0.87 (512, 2)** | **0.87 (1024, 2)** |
| 8192 | 50.6 | **0.74 (512, 4)** | – | **0.83 (1024, 1)** | **0.77 (1024, 2)** | – |

Strassen–Winograd by cut-off:

| N | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| 256 | 1.60 | 1.13 | | | | |
| 512 | 1.56 | 1.13 | 1.00 | | | |
| 1024 | 1.60 | 1.16 | 1.10 | 1.04 | | |
| 2048 | 1.39 | 1.10 | 0.97 | 0.92 | 0.93 | |
| 3000 | 1.49 | 1.14 | 0.97 | 0.91 | 0.93 | |
| 4096 | 1.27 | 0.96 | 0.86 | 0.82 | 0.84 | 0.91 |
| 8192 | | | 0.77 | 0.74 | 0.75 | |

### Float32, OpenBLAS, one thread

| N | `mul!` GFLOP/s | Strassen–Winograd | Strassen | 48 accurate_261 | 48 + SW | Strassen–Winograd, no sharing |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 106.0 | 1.24 (128, 1) | 1.35 (128, 1) | 2.99 (64, 1) | 2.98 (64, 1) | 1.36 (128, 1) |
| 512 | 112.5 | 1.02 (256, 1) | 1.08 (256, 1) | 1.69 (64, 1) | 1.68 (128, 1) | 1.07 (256, 1) |
| 1024 | 115.4 | 1.01 (512, 1) | 1.05 (512, 1) | 1.41 (128, 1) | 1.42 (256, 1) | 1.05 (512, 1) |
| 2048 | 117.6 | **0.97 (1024, 1)** | 1.00 (1024, 1) | 1.15 (256, 1) | 1.16 (512, 1) | 0.99 (1024, 1) |
| 3000 | 117.6 | **0.94 (1024, 1)** | 0.97 (1024, 1) | 1.06 (256, 1) | 1.06 (512, 1) | **0.96 (1024, 1)** |
| 4096 | 118.2 | **0.90 (1024, 2)** | **0.93 (1024, 2)** | 0.97 (512, 1) | **0.96 (1024, 1)** | **0.93 (1024, 2)** |
| 8192 | 118.8 | **0.80 (1024, 3)** | – | **0.85 (1024, 1)** | **0.83 (1024, 2)** | – |

### Float64, OpenBLAS, eight threads

| N | `mul!` GFLOP/s | Strassen–Winograd | Strassen | 48 accurate_261 | 48 + SW | Strassen–Winograd, no sharing |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 158.0 | 3.98 (128, 1) | 4.11 (128, 1) | 6.25 (64, 1) | 6.25 (64, 1) | 4.09 (128, 1) |
| 512 | 149.5 | 1.15 (256, 1) | 1.20 (256, 1) | 5.23 (64, 1) | 5.06 (64, 2) | 1.25 (256, 1) |
| 1024 | 290.3 | 1.58 (512, 1) | 1.67 (512, 1) | 4.38 (128, 1) | 4.31 (256, 1) | 1.80 (512, 1) |
| 2048 | 234.2 | 1.01 (1024, 1) | 1.06 (1024, 1) | 2.22 (256, 1) | 2.32 (512, 1) | 1.01 (1024, 1) |
| 3000 | 236.9 | 1.13 (1024, 1) | 1.13 (1024, 1) | 1.80 (256, 1) | 2.00 (512, 1) | 1.22 (1024, 1) |
| 4096 | 221.3 | 1.07 (2048, 1) | 1.09 (2048, 1) | 1.35 (512, 1) | 1.36 (1024, 1) | 1.14 (1024, 2) |
| 8192 | 240.8 | 1.09 (2048, 2) | 1.13 (2048, 2) | 1.21 (1024, 1) | 1.18 (1024, 2) | 1.12 (2048, 2) |

### Float32, OpenBLAS, eight threads

| N | `mul!` GFLOP/s | Strassen–Winograd | Strassen | 48 accurate_261 | 48 + SW | Strassen–Winograd, no sharing |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 187.5 | 3.57 (64, 2) | 4.09 (64, 2) | 5.28 (64, 1) | 5.34 (64, 1) | 4.28 (64, 2) |
| 512 | 453.4 | 2.80 (256, 1) | 2.60 (256, 1) | 11.74 (64, 1) | 9.40 (64, 2) | 2.60 (256, 1) |
| 1024 | 609.4 | 1.53 (512, 1) | 1.77 (512, 1) | 5.78 (128, 1) | 5.77 (256, 1) | 1.71 (512, 1) |
| 2048 | 751.3 | 1.51 (1024, 1) | 1.65 (1024, 1) | 3.48 (256, 1) | 3.38 (512, 1) | 1.71 (1024, 1) |
| 3000 | 592.1 | 1.09 (1024, 1) | 1.11 (1024, 1) | 2.40 (256, 1) | 2.46 (512, 1) | 1.15 (1024, 1) |
| 4096 | 529.0 | 1.18 (2048, 1) | 0.97 (2048, 1) | 1.78 (512, 1) | 1.80 (1024, 1) | 1.08 (2048, 1) |
| 8192 | 578.3 | 1.06 (2048, 2) | 1.12 (2048, 2) | 1.25 (1024, 1) | 1.30 (2048, 1) | 1.28 (2048, 2) |

### Float64, MKL, eight threads

| N | `mul!` GFLOP/s | Strassen–Winograd | Strassen | 48 accurate_261 | 48 + SW | Strassen–Winograd, no sharing |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 216.3 | 1.99 (128, 1) | 2.94 (128, 1) | 8.02 (64, 1) | 8.17 (64, 1) | 2.94 (128, 1) |
| 512 | 211.2 | 1.79 (256, 1) | 1.63 (256, 1) | 4.07 (64, 1) | 4.04 (128, 1) | 2.02 (256, 1) |
| 1024 | 169.2 | 1.25 (512, 1) | 1.33 (512, 1) | 2.57 (128, 1) | 2.57 (256, 1) | 1.42 (512, 1) |
| 2048 | 190.9 | 1.37 (1024, 1) | 1.72 (1024, 1) | 3.22 (256, 1) | 2.71 (256, 2) | 1.42 (1024, 1) |
| 3000 | 180.2 | 1.08 (1024, 1) | 1.22 (1024, 1) | 1.73 (256, 1) | 1.75 (512, 1) | 1.13 (1024, 1) |
| 4096 | 204.5 | 1.36 (2048, 1) | 1.42 (2048, 1) | 1.98 (512, 1) | 2.03 (1024, 1) | 1.43 (2048, 1) |
| 8192 | 235.1 | 1.50 (2048, 2) | 1.55 (2048, 2) | 1.65 (1024, 1) | 1.62 (2048, 1) | 1.55 (2048, 2) |

### Float32, MKL, eight threads

| N | `mul!` GFLOP/s | Strassen–Winograd | Strassen | 48 accurate_261 | 48 + SW | Strassen–Winograd, no sharing |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 710.9 | 5.35 (128, 1) | 5.31 (128, 1) | 18.57 (64, 1) | 18.89 (64, 1) | 6.44 (128, 1) |
| 512 | 434.0 | 1.62 (256, 1) | 1.75 (256, 1) | 4.55 (64, 1) | 4.63 (128, 1) | 1.67 (256, 1) |
| 1024 | 437.2 | 1.34 (512, 1) | 1.42 (512, 1) | 3.30 (128, 1) | 3.22 (256, 1) | 1.40 (512, 1) |
| 2048 | 471.2 | 1.24 (1024, 1) | 1.36 (1024, 1) | 2.43 (256, 1) | 2.39 (512, 1) | 1.31 (1024, 1) |
| 3000 | 509.9 | 1.33 (1024, 1) | 1.39 (1024, 1) | 2.27 (256, 1) | 2.24 (512, 1) | 1.36 (1024, 1) |
| 4096 | 493.4 | 1.14 (2048, 1) | 1.21 (2048, 1) | 1.81 (512, 1) | 1.84 (1024, 1) | 1.19 (2048, 1) |
| 8192 | 444.9 | 0.98 (2048, 2) | 1.03 (2048, 2) | 1.10 (1024, 1) | 1.12 (2048, 1) | 1.02 (2048, 2) |

### BigFloat

Each configuration in its own process, as above.

| N | `mul!` MFLOP/s | Strassen–Winograd | Strassen | 48 accurate_261 | classical ⟨2,2,2⟩ (control) | Strassen–Winograd, no sharing |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 14.1 | 0.97 (32, 1) | 0.99 (32, 1) | 1.23 (16, 1) | 1.03 (32, 1) | 1.02 (32, 1) |
| 128 | 14.5 | **0.96 (32, 2)** | 0.99 (64, 1) | 1.09 (16, 1) | 1.06 (64, 1) | 1.01 (64, 1) |
| 256 | 9.4 | **0.58 (64, 2)** | **0.59 (64, 2)** | **0.62 (32, 1)** | **0.73 (64, 2)** | **0.61 (64, 2)** |

## [Threaded block additions](@id perf-threads)

`plan_fastmul(…; threads = k)` splits each block addition on the CPU over `k` Julia threads
(blocks of at least 2^15 elements, by columns; the result is the same bit for bit). The
leaf products keep the BLAS library's own threads. Measured with `benchmark/threads.jl`
(raw results in `benchmark/results/threads-<cpu>.csv`). On the Apple M1 (Julia `-t 4`,
4 OpenBLAS threads):

- The addition kernel alone (`dst = X₁₁ − X₂₂`) gains up to 20% with 4 tasks on blocks of
  2048 and 4096 (one core already reaches about 30 GB/s), and nothing on 1024.
- In `fastmul!` the effect is within ±6% at cut-offs 1024 and 2048 (Float64 N = 8192,
  Strassen–Winograd: 0.80 → 0.79), and a loss of up to 33% at cut-off 512 for Float32,
  where many short additions sit between BLAS calls whose threads are still spinning.

On the AMD Ryzen 9 5900HX (Julia `-t 8`, 8 OpenBLAS threads; `threads-znver3.csv`), where
one core reaches only 18 GB/s on large blocks, threads help more but not enough:

- The kernel alone is 1.6–2.7 times faster with 4 or 8 tasks on blocks of 512 and 1024,
  1.2–1.3 times on 2048 and 4096.
- In `fastmul!` threads gain 5–18% where the additions dominate (small cut-offs, the 48
  scheme: Float64 N = 4096, 48 + SW at cut-off 512, 2.15 → 1.76), but those configurations
  are far slower than `mul!` anyway. At the best cut-off nothing beats `mul!` with 8 BLAS
  threads up to N = 8192: Strassen–Winograd 1.05 (Float64) and 1.05 (Float32) without
  threads, 1.06 and 1.11 with them.

So the default is `threads = 1` on both machines. Threaded additions narrow the gap at
small cut-offs but do not make a scheme pay against a multithreaded BLAS; fusing the
additions into the products would be the next step, as on GPUs.

## [Where the time goes](@id perf-overhead)

`benchmark/overhead.jl` splits the time of `fastmul!` at N = 4096 (Float64, OpenBLAS) into
the leaf products (timed with `mul!` on blocks of the leaf size, times the number of
leaves) and the rest, which is the block additions. It bounds the interpreter's own cost
by timing the programs on 1 × 1 blocks.

| Scheme, cut-off, levels | BLAS threads | Total | Leaf products | Additions | Interpreter (upper bound) |
|---|---|---|---|---|---|
| Strassen–Winograd, 512, 3 | 1 | 2.24 s | 85% | 15% | 0.002% |
| 48 accurate_261, 256, 2 | 1 | 2.63 s | 62% | 38% | 0.012% |
| Strassen–Winograd, 512, 3 | 4 | 0.84 s | 61% | 39% | 0.004% |
| 48 accurate_261, 256, 2 | 4 | 1.65 s | 28% | 72% | 0.021% |

On the [x86-64 machine](@ref perf-znver3) (`benchmark/results/overhead-znver3.txt`):

| Scheme, cut-off, levels | BLAS threads | Total | Leaf products | Additions | Interpreter (upper bound) |
|---|---|---|---|---|---|
| Strassen–Winograd, 512, 3 | 1 | 2.19 s | 75% | 25% | 0.003% |
| 48 accurate_261, 256, 2 | 1 | 2.84 s | 49% | 51% | 0.026% |
| Strassen–Winograd, 512, 3 | 8 | 0.91 s | 51% | 49% | 0.006% |
| 48 accurate_261, 256, 2 | 8 | 2.05 s | 22% | 78% | 0.026% |

- The interpreter costs nothing measurable (under 45 ns per block operation), so the
  program-interpreter design stays (no generated code).
- The additions are memory-bound passes over whole blocks, and by default they run on one thread.
  With four BLAS threads the leaf products get four times faster but the additions do
  not, which is why the cross-over moves up and the 48 scheme, with its many additions,
  falls behind. Splitting them over threads narrows the gap only at small cut-offs
  ([Threaded block additions](@ref perf-threads)).

## [Automatic selection](@id perf-auto)

`plan_fastmul(:auto, A, B)` (or `fastmul(A, B; scheme = :auto)`, opt-in; the default stays
Strassen–Winograd) predicts the time of `mul!` and of 1 or more levels of Strassen,
Strassen–Winograd, `accurate_261` and `accurate_261` + SW, and builds the fastest plan whose
predicted error is at most `maxerror` (units of `eps(T)`, normwise; no limit by default) and
whose workspace fits in `memory`. Time: products at the `mul!` speed of the block size plus
a cost per added element, both measured on first use and stored for later sessions
([`cost_model`](@ref); on the M1 about 0.4 s with one BLAS thread and 2 to 3 s with four, where
`mul!` is also timed at N = 2048 and 4096). `mul!` is chosen unless a plan is predicted to
gain at least 3%. Error: a per-level factor for each scheme fitted to the accuracy study
(Accuracy page, table B: within a factor of 1.3 on normal and 1.9 on uniform [0,1] data at
cut-off 64; up to 3 times too low with fewer levels, see
[Nonnegative data](@ref acc-nonnegative)).
[`fastmul_candidates`](@ref) shows every candidate with its predictions.

Validation against the measurements above (Apple M1, one BLAS thread, model measured in a
new session): the measured time of the plan `:auto` picks, relative to the fastest plan
measured at that size, and the predicted time relative to the measured one.

| N | Float32 pick | measured / best | predicted / measured | Float64 pick | measured / best | predicted / measured |
| ---: | :--- | ---: | ---: | :--- | ---: | ---: |
| 256 | `mul!` | 1.000 | 0.98 | `mul!` | 1.000 | 1.00 |
| 512 | `mul!` | 1.000 | 0.98 | SW (1) | 1.000 | 1.06 |
| 1024 | SW (1) | 1.000 | 0.99 | SW (2) | 1.000 | 1.05 |
| 2048 | SW (2) | 1.000 | 0.96 | SW (3) | 1.000 | 1.02 |
| 3000 | SW (3) | 1.026 | 0.88 | SW (3) | 1.020 | 0.98 |
| 4096 | SW (3) | 1.000 | 0.95 | SW (4) | 1.000 | 1.03 |
| 8192 | SW (4) | 1.000 | 0.94 | SW (5) | 1.000 | 1.02 |

The same on the AMD Ryzen 9 5900HX (Windows, OpenBLAS, one BLAS thread):

| N | Float32 pick | measured / best | predicted / measured | Float64 pick | measured / best | predicted / measured |
| ---: | :--- | ---: | ---: | :--- | ---: | ---: |
| 256 | `mul!` | 1.000 | 0.99 | `mul!` | 1.000 | 1.00 |
| 512 | `mul!` | 1.000 | 0.99 | `mul!` | 1.003 | 0.98 |
| 1024 | `mul!` | 1.000 | 0.98 | SW (1) | 1.056 | 0.89 |
| 2048 | SW (1) | 1.000 | 0.97 | SW (2) | 1.000 | 0.93 |
| 3000 | SW (2) | 1.018 | 0.94 | SW (2) | 1.000 | 1.00 |
| 4096 | SW (2) | 1.000 | 0.96 | SW (3) | 1.000 | 0.96 |
| 8192 | SW (3) | 1.000 | 0.97 | SW (4) | 1.000 | 0.96 |

The pick is at most 2.6% slower than the best measured plan on the M1 and 5.6% on the Ryzen
(Float64, N = 1024, where `mul!` was faster). These two tables were measured before the 3%
rule. The cost per added
element is timed on one level of Strassen–Winograd with its products left out, on matrices
larger than the caches. An earlier version timed a broadcast on 512 × 512 matrices and
multiplied it by a factor fitted on the M1; on the Ryzen, where those matrices fit in the
cache, it made additions look too cheap, and picks were up to 14% slower than the best.

### [Several BLAS threads](@id perf-auto-threads)

The same comparison with several BLAS threads (`benchmark/auto_validation.jl`, N = 256 to
8192, model measured twice; results in `benchmark/results/auto-validation-<cpu>-<blas>-<threads>.txt`).
"Slowest pick" is the largest measured time of a pick relative to the best plan measured at
that size:

| Machine | BLAS | Threads | Slowest pick | Where |
| :--- | :--- | ---: | ---: | :--- |
| Apple M1 | OpenBLAS | 4 | 1.021 | Float32, N = 4096 |
| Apple M1 | Accelerate | its own | 1.014 | Float32, N = 8192 |
| AMD Ryzen 9 5900HX | OpenBLAS | 8 | 1.086 | Float64, N = 8192 |
| AMD Ryzen 9 5900HX | MKL | 8 | 1.019 | Float32, N = 8192 |

- **On the Ryzen with OpenBLAS the picks at Float64, N ≥ 4096 can lose to `mul!`** (by 7–9%),
  which no scheme beat there. The timings of that machine with eight threads vary between
  runs, so confirm with a measurement before relying on a gain.
- The Ryzen rows apply the 3% rule afterwards to the candidates of the "extended model" in the
  result files, which has the same sizes as the model used now.
- Up to v0.4.1 the model timed `mul!` only up to N = 1024. On the Ryzen its speed still rises
  above that size (Float64, MKL: 114–123 GF/s at 1024, 188–191 at 4096), so fast schemes looked
  too good, and picks were up to 1.7 times slower than `mul!`.

## [Published sharing of additions](@id perf-published)

PLinOpt's programs for the ⟨4,4,4⟩:48 schemes, `dps48(variant; program = :plinopt)`, against
this package's own sharing (`benchmark/published_programs.jl`, Float64, OpenBLAS, default
cut-off; results in `benchmark/results/published-programs-<cpu>-openblas-<threads>.txt`). The
figures are how much faster the published program was: median over 3 to 9 rounds, with the
range. The last column is the time of the published `accurate_261` divided by that of `mul!`.

| Machine | BLAS threads | N | Levels | `rational` | `accurate` | `accurate_261` | against `mul!` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M1 | 1 | 4096 | 1 | 2.8% (+2.1 to +2.9) | 2.9% (+2.8 to +3.1) | 1.7% (+1.3 to +2.7) | 0.82 |
| Apple M1 | 1 | 8192 | 2 | 6.9% (+6.3 to +7.3) | 7.0% (+7.0 to +16.0) | 5.7% (+5.1 to +5.9) | 0.71 |
| Apple M1 | 4 | 4096 | 1 | 7.7% (+7.0 to +21.1) | 7.1% (+1.8 to +8.5) | 6.8% (−2.3 to +7.1) | 0.97 |
| Apple M1 | 4 | 8192 | 1 | 2.9% (−4.2 to +5.8) | 3.7% (+2.4 to +4.7) | 2.9% (+1.4 to +4.9) | 0.85 |
| AMD Ryzen 9 5900HX | 1 | 4096 | 1 | 2.5% (+1.4 to +3.4) | 1.6% (+1.4 to +2.9) | 3.3% (+2.8 to +3.7) | 0.84 |
| AMD Ryzen 9 5900HX | 1 | 8192 | 2 | 4.0% (−0.7 to +4.9) | 5.6% (+3.3 to +6.4) | 10.2% (+8.3 to +10.8) | 0.76 |
| AMD Ryzen 9 5900HX | 8 | 8192 | 1 | 5.8% (−3.8 to +6.8) | 4.3% (+2.5 to +5.6) | 7.0% (+6.4 to +10.9) | 1.18 |

| Scheme | Additions, own → published | Workspace at one level (× N²) | Error, published against own |
| :--- | ---: | ---: | :--- |
| `rational` | 349 → 289 | 4.75 → 4.81 | 1 to 13% larger |
| `accurate` | 330 → 256 | 4.06 → 3.63 | up to 9% smaller |
| `accurate_261` | 319 → 243 | 3.44 → 3.81 | up to 5% larger |

(Error: normwise, Float32, N = 512, one to three levels, normal and uniform data, median of 20
seeds, on both machines.)

- **The published programs had the smaller median time in every case**, by 1.6 to 10.2%, though
  single rounds went the other way in a few. The gain is larger with more levels, or when
  several BLAS threads speed up the products but not the additions.
- **The default is still this package's own sharing.** The rule set before measuring was a gain
  of at least 3% at N = 4096 and 8192 on both machines, with an error at most 10% larger. No
  scheme met it everywhere, so the published programs are an option.
- For `accurate` the published program is better in all three respects: time, workspace and error.
- They do not change where `mul!` wins: with eight threads on the Ryzen `mul!` stayed faster at
  N = 8192. At N = 4096 the default cut-off uses no fast scheme there with eight threads, so
  that size is not in the table.

## [Recording your own results](@id perf-records)

[`save_record`](@ref) writes a plan, the versions, the machine and your measurements to a JSON
file, so that results from several machines can be compared. It records no user name, host
name or path. Write it in the session that made the measurement:

```julia
plan = plan_fastmul(:auto, A, B)
fastmul!(C, A, B, plan); mul!(C, A, B)                    # compile first
times = [@elapsed(fastmul!(C, A, B, plan)) for _ in 1:5]
mul_times = [@elapsed(mul!(C, A, B)) for _ in 1:5]
save_record("run1.json", plan; times, mul_times, label = "normal")
```

To collect the records of a directory in a table (with JSON.jl):

```julia
for f in filter(endswith(".json"), readdir("records"; join = true))
    r = JSON.parsefile(f)
    levels = r["plan"]["levels"]
    println(join((r["machine"]["cpu"], r["machine"]["blas_threads"], r["problem"]["eltype"],
                  r["problem"]["N"], join((l["scheme"] for l in levels), " + "),
                  minimum(r["results"]["times"]) / minimum(r["results"]["mul_times"])), ','))
end
```

Each level has a `sha256`, the [`scheme_hash`](@ref) of its scheme, which tells apart schemes
that share a name. The scripts below write CSV files of their own instead.

## Reproducing

```bash
julia --project=benchmark benchmark/performance.jl --threads=1          # OpenBLAS, 1 thread
julia --project=benchmark benchmark/performance.jl --threads=default    # OpenBLAS, default threads
julia --project=benchmark benchmark/performance.jl --accelerate --threads=default   # macOS
julia --project=benchmark benchmark/performance.jl --mkl --threads=default          # x86-64
julia --project=benchmark benchmark/bigfloat.jl                         # BigFloat, one process per case
julia --project=benchmark benchmark/rings.jl                            # AbstractAlgebra/Nemo matrices, one process per case
julia --project=benchmark benchmark/rings.jl --report                   # tables for the rings section
julia --project=benchmark -t 4 benchmark/threads.jl                    # threaded block additions
julia --project=benchmark/gpu/cuda benchmark/gpu/cuda/cuda.jl          # NVIDIA GPU (own environment)
colab run --gpu T4 --timeout 0 benchmark/gpu/cuda/colab_run.py         # the same on Google Colab (Colab CLI)
julia --project=. benchmark/auto_validation.jl benchmark/results/apple-m1.csv   # check of :auto against a CSV
julia --project=benchmark benchmark/overhead.jl [--threads=default]
julia --project=benchmark/gpu benchmark/gpu/metal.jl                    # Apple GPU (Metal), Float32 and Float16
julia --project=benchmark benchmark/report.jl                           # tables from the CSVs
```

Results go to `benchmark/results/<cpu>.csv`, one file per machine (`<cpu>` is Julia's
`Sys.CPU_NAME`), with a `<cpu>.txt` describing the machine.

The single-thread and four-thread runs take 30 to 50 minutes each on the M1, most
of it at N = 8192.
