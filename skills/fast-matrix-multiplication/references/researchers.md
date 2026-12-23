# Helping someone study schemes

## Find

```bash
julia --project=DIR scripts/scheme_report.jl --list --format=5,5,5        # the index; downloads nothing
julia --project=DIR scripts/scheme_report.jl --format=5,5,5               # lowest rank in the index
julia --project=DIR scripts/scheme_report.jl --format=5,5,5 --ring=ZT     # coefficients -1, 0, 1 only
```

The index is Perminov's catalogue at one pinned commit. It is wide, not deep: most formats have only a few files. Formats are ordered, so also try permutations of n, m, p; the script names the permuted formats that exist. For the best known rank today, check the Lille catalogue, https://fmm.univ-lille.fr/, and cite it.

From Julia: `perminov_index(; format, ring, maxrank)`, `perminov_scheme(n, m, p; ring, rank)`, `read_sms(prefix, format)`, `read_perminov(path)`, and `BilinearScheme(name, (n, m, p), U, V, W)` for a new scheme.

## Verify and describe

`scheme_report.jl` verifies over the rationals on every pair of elementary matrices, so a pass is a proof for that file, non-commuting entries included. It also reports:

- **rank** and the exponent for recursive use;
- **block additions** per level, written out and with this package's sharing. Published straight-line programs may need fewer, so do not present the shared count as the scheme's minimum;
- **growth factor** γ∞,2, a worst-case quantity. It does not rank typical errors: do not conclude that a scheme is more accurate in practice from it. Measure;
- **workspace** for one recursion level;
- **source** and whom to credit.

## Compare

Compare schemes at the same problem size and a similar block size, not by rank alone: different formats reduce the size at different rates. A plan can mix formats, one per level: `plan_fastmul([s1, s2], A, B; cutoff)`; the last repeats.

A fair speed comparison has `mul!` from the same BLAS library, the classical scheme of the same format (`classical_scheme(n, m, p)`) as a control with the same blocks, interleaved repetitions, the fastest time of each, and the spread. A fair accuracy comparison has several seeds, both signed and nonnegative inputs, a reference in higher precision, and the same number of levels or the same block size, stated.

For full studies, use the scripts in `benchmark/` of a package checkout (`performance.jl`, `accuracy_fastmul.jl`, `accuracy_inputs.jl`); the docs give their commands. Some take the better part of an hour: ask first.

## Report

Give the package version, Julia version, processor, BLAS library and threads, element type, sizes, cut-off and levels, number of runs, and the catalogue commit. Cite the scheme's paper, and this package through its `CITATION.cff`. Say what was not measured.
