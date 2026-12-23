# Claude skill

The repository contains a skill for [Claude Code](https://claude.com/claude-code),
`skills/fast-matrix-multiplication`: instructions and three scripts with which Claude helps
to choose a scheme for your matrices, or to find, verify and describe schemes. Claude runs
the package for every number instead of answering from memory. The skill needs version 0.4 of
the package or later.

## Installation

Copy the folder to your personal skills folder, or to `.claude/skills/` in one project:

```bash
git clone --depth 1 https://github.com/randsley/BilinearSchemes.jl
mkdir -p ~/.claude/skills
cp -r BilinearSchemes.jl/skills/fast-matrix-multiplication ~/.claude/skills/
```

Then ask, for example, "I multiply 8000 × 8000 Float64 matrices in Julia with one BLAS
thread: would a fast scheme help?", or "Find and verify a 5×5×5 scheme with coefficients
−1, 0 and 1".

## The scripts on their own

They are ordinary Julia scripts and work without Claude, from an environment that has the
package (`DIR`). From the folder of a checkout:

```bash
cd BilinearSchemes.jl/skills/fast-matrix-multiplication
julia --project=DIR scripts/advise.jl --size=4096 --blas-threads=1     # predictions and code to use
julia --project=DIR scripts/measure.jl --size=4096 --blas-threads=1    # time and error on this machine
julia --project=DIR scripts/scheme_report.jl --format=5,5,5            # verify and describe a scheme
```

`advise.jl` prints the predictions of [`fastmul_candidates`](@ref). `measure.jl` times
`mul!`, the plan `:auto` picks, the default plan and a classical control with the same
blocks, with random inputs, and estimates each error against compensated products with
random vectors. `scheme_report.jl` reads a scheme from Perminov's catalogue, a file or the
built-in ones and prints its exact verification, rank, additions, growth factor, workspace
and source. The options are in the comment at the top of each script.
