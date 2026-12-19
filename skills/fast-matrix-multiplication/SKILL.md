---
name: fast-matrix-multiplication
description: Choose, measure and study fast matrix multiplication schemes (Strassen, Strassen–Winograd, ⟨4,4,4⟩:48, Perminov's catalogue) in Julia with FastMatrixMultiplication.jl. Use when someone asks whether fastmul, Strassen or another fast scheme would beat mul! or BLAS for their matrices, which scheme, cut-off or recursion depth to use, how accurate it is, or how much workspace it needs; and when they want to find, verify, describe or compare bilinear schemes of a format such as 5×5×5. Triggers include "FastMatrixMultiplication.jl", "fastmul", "plan_fastmul", "Strassen in Julia", "speed up a large matrix product in Julia", "rank of the best known n×m×p scheme". Not for ordinary linear algebra, small matrices in general code, sparse products, or other languages' libraries.
---

# Fast matrix multiplication with FastMatrixMultiplication.jl

Every number you give must come from running the package in this session, or from its documentation with the machine it was measured on. Do not answer from memory: the result depends on the size, element type, BLAS library, threads and processor, and often plain `mul!` is the right answer.

## Setup

The scripts are in `scripts/` next to this file. Run them with an environment that has the package, v0.4 or later:

```bash
julia --project=DIR <this skill's folder>/scripts/advise.jl --size=4096 --type=Float64 --blas-threads=1
```

`DIR` is the user's project if it has the package, or a checkout of the package. If neither exists, ask before installing it, and use a temporary environment, not the user's project.

| Script | What it does | Cost |
| :--- | :--- | :--- |
| `advise.jl` | predicts time, error and workspace of each candidate; prints the choice and the code | seconds |
| `measure.jl` | measures time and error against `mul!` and a classical control, with random inputs | `--estimate` tells you first |
| `scheme_report.jl` | finds and verifies a scheme, and reports its properties and source | seconds; one small download for a catalogue scheme |

The options are in the comment at the top of each script.

## Which job is it?

- **"Should I use this, and how?"** Read `references/users.md`.
- **"Find, verify, describe or compare schemes."** Read `references/researchers.md`.

## Rules

1. Say which numbers are predictions (`advise.jl`) and which are measurements (`measure.jl`), and name the machine, BLAS library and thread count.
2. The scripts measure the computer they run on. If the user's matrices will be multiplied on another machine, say that the numbers do not carry over, and give the command to run there.
3. Recommend `mul!` plainly when it wins, or when the gain is a tie (within 3% measured, 5% predicted).
4. Never call something the fastest, the first or the best known without a benchmark or a citation. "Lowest rank in the index" is not "best known rank".
5. Ask before a run of more than about two minutes, a download of more than one scheme, or installing anything. Do not run anything else while timing.
6. Credit the source `scheme_report.jl` prints when a scheme goes into a paper or code.
