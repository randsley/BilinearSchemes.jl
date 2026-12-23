# Helping someone choose

## 1. What you need to know

Sizes, element type, where it runs (CPU with how many BLAS threads, GPU, exact ring), how much error is acceptable, and whether rows or columns differ greatly in scale. Read the user's code first, and ask only for what is missing and would change the answer. Without an answer, assume `Float64`, the default BLAS threads and no error limit, and say so.

## 2. CPU, floating point

Run `advise.jl`, with `--blas-threads` set to what the user's program uses (Julia's default is several). Then:

- **Predicted choice is `mul!`:** say so and stop. The user needs no package.
- **A faster BLAS comes first.** It can gain more than any scheme: on Apple computers suggest timing `mul!` with AppleAccelerate.jl, on x86-64 with MKL.jl. Then ask the scheme question again with that BLAS loaded, because the answer changes with it.
- **One BLAS thread, clear gain:** give the code it prints. Offer `measure.jl` to confirm.
- **Several BLAS threads, or a gain under 5%:** the prediction is less certain there (with 8 threads on one machine picks were up to 9% slower than the best). Run `measure.jl` before recommending a fast scheme, and trust the measurement where they differ.
- **Error limit:** pass `--maxerror` (normwise, in units of `eps(T)`), and `--inputs=normal` for entries of both signs or `nonnegative` for entries ≥ 0 when you know which. `nonnegative` was fitted to uniform [0,1] entries: for skewed or sparse nonnegative data the errors can behave as for signed data, so use the default `general`, or measure the error on the user's own matrices. The limit applies to a prediction, not to a bound; `measure.jl` measures the error.
- **Workspace limit:** pass `--memory-gb`; `measure.jl` takes it too, and then times what `:auto` picks within the limit.
- **Several products of one size:** build the plan once and use `fastmul!`. One plan must not be used by two tasks at once.

In `measure.jl`'s output, compare the fast scheme with the classical control too: if the control is also faster than `mul!`, part of the gain is only from blocking.

## 3. Badly scaled inputs

If some rows or columns are orders of magnitude larger than others **and** the small entries of the product matter, a fast scheme can lose every digit of those entries while the normwise error looks normal. `:auto`, `advise.jl` and `measure.jl` do not test for this. From v0.5 of the package, `suggest_scaling(A, B)` does: it suggests a `scaling` setting, and a large estimate for the suggested setting (100 or more) means `mul!`. It can miss damage, above all in sparse matrices. Without it, recommend `mul!`, or `fastmul(A, B; scheme = dps48(:accurate_261), scaling = :both)`, which needs a floating-point type and copies the inputs. Suggest checking on the user's data against a `mul!` product in higher precision, entry by entry, relative to `abs.(A) * abs.(B)`.

## 4. Where `:auto` and the scripts do not apply

- **GPU arrays:** `:auto` refuses them, and the default cut-off is not tuned for GPUs. Pass `cutoff`, and time it on the user's GPU against the array type's own `mul!`, with synchronisation and the fastest of several runs of each. The Performance page has what was measured on NVIDIA and Apple GPUs.
- **AbstractAlgebra and Nemo matrices:** products are exact, so there is no accuracy question. Nemo's FLINT matrices (`ZZMatrix`, `QQMatrix`, `fpMatrix`, `FqMatrix`): use Nemo's own `*`; if it is too slow, FLINT's own threads are the thing to try. Generic matrices over number fields, polynomial or residue rings: try `fastmul(A, B; cutoff = 16)` and `32`, and time both against `*`. Schemes with fractional coefficients need their denominators to be units of the ring.
- **Integers:** products of machine integers can overflow in intermediate sums, as with `*`; wrapped results still agree with `*` for schemes with integer coefficients.
- **BigFloat:** `:auto` runs but is not validated; measure.

## 5. Documentation

Use it for measured numbers on named machines. In a checkout of the package it is in `docs/src/`; online at https://randsley.github.io/BilinearSchemes.jl/stable/ (or `/dev/`): `choosing/`, `performance/`, `accuracy/`, `rings/`.

## Answer

Lead with the recommendation and the code. Then the predicted or measured gain and error with the machine, and the one or two limits that apply to this user. Leave out the rest.
