# Contributing

Bug reports, questions, measurements from other machines and pull requests are welcome, in the
[issue tracker](https://github.com/randsley/FastMatrixMultiplication.jl/issues).

## Support

The package is maintained by one person, in spare time, so answers may take a while. The
supported Julia versions are the current long-term support release and the current release.
The API may still change before version 1.0; changes are listed in [NEWS.md](NEWS.md).

## Reporting a problem

Please include a short example that shows it, the output of `versioninfo()` and of
`LinearAlgebra.BLAS.get_config()`, the element type and the matrix sizes. For a timing, also
give the number of BLAS threads and the time of `mul!` on the same inputs.

## Pull requests

- For anything larger than a small fix, open an issue first, so that we can agree on it.
- Add tests, and run them with `julia --project=. -e 'using Pkg; Pkg.test()'`.
- Exported names need a docstring. Documentation builds with
  `julia --project=docs -e 'using Pkg; Pkg.instantiate()'` and `julia --project=docs docs/make.jl`.
- Say where an algorithm or scheme comes from, and cite it in `docs/src/refs.bib`.

## Schemes

Every scheme is verified exactly before it is used, and no exception is made for new ones.
Scheme files are not added to the repository, except the few built-in ones and test data:
readers and the catalogue download give access to the rest. Files need a licence that allows
what is done with them.

## Measurements

State the machine, BLAS library, threads, Julia and package versions, and the number of runs.
Compare with `mul!` from the same library. Results where no fast scheme wins are as useful as
gains.
