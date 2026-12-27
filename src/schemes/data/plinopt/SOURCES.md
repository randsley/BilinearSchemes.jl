# Sources of the scheme files in this directory

The nine `.sms` files are copied unchanged from PLinOpt, `data/` directory,
https://github.com/jgdumas/plinopt, commit 510e8f34676108530798a4a862a8e7a537343981
(fetched 2026-12-07). The nine `.slp` files, the straight-line programs of the same names, are
copied unchanged from the same directory at commit 5fecb2cb6d418488ca40acb88e14813da8a4dab7
(fetched 2026-12-24).

PLinOpt authors: Jean-Guillaume Dumas, Bruno Grenet, Clément Pernet, Alexandre Sedoglavic.
Licence: CeCILL-B (`Licence_CeCILL-B_V1-en.txt` in this directory, copied from the same
commit). The rest of BilinearSchemes.jl is MIT-licensed; these files keep their
original licence. J.-G. Dumas confirmed by email (2026-12-08) that redistributing them
here in this way is acceptable, and has since confirmed (December 2026) that the `.slp` files
can be used too.

| Files | Scheme | Paper |
| :--- | :--- | :--- |
| `4x4x4_48_rational_{L,R,P}.sms` | ⟨4,4,4⟩:48, rational | Dumas, Pernet & Sedoglavic, arXiv:2506.13242 (hal-05112145) |
| `4x4x4_48_accurate_{L,R,P}.sms` | ⟨4,4,4⟩:48, more accurate variant | Dumas, Pernet & Sedoglavic, arXiv:2603.18699 v3 |
| `4x4x4_48_accurate_261_{L,R,P}.sms` | ⟨4,4,4⟩:48, later accurate variant | to appear in a new version of arXiv:2603.18699 |

The `accurate` file is the scheme of arXiv:2603.18699 **v3** (29 July 2026): the paper's
concluding remarks name `data/4x4x4_48_accurate_{L,R,P}`, its straight-line program has 284
operations (PLinOpt commit fb753b5, 2026-06-23, "4x4x4:48|284 rational accurate"), and the
growth factors computed from these files reproduce the paper's Table 2
(γ∞,2 = 25.456, γ2,2 = 91.21). Version 1 of the paper (March 2026) reported different figures
and describes an earlier scheme. The `accurate_261` file came with PLinOpt pull request #42
(https://github.com/jgdumas/plinopt/pull/42, merged 2026-12-02, "<4x4x4:48>: shorter
schedules, accurate 278 and 261, sparse 218") by GitHub user 20000419, whose work reduced
the operation count of its straight-line program from 262 to 261. It has different
coefficients from `accurate`, with growth factor γ∞,2 = 16√2 ≈ 22.627 by Eq. (4) of
arXiv:2603.18699. J.-G. Dumas has said (email, 2026-12-08) that it will appear in a new
version of arXiv:2603.18699; cite that version once it is out. PLinOpt's `accurate_278` file is not
shipped: it is the same decomposition as `accurate`, with the products reordered and rescaled.

The straight-line programs compute the same three schemes with 289 (`rational`), 256
(`accurate`) and 243 (`accurate_261`) additions; scalings by constants, which PLinOpt counts
as operations too, are not included in these figures.

Format: see PLinOpt `data/README.md`. Conversion to this package's convention is done by
`read_sms` and `read_slp`, and every scheme is verified exactly when it is loaded.
