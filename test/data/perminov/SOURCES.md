# Sources of the Perminov test schemes

Copied unchanged (apart from the file names) from Andrew Perminov's flip-graph catalogue,
https://github.com/dronperminov/FastMatrixMultiplication, commit `17eeaf7e60843ce7e0b75cb7a839fb4373759cc3`
(2026-12-08). The catalogue is MIT licensed; its licence is in `LICENSE` here. The paper
describing it is arXiv:2603.02398 (`Perminov2026` in `docs/src/refs.bib`).

All six are Perminov's own results (`schemes/results/`), not the third-party schemes the
catalogue collects under `schemes/known/`.

| File here | Path in the catalogue | Format | Rank | Coefficients |
| :--- | :--- | :--- | ---: | :--- |
| `2x2x2_m7_ZT.json` | `schemes/results/serendipitous_base/2x2x2_m7_1c41400a3d0554efd81fa453a0f625141c826508_ZT.json` | ⟨2,2,2⟩ | 7 | 0, ±1 |
| `3x3x3_m23_c88_ZT.json` | `schemes/results/naive_addition_reduced_ZT/3x3x3_m23_c88_ZT.json` | ⟨3,3,3⟩ | 23 | 0, ±1 |
| `2x4x4_m26_ZT.json` | `schemes/results/ZT/2x4x4_m26_ZT.json` | ⟨2,4,4⟩ | 26 | 0, ±1 |
| `2x3x7_m35_Q.json` | `schemes/results/serendipitous_base/2x3x7_m35_7eb3b298bd86083c27dce063b31571bb03c07bdb_Q.json` | ⟨2,3,7⟩ | 35 | rationals, denominators 3, 5, 7, 9, 17, 51 |
| `2x2x2_m7_cr15_cn24_ZT_reduced.json` | `schemes/results/addition_reduced_ZT/2x2x2_m7_cr15_cn24_ZT_reduced.json` | ⟨2,2,2⟩ | 7 | 0, ±1; shared additions |
| `3x3x3_m23_cr55_cn122_ZT_reduced.json` | `schemes/results/addition_reduced_ZT/3x3x3_m23_cr55_cn122_ZT_reduced.json` | ⟨3,3,3⟩ | 23 | 0, ±1; shared additions |

They are chosen to cover a square and two rectangular formats (so a confusion of `n` and
`p` cannot verify) and both integer and non-dyadic rational coefficients.
