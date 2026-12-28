# The six orientations of a scheme. With D = Cᵀ, a scheme for ⟨n,m,p⟩ is a decomposition of
# trace(A B D), which is unchanged by cyclic shifts, so the same products give ⟨m,p,n⟩ and
# ⟨p,n,m⟩; and (AB)ᵀ = BᵀAᵀ gives the transposed formats.
using BilinearSchemes

# The orientations themselves are the package's (`orientations`, `orient`); the study numbers
# them 0:5 as the package does (`k % 3` rotations, then a transposition if `k ≥ 3`).
"Orientation `k` in 0:5 of a scheme or a `ReducedScheme`, verified."
orient_at(s, k::Integer) = BilinearSchemes._orientation(s, k)

"""
Format and additions `(A, B, C)` of orientation `k`, from those of the scheme. A linear map
with `a` inputs and `r` outputs computed with `x` additions gives its transpose with
`x + r − a` (transposition principle), which is what changing between input and output costs.
"""
function orient_counts(format, r, adds, k)
    (n, m, p), (a, b, c) = format, adds
    for _ in 1:k%3
        (n, m, p), (a, b, c) = (m, p, n), (b, c - (r - n * p), a + (r - n * m))
    end
    return k >= 3 ? ((p, m, n), (b, a, c)) : ((n, m, p), (a, b, c))
end

# Root-sum-square amplification of the errors of the products, over that of the classical
# algorithm (Sidebottom, arXiv:2611.38484, Eq. (4)), for the scheme as it is (output C) and
# for its two cyclic orientations ⟨m,p,n⟩ and ⟨p,n,m⟩, whose outputs are the transposes of the
# A and the B factor: trace(ABC) is symmetric, so U, V and W only change places. "streams"
# are the blocks read and written by the widest of the three passes (Section 4.2 there).
function amplifications(s)
    U, V, W = Float64.(s.U), Float64.(s.V), Float64.(s.W)
    n, m, p = s.format
    sq(X) = vec(sum(abs2, X; dims = 1))
    amp(out, x, y, inner) = sqrt(maximum(abs2.(out) * (sq(x) .* sq(y))) / inner)
    return amp(W, U, V, m), amp(U, V, W, p), amp(V, W, U, n)
end
