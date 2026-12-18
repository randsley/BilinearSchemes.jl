# Scheme metrics: rank, recursive exponent, addition counts, error-bound exponent.

_dual_exponent(q::Real) = q == Inf ? 1.0 : q == 1 ? Inf : q / (q - 1)

"""
    recursive_exponent(s::BilinearScheme) -> Float64

`3 log r / log(nmp)` for a scheme of format ⟨n,m,p⟩ and rank `r`: applied recursively, the
scheme multiplies `N × N` matrices in `O(N^e)` operations with this exponent `e`. For a
square format ⟨k,k,k⟩ it is `log_k r`. For a rectangular format the bound is reached by
combining the scheme with its two cyclic rotations, ⟨m,p,n⟩ and ⟨p,n,m⟩. Lower is faster
asymptotically; the classical algorithm gives 3.

```jldoctest
julia> recursive_exponent(strassen())   # log₂ 7
2.807354922057604

julia> recursive_exponent(classical_scheme(2, 3, 4))
3.0
```
"""
function recursive_exponent(s::BilinearScheme)
    n, m, p = s.format
    return 3 * log(rank(s)) / log(n * m * p)
end

"""
    addition_count(s::BilinearScheme) -> NamedTuple

Naive operation counts for one application of the scheme, computing every linear
combination on its own without sharing common subexpressions:

- `A`, `B`: additions forming the left and right factors, `nnz(U) - r` and `nnz(V) - r`
  (a combination of `t` terms takes `t - 1` additions);
- `C`: additions forming the outputs, `nnz(W) - np`;
- `total`: `A + B + C`;
- `scalings`: multiplications by a coefficient other than `±1`, counted over `U`, `V` and
  `W`. They are not in `total`. For the dyadic ⟨4,4,4⟩:48 schemes they are
  multiplications by powers of 2, exact in floating point barring underflow and overflow,
  or by ±3/4, which can round.

Additions are the cost that decides the cross-over against the classical algorithm. A
compiled program ([`SchemeProgram`](@ref)) can share subexpressions and do better: Strassen–Winograd needs 15
additions with sharing, against 24 here.

```jldoctest
julia> addition_count(strassen())
(A = 5, B = 5, C = 8, total = 18, scalings = 0)
```
"""
function addition_count(s::BilinearScheme)
    n, _, p = s.format
    r = rank(s)
    nz(X) = count(!iszero, X)
    scal(X) = count(x -> !iszero(x) && !isone(abs(x)), X)
    a = nz(s.U) - r
    b = nz(s.V) - r
    c = nz(s.W) - n * p
    return (A = a, B = b, C = c, total = a + b + c,
            scalings = scal(s.U) + scal(s.V) + scal(s.W))
end

"""
    growth_factor(s::BilinearScheme; p = Inf, q = 2) -> Float64

The `(p, q)`-growth factor `γ_{p,q}` of [Dumas2026](@cite), Eq. (4):

    γ_{p,q} = ‖ ( Σᵢ ‖U[:,i]‖_{q*} ⋅ ‖V[:,i]‖_{q*} ⋅ |W[j,i]| )_j ‖_p

where `q*` is the dual exponent of `q` (`1/q + 1/q* = 1`). The forward error of the scheme
applied `ℓ` times satisfies `‖Ĉ − AB‖_p ≤ f_{p,q} ‖A‖_q ‖B‖_q ε + O(ε²)` with
`f_{p,q} = O(γ_{p,q}^ℓ)`, the norms being vector norms of the flattened matrices
[Dumas2026](@cite). Lower is better. The default `(p, q) = (∞, 2)` is the case that paper
optimises.

The paper writes the formula for row-major `L, R, P`; the norms do not depend on the order
of the entries, so the value is the same for this package's column-major `U, V, W`. The
result is computed in `Float64`.

```jldoctest
julia> growth_factor(strassen())   # 4 + 2√2
6.828427124746192

julia> growth_factor(strassen(); p = Inf, q = Inf)
12.0
```
"""
function growth_factor(s::BilinearScheme; p::Real = Inf, q::Real = 2)
    (p >= 1 && q >= 1) || throw(ArgumentError("p and q must be ≥ 1, got p = $p, q = $q"))
    qs = _dual_exponent(q)
    U, V, W = Float64.(s.U), Float64.(s.V), Float64.(s.W)
    weights = [norm(view(U, :, i), qs) * norm(view(V, :, i), qs) for i in 1:rank(s)]
    rows = [sum(weights[i] * abs(W[j, i]) for i in 1:rank(s)) for j in axes(W, 1)]
    return norm(rows, p)
end

"""
    error_bound_exponent(s::BilinearScheme; p = Inf, q = 2) -> Float64

`log_k γ_{p,q}` for a square scheme of format ⟨k,k,k⟩, with `γ_{p,q}` from
[`growth_factor`](@ref): applied recursively to `n × n` matrices, the error bound grows like
`n^(log_k γ_{p,q})` [Dumas2026](@cite). Lower is more accurate. Throws an `ArgumentError`
for a non-square format.

```jldoctest
julia> round(error_bound_exponent(strassen()), digits = 3)
2.772
```
"""
function error_bound_exponent(s::BilinearScheme; p::Real = Inf, q::Real = 2)
    n, m, k = s.format
    n == m == k || throw(ArgumentError("error_bound_exponent needs a square format " *
                                       "⟨k,k,k⟩, got ⟨$n,$m,$k⟩"))
    return log(n, growth_factor(s; p, q))
end
