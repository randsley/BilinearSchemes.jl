"""
    BilinearSchemes

Recursive fast matrix multiplication from published bilinear (tensor-decomposition) schemes,
such as Strassen and the rational 4x4x4:48 algorithm. Each scheme is verified exactly over the
rationals before use. This is early development: the API may change.
"""
module BilinearSchemes

using LinearAlgebra
import JSON
import Downloads
import SHA
using Scratch: @get_scratch!

export BilinearScheme, VerificationResult, verify, isvalid_scheme, evaluate
export recursive_exponent, addition_count, growth_factor, error_bound_exponent
export classical_scheme, strassen, strassen_winograd, dps48
export read_sms, read_perminov
export ReducedScheme, read_slp, read_perminov_reduced
export PerminovEntry, perminov_index, perminov_commit, perminov_path, perminov_scheme
export SchemeProgram, run_program, run_program!
export FastMulPlan, plan_fastmul, workspace_length, fastmul, fastmul!, suggest_scaling
export fastmul_candidates, CostModel, cost_model
export scheme_hash, save_record
export orientations, orient

include("schemes/types.jl")
include("schemes/verify.jl")
include("schemes/evaluate.jl")
include("schemes/compose.jl")
include("schemes/analysis.jl")
include("codegen/reduced.jl")
include("schemes/orient.jl")
include("schemes/builtin.jl")
include("io/perminov.jl")
include("io/sms.jl")
include("io/slp.jl")
include("io/catalogue.jl")
include("codegen/cse.jl")
include("codegen/program.jl")
include("recursive.jl")
include("api.jl")
include("scaling.jl")
include("auto.jl")
include("record.jl")

end # module
