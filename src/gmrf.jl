import Base: length
import Distributions:
    AbstractMvNormal,
    mean,
    cov,
    invcov,
    logdetcov,
    sqmahal,
    sqmahal!,
    gradlogpdf,
    _rand!,
    var,
    std

########################################################
#
#    InformationVector
#
#    Wrapper type to distinguish information vector from mean
#    in GMRF constructors
#
########################################################

"""
    InformationVector(data::AbstractVector)

Wrapper type for information vectors (Q * μ) used in GMRF construction.
This allows distinguishing between constructors that take mean vectors 
vs information vectors.
"""
struct InformationVector{T}
    data::Vector{T}

    InformationVector(data::AbstractVector{T}) where {T} = new{T}(Vector{T}(data))
end

Base.length(iv::InformationVector) = length(iv.data)
Base.eltype(::InformationVector{T}) where {T} = T

########################################################
#
#    AbstractGMRF
#
#    Abstract type for Gaussian Markov Random Fields. The methods a subtype must
#    implement are listed in the docstring below.
#
########################################################
"""
    AbstractGMRF

A [Gaussian Markov Random Field](https://en.wikipedia.org/wiki/Markov_random_field#Gaussian) 
(GMRF) is a special case of a multivariate normal distribution where the precision matrix
is sparse. The zero entries in the precision correspond to conditional independencies.

# Implementing a GMRF type

A subtype must implement
- `mean(d)`: the mean vector,
- [`precision_map`](@ref)`(d)`: the precision, as a matrix or linear map,
- [`logdetcov`](@ref logdetcov(::AbstractGMRF))`(d)`: the log-determinant of the covariance.

From these, `length`, [`precision_matrix`](@ref), `logpdf`, `sqmahal` and `gradlogpdf`
follow. Sampling with `rand` additionally needs `Distributions._rand!(rng, d, x)`, which
fills `x` with a sample, and marginal variances (`var`, `std`) need `var(d)`.
"""
abstract type AbstractGMRF{T <: Real, L <: Union{LinearMaps.LinearMap{T}, AbstractMatrix{T}}} <: AbstractMvNormal end

linsolve_cache(x::AbstractGMRF) = x.linsolve_cache
mean(s::AbstractGMRF) = s.mean

function precision_map end

"""
    precision_map(::AbstractGMRF)

Return the precision (inverse covariance) map of the GMRF.
"""
precision_map(::AbstractGMRF)

"""
    precision_matrix(::AbstractGMRF)

Return the precision (inverse covariance) matrix of the GMRF.
"""
precision_matrix(x::AbstractGMRF{T, <:LinearMaps.LinearMap}) where {T} = to_matrix(precision_map(x))
precision_matrix(x::AbstractGMRF{T, <:AbstractMatrix}) where {T} = precision_map(x)

length(d::AbstractGMRF) = Base.size(precision_map(d), 1)

### Generic derived methods
invcov(d::AbstractGMRF) = Symmetric(precision_matrix(d))
cov(::AbstractGMRF) = throw(ArgumentError("Prevented forming dense covariance matrix in memory."))

"""
    logdetcov(d::AbstractGMRF) -> Real

Log-determinant of the covariance of `d`, i.e. `-logdet(Q)` for its precision `Q`.
Part of the [`AbstractGMRF`](@ref) interface: every GMRF type implements it, typically from
the Cholesky factorization of the precision.
"""
logdetcov(::AbstractGMRF)

sqmahal(d::AbstractGMRF, x::AbstractVector) = (
    Δ = x - mean(d);
    dot(Δ, precision_map(d) * Δ)
)
sqmahal!(r::AbstractVector, d::AbstractGMRF, x::AbstractVector) = (r .= sqmahal(d, x))

gradlogpdf(d::AbstractGMRF, x::AbstractVector) = -precision_map(d) * (x .- mean(d))

# Without this, `rand` on a GMRF type that doesn't implement `_rand!` recurses through
# Distributions' sampling methods until the stack overflows.
_rand!(rng::AbstractRNG, d::AbstractGMRF, x::AbstractVector) =
    throw(MethodError(_rand!, (rng, d, x)))

# Without this, `var` falls into Statistics' generic `var(itr)` and fails on `iterate`.
var(d::AbstractGMRF) = throw(MethodError(var, (d,)))
std(d::AbstractGMRF) = sqrt.(var(d))

#####################
#
#    GMRF
#
#####################
"""
    GMRF(mean, precision, alg=LinearSolve.DefaultLinearSolver(); Q_sqrt=nothing, rbmc_strategy=RBMCStrategy(1000), linsolve_cache=nothing)

A Gaussian Markov Random Field with mean `mean` and precision matrix `precision`.

# Arguments
- `mean::AbstractVector`: The mean vector of the GMRF.
- `precision::Union{LinearMap, AbstractMatrix}`: The precision matrix (inverse covariance) of the GMRF.
- `alg`: LinearSolve algorithm to use for linear system solving. Defaults to `LinearSolve.DefaultLinearSolver()`.
- `Q_sqrt::Union{Nothing, AbstractMatrix}`: Square root of precision matrix Q, used for sampling when algorithm doesn't support backward solve.
- `rbmc_strategy`: RBMC strategy for marginal variance computation when selected inversion is unavailable. Defaults to `RBMCStrategy(1000)`.
- `linsolve_cache::Union{Nothing, LinearSolve.LinearCache}`: Existing LinearSolve cache to reuse. If `nothing`, creates a new cache. Useful for iterative algorithms requiring factorization reuse.

# Type Parameters
- `T<:Real`: The numeric type (e.g., Float64).
- `PrecisionMap<:Union{LinearMap{T}, AbstractMatrix{T}}`: The type of the precision matrix.

# Fields
- `mean::Vector{T}`: The mean vector.
- `precision::PrecisionMap`: The precision matrix.
- `Q_sqrt::Union{Nothing, AbstractMatrix{T}}`: Square root of precision matrix for sampling.
- `linsolve_cache::LinearSolve.LinearCache`: The LinearSolve cache for efficient operations.
- `rbmc_strategy`: RBMC strategy for variance computation fallback.

# Notes
The LinearSolve cache is constructed automatically (if not provided) and is used to compute means, variances, 
samples, and other GMRF quantities efficiently. The algorithm choice determines which 
optimization strategies (selected inversion, backward solve) are available. When selected
inversion is not supported, marginal variances are computed using the configured RBMC strategy.
Providing an existing `linsolve_cache` enables factorization reuse in iterative algorithms.
"""
struct GMRF{
        T <: Real, VMean <: AbstractVector{T},
        VInfo <: Union{Nothing, AbstractVector{T}},
        PrecisionMap <: Union{LinearMap{T}, AbstractMatrix{T}}, QSqrt,
        Cache <: LinearSolve.LinearCache, RBMCStrat,
    } <: AbstractGMRF{T, PrecisionMap}
    mean::VMean
    information_vector::VInfo
    precision::PrecisionMap
    Q_sqrt::QSqrt
    linsolve_cache::Cache
    rbmc_strategy::RBMCStrat
end

# Constructor 1: From mean vector
function GMRF(
        mean::AbstractVector,
        precision::PrecisionMap,
        alg = nothing;
        Q_sqrt = nothing,
        rbmc_strategy = RBMCStrategy(1000),
        linsolve_cache = nothing
    ) where {PrecisionMap <: Union{LinearMap, AbstractMatrix}}
    n = length(mean)
    n == size(precision, 1) == size(precision, 2) ||
        throw(ArgumentError("size mismatch"))
    T = promote_type(eltype(mean), eltype(precision))
    if eltype(mean) != T
        mean = convert(AbstractVector{T}, mean)
    end
    if eltype(precision) != T
        if precision isa LinearMap
            precision = LinearMap{T}(convert(AbstractMatrix{T}, to_matrix(precision)))
        else
            precision = convert(AbstractMatrix{T}, precision)
        end
    end

    # Set up LinearSolve cache
    if linsolve_cache === nothing
        # Prepare the matrix for LinearSolve and resolve the algorithm, falling back to
        # LinearSolve's default when `alg` cannot handle this precision's storage type
        A_linsolve, resolved_alg = resolve_linsolve(precision, alg)
        prob = LinearProblem(A_linsolve, copy(mean))
        linsolve_cache = init(prob, resolved_alg)
    end

    return GMRF{T, typeof(mean), Nothing, typeof(precision), typeof(Q_sqrt), typeof(linsolve_cache), typeof(rbmc_strategy)}(mean, nothing, precision, Q_sqrt, linsolve_cache, rbmc_strategy)
end

# Constructor 2: From information vector
function GMRF(
        information::InformationVector{T},
        precision::PrecisionMap,
        alg = nothing;
        Q_sqrt = nothing,
        rbmc_strategy = RBMCStrategy(1000),
        linsolve_cache = nothing
    ) where {T <: Real, PrecisionMap <: Union{LinearMap{T}, AbstractMatrix{T}}}
    n = length(information)
    n == size(precision, 1) == size(precision, 2) ||
        throw(ArgumentError("size mismatch"))

    # Set up LinearSolve cache and solve for mean
    if linsolve_cache === nothing
        # Prepare the matrix for LinearSolve and resolve the algorithm, falling back to
        # LinearSolve's default when `alg` cannot handle this precision's storage type.
        # Conditioning inherits `alg` from the prior, whose precision may be stored
        # differently than the posterior's (e.g. SymTridiagonal prior -> sparse posterior).
        A_linsolve, resolved_alg = resolve_linsolve(precision, alg)
        prob = LinearProblem(A_linsolve, copy(information.data))
        linsolve_cache = init(prob, resolved_alg)
    else
        # Reuse provided cache but update RHS for solving
        linsolve_cache.b .= information.data
    end
    mean = copy(solve!(linsolve_cache).u)

    return GMRF{T, typeof(mean), typeof(information.data), typeof(precision), typeof(Q_sqrt), typeof(linsolve_cache), typeof(rbmc_strategy)}(mean, information.data, precision, Q_sqrt, linsolve_cache, rbmc_strategy)
end

length(d::GMRF) = length(d.mean)
mean(d::GMRF) = d.mean
precision_map(d::GMRF) = d.precision

function Base.show(io::IO, d::GMRF{T}) where {T}
    return print(io, "GMRF{$T}(n=$(length(d)), alg=$(typeof(d.linsolve_cache.alg)))")
end

function Base.show(io::IO, ::MIME"text/plain", d::GMRF{T}) where {T}
    println(io, "GMRF{$T} with $(length(d)) variables")
    println(io, "  Algorithm: $(typeof(d.linsolve_cache.alg))")
    μ = mean(d)
    if length(μ) <= 6
        println(io, "  Mean: $μ")
    else
        println(io, "  Mean: [$(μ[1]), $(μ[2]), $(μ[3]), ..., $(μ[end - 2]), $(μ[end - 1]), $(μ[end])]")
    end
    return if d.Q_sqrt !== nothing
        print(io, "  Q_sqrt: available")
    else
        print(io, "  Q_sqrt: not available")
    end
end

"""
    information_vector(d::GMRF)

Return the information vector (Q * μ) for the GMRF.
If stored, returns the cached value; otherwise computes it.
"""
function information_vector(d::GMRF)
    if d.information_vector !== nothing
        return d.information_vector
    else
        return precision_map(d) * mean(d)
    end
end

# Implement core GMRF operations using LinearSolve cache
function logdetcov(d::GMRF)
    return logdet_cov(d.linsolve_cache)
end

function _rand!(rng::AbstractRNG, d::GMRF, x::AbstractVector)
    return _rand_impl!(rng, d, x, supports_backward_solve(d.linsolve_cache.alg))
end

function _rand_impl!(rng::AbstractRNG, d::GMRF, x::AbstractVector, ::Val{true})
    # Use backward solve
    randn!(rng, x)
    x .= backward_solve(d.linsolve_cache, x)
    x .+= d.mean
    return x
end

function _rand_impl!(rng::AbstractRNG, d::GMRF, x::AbstractVector, ::Val{false})
    # Fallback to Q_sqrt approach
    if d.Q_sqrt === nothing
        throw(ArgumentError("Cannot sample from GMRF: algorithm $(typeof(d.linsolve_cache.alg)) doesn't support backward solve and Q_sqrt is nothing"))
    end
    # Sample z ~ N(0,I), compute w = √Q * z, solve Q * x = w
    z = randn(rng, size(d.Q_sqrt, 2))
    w = d.Q_sqrt * z
    # Update RHS and solve
    d.linsolve_cache.b .= w
    solve!(d.linsolve_cache)
    x .= d.linsolve_cache.u .+ d.mean
    return x
end

"""
    var(d::GMRF)

Marginal variances `diag(Q⁻¹)`, as a dense `Vector`.

How they are obtained depends on the GMRF's linear solver:

- Solvers that support selected inversion (`CHOLMODFactorization`,
  `CholeskyFactorization`, `LDLtFactorization`, `DiagonalFactorization`,
  `PardisoJL`, and the default solver whenever it resolves to one of these)
  give **exact** variances.
- Any other solver falls back to [`RBMCStrategy`](@ref), a **stochastic** Monte
  Carlo estimator. Repeated calls then return slightly different numbers, and
  finite-difference checks against them are meaningless.

Only the exact path is differentiable: differentiating `var` through a solver
without selected inversion throws rather than silently returning a zero
gradient. Pass a selinv-capable solver explicitly if you need gradients, e.g.
`GMRF(mean, precision, LinearSolve.CHOLMODFactorization())`.
"""
function var(d::GMRF)
    return _var_impl(d, supports_selinv(d.linsolve_cache.alg))
end

function _var_impl(d::GMRF, ::Val{true})
    # Use selected inversion. `selinv_diag` hands back a `SparseVector` whose
    # every entry is stored — marginal variances are structurally dense — and a
    # sparse result breaks `ForwardDiff.jacobian`, so densify.
    return Vector(selinv_diag(d.linsolve_cache))
end

function _var_impl(d::GMRF, ::Val{false})
    # Fallback to RBMC
    return var(d, d.rbmc_strategy)
end
