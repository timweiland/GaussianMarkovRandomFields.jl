using LinearAlgebra: Diagonal

"""
    _ADPrepCache

Mutable, eltype-keyed cache of `DI.prepare_gradient` / `DI.prepare_hessian`
results. A single `AutoDiffLikelihood` holds one of these so repeated calls
with the same *compute* eltype (`eltype(x)` widened by any AD-tagged scalars
the likelihood carries through `y`/`hyperparams`; see `_ad_compute_eltype`)
reuse the prep (the common case), while a new eltype — e.g. `Dual`s from an
outer AD pass arriving through `x`, `y`, or a hyperparameter — triggers a
one-time prep on first miss instead of failing.

`get!` on the underlying `Dict`s isn't safe under concurrent mutation, so
the cache holds a `ReentrantLock`. The prep itself can be expensive; we
don't try to avoid duplicated work under contention beyond the lock.

For AD backends with type-level perturbation tracking (e.g. ForwardDiff's
`Dual{Tag, V, N}`), the cache key carries the full tagged eltype. This is
structurally necessary — the prep's internal buffers bake the tagged
scalar type into their own value-type, so two distinct outer-AD passes
produce incompatible prep buffers. Stripping the tag from the key would
point at a prep the backend's safety checks would reject. Practical
consequence: each outer AD call site adds one cache entry. With a hoisted
outer function the tag is stable across calls and the cache stays at 1–2
entries; with a fresh closure per iteration the cache grows by one entry
per iteration. Hoist outer closures to top-level functions to avoid this.
"""
mutable struct _ADPrepCache
    n_latent::Int
    grad_preps::Dict{DataType, Any}
    hess_preps::Dict{DataType, Any}
    lock::ReentrantLock
end

_ADPrepCache(n_latent::Int) = _ADPrepCache(n_latent, Dict{DataType, Any}(), Dict{DataType, Any}(), ReentrantLock())

function _get_or_prepare_grad!(cache::_ADPrepCache, loglik_func, backend, ::Type{T}) where {T}
    return @lock cache.lock get!(cache.grad_preps, T) do
        DI.prepare_gradient(loglik_func, backend, zeros(T, cache.n_latent))
    end
end

function _get_or_prepare_hess!(cache::_ADPrepCache, loglik_func, backend, ::Type{T}) where {T}
    return @lock cache.lock get!(cache.hess_preps, T) do
        DI.prepare_hessian(loglik_func, backend, zeros(T, cache.n_latent))
    end
end

"""
    AutoDiffLikelihood{F, B, SB, PF, Y, HP} <: ObservationLikelihood

Automatic differentiation-based observation likelihood that wraps a user-provided
log-likelihood function.

The likelihood stores `y` (data) and `hyperparams` (a `NamedTuple` of
hyperparameter values) as separate fields rather than baking them into a
closure. At evaluation time the stored values are splatted as keyword
arguments to `loglik_func`, so the user's function signature
`(x; y, hyperparam_kwargs...) -> Real` is unchanged.

Storing hyperparameters explicitly (rather than capturing them in a
closure) is what makes nested-AD scenarios work cleanly: when a
hyperparameter carries AD partials from an outer pass, the AD-tagged-ness
is visible in `HP`'s type parameter, and AD-backend extensions can detect
it via dispatch and route `gaussian_approximation` through a primal-Newton
+ manual-θ-tangent flow without nesting AD inside the Newton iteration.

# Type Parameters
- `F`: Type of the log-likelihood function
- `B`: Type of the AD backend for gradients
- `SB`: Type of the AD backend for Hessians
- `PF`: Type of the pointwise log-likelihood function (`Union{Nothing, Function}`)
- `Y`: Type of the observation data
- `HP`: `NamedTuple` type of stored hyperparameters

# Fields
- `loglik_func::F`: User log-likelihood with signature `(x; y, hyperparam_kwargs...) -> Real`.
- `grad_backend::B`: AD backend for gradient computation.
- `hess_backend::SB`: AD backend for Hessian computation.
- `prep_cache::_ADPrepCache`: Eltype-keyed DI prep cache. Float64 entry populated eagerly.
- `pointwise_loglik_func::PF`: Optional pointwise log-likelihood, signature `(x; y, hyperparam_kwargs...) -> Vector{Real}`.
- `y::Y`: Stored observation data.
- `hyperparams::HP`: Stored hyperparameter values.
- `diagonal_hessian_safe::Bool`: When `true`, gates the per-element 1D
  second-derivative shortcut in `loghessian`. Only set this when each
  pointwise term `i` depends solely on `x[i]`.
"""
struct AutoDiffLikelihood{F, B, SB, PF, Y, HP <: NamedTuple} <: GaussianMarkovRandomFields.ObservationLikelihood
    loglik_func::F
    grad_backend::B
    hess_backend::SB
    prep_cache::_ADPrepCache
    pointwise_loglik_func::PF
    y::Y
    hyperparams::HP
    diagonal_hessian_safe::Bool
end

"""
    AutoDiffObservationModel{F, B, SB, H, PF} <: ObservationModel

Observation model factory for `AutoDiffLikelihood`. Stores the parent log-likelihood
function and AD backend choices; calling the model with data and hyperparameters
materializes a likelihood that holds those values explicitly.

# Type Parameters
- `F`: Type of the log-likelihood function
- `B`: Type of the AD backend for gradients
- `SB`: Type of the AD backend for Hessians
- `H`: Type of the hyperparameter-name tuple
- `PF`: Type of the pointwise log-likelihood function (`Union{Nothing, Function}`)

# Fields
- `loglik_func::F`: User log-likelihood with signature `(x; y, hyperparam_kwargs...) -> Real`.
- `n_latent::Int`: Number of latent field components.
- `grad_backend::B`: AD backend for gradients.
- `hess_backend::SB`: AD backend for Hessians.
- `hyperparams::H`: Tuple of hyperparameter names.
- `pointwise_loglik_func::PF`: Optional pointwise log-likelihood.
- `diagonal_hessian_safe::Bool`: When `true`, opts into the diagonal-Hessian
  shortcut in `loghessian`. Only valid when each pointwise term `i`
  depends solely on `x[i]`.

# Usage
```julia
function my_loglik(x; σ, y)
    return -0.5 * sum((y .- x).^2) / σ^2 - length(y) * log(σ)
end
obs_model = AutoDiffObservationModel(my_loglik; n_latent=2, hyperparams=(:σ,))
obs_lik  = obs_model([1.2, 1.8]; σ=0.5)   # materialize with data + hyperparams
loglik(x, obs_lik)
loggrad(x, obs_lik)
loghessian(x, obs_lik)
```
"""
struct AutoDiffObservationModel{F, B, SB, H, PF} <: GaussianMarkovRandomFields.ObservationModel
    loglik_func::F
    n_latent::Int
    grad_backend::B
    hess_backend::SB
    hyperparams::H
    pointwise_loglik_func::PF
    diagonal_hessian_safe::Bool
end

default_grad_backend() = DI.AutoForwardDiff()

"""
    AutoDiffObservationModel(loglik_func; n_latent, hyperparams=(), grad_backend, hessian_backend, pointwise_loglik_func=nothing, diagonal_hessian_safe=false)

Construct an `AutoDiffObservationModel`.

`loglik_func` should have signature `(x; y, hyperparam_kwargs...) -> Real`.
`hyperparams` is a tuple of hyperparameter names (`Symbol`s) the model expects.

`grad_backend` defaults to `AutoForwardDiff()`. For high-dimensional latent fields, a
reverse-mode backend such as `AutoMooncake()` or `AutoEnzyme()` is faster.

## Differentiating through `y` or the hyperparameters

`loggrad`/`loghessian` compose with an outer AD pass even when a `Dual` enters through `x`,
the `y` payload, or a hyperparameter — the AD operator is prepared at the resulting compute
eltype. The AD-carrying value must reach the likelihood as a `Number` or array of `Number`s;
`Dual`s buried inside an opaque `y` (a `Tuple`/`NamedTuple`/struct) are not detected. A
sparse Hessian backend detects its sparsity pattern once, on the primal values, when the
likelihood is built, so the pattern does not depend on the outer pass.

Hyperparameter gradients through `gaussian_approximation` need forward mode (ForwardDiff)
or finite differences. Reverse-mode backends are refused there with an error, because the
posterior precision contains this likelihood's Hessian, which is itself computed by AD.

## `diagonal_hessian_safe`

When both `pointwise_loglik_func` is provided AND `diagonal_hessian_safe = true`,
`loghessian` returns a `Diagonal` via per-element 1D second derivatives.
Only valid when the linear predictor of observation `i` is literally `x[i]`;
models like `y[i] ~ Family(Aᵢᵀ x)` must keep the default `false`.
"""
function AutoDiffObservationModel(loglik_func; n_latent, hyperparams = (), grad_backend = default_grad_backend(), hessian_backend = default_hessian_backend(grad_backend), pointwise_loglik_func = nothing, diagonal_hessian_safe::Bool = false)
    if hessian_backend === nothing
        hessian_backend = grad_backend
        @warn "Hessian backend has type $(typeof(hessian_backend)) which may produce dense Hessians!!"
    end
    return AutoDiffObservationModel(loglik_func, n_latent, grad_backend, hessian_backend, hyperparams, pointwise_loglik_func, diagonal_hessian_safe)
end

"""
    AutoDiffLikelihood(loglik_func; n_latent, y, hyperparams, grad_backend, hessian_backend, pointwise_loglik_func, diagonal_hessian_safe)
    AutoDiffLikelihood(closure;     n_latent, grad_backend, hessian_backend, pointwise_loglik_func, diagonal_hessian_safe)

Direct construction of an `AutoDiffLikelihood`.

Two forms:

1. **Explicit `y` + `hyperparams`** (preferred): pass the parent `loglik_func`
   together with `y` and a `hyperparams::NamedTuple`. The likelihood stores them
   as separate fields, which lets the AD layer detect Dual-valued
   hyperparameters at the type level.

2. **Bare closure** (legacy): pass a function of `x` only, with no
   `y`/`hyperparams` arguments. Stored with empty `y` and empty `hyperparams`.
   Convenient for one-off uses but loses the nested-AD-friendly dispatch
   route — prefer form (1) when differentiating through a hyperparameter.

`diagonal_hessian_safe` (default `false`) is independent of
`pointwise_loglik_func`. See `AutoDiffObservationModel` for the contract.
"""
function AutoDiffLikelihood(
        loglik_func;
        n_latent,
        y = nothing,
        hyperparams::NamedTuple = NamedTuple(),
        grad_backend = default_grad_backend(),
        hessian_backend = default_hessian_backend(grad_backend),
        pointwise_loglik_func = nothing,
        diagonal_hessian_safe::Bool = false,
    )
    # Resolving the Hessian backend (with its warnings and sparsity detection) and the
    # eager preparation below are setup, not part of the computation: hide them from AD so
    # that an outer reverse-mode pass building the likelihood does not try to differentiate
    # them. (The Mooncake extension marks both helpers as having zero derivative.)
    hessian_backend = ChainRulesCore.ignore_derivatives() do
        _resolve_hessian_backend(
            hessian_backend, grad_backend, loglik_func, n_latent, y, hyperparams,
            pointwise_loglik_func, diagonal_hessian_safe,
        )
    end
    obs_lik = AutoDiffLikelihood(
        loglik_func, grad_backend, hessian_backend, _ADPrepCache(n_latent),
        pointwise_loglik_func, y, hyperparams, diagonal_hessian_safe
    )
    ChainRulesCore.ignore_derivatives(() -> _prepare_autodiff_likelihood!(obs_lik))
    return obs_lik
end

# Reverse-mode AD through `gaussian_approximation` differentiates `loghessian`, which for an
# `AutoDiffLikelihood` is itself computed by AD: reverse mode would have to differentiate the
# Hessian machinery (preparation, colouring, decompression). The `gaussian_approximation`
# rules check this and raise `_reverse_mode_ad_hessian_error` instead of failing deep in AD
# internals.
_has_ad_hessian(::ObservationLikelihood) = false
_has_ad_hessian(::AutoDiffLikelihood) = true
_has_ad_hessian(lik::CompositeLikelihood) = any(_has_ad_hessian, lik.components)
_has_ad_hessian(lik::LinearlyTransformedLikelihood) = _has_ad_hessian(lik.base_likelihood)

function _reverse_mode_ad_hessian_error()
    throw(
        ArgumentError(
            "Reverse-mode automatic differentiation through `gaussian_approximation` is not " *
                "supported for AutoDiff observation likelihoods. The posterior precision contains " *
                "the likelihood's Hessian, which is itself computed by automatic differentiation, " *
                "and reverse-mode backends cannot differentiate through that computation.\n" *
                "Use forward-mode AD (ForwardDiff) for the hyperparameters instead, which is exact " *
                "and efficient for a handful of hyperparameters, or finite differences."
        )
    )
end

# The Hessian backend an AutoDiffLikelihood actually uses: the gradient backend when none
# is given (with a warning), and a sparse backend's pattern fixed on the primal values.
function _resolve_hessian_backend(
        hessian_backend, grad_backend, loglik_func, n_latent, y, hyperparams,
        pointwise_loglik_func, diagonal_hessian_safe,
    )
    if hessian_backend === nothing
        hessian_backend = grad_backend
        @warn "Hessian backend has type $(typeof(hessian_backend)) which may produce dense Hessians!!"
    end
    if pointwise_loglik_func !== nothing && !diagonal_hessian_safe
        @info "AutoDiffLikelihood: `pointwise_loglik_func` provided without `diagonal_hessian_safe=true`. " *
            "`loghessian` will compute the full Hessian via `DI.hessian`. Set `diagonal_hessian_safe=true` only " *
            "if every pointwise term `i` depends solely on `x[i]` (e.g. `y[i] ~ Family(x[i])`)." maxlog = 1
    end
    return _fixed_pattern_hessian_backend(hessian_backend, loglik_func, n_latent, y, hyperparams)
end

# Eagerly populate the Float64 prep entry. Construction and runtime calls both go through
# `_build_call(obs_lik)` so the prep is keyed on the same callable type as future
# evaluations — DI's PreparationMismatchError check on closure identity is satisfied.
function _prepare_autodiff_likelihood!(obs_lik::AutoDiffLikelihood)
    f = _build_call(obs_lik)
    _get_or_prepare_grad!(obs_lik.prep_cache, f, obs_lik.grad_backend, Float64)
    _get_or_prepare_hess!(obs_lik.prep_cache, f, obs_lik.hess_backend, Float64)
    return nothing
end

"""
    _fixed_pattern_hessian_backend(backend, loglik_func, n_latent, y, hyperparams)

Replace a sparse Hessian backend whose sparsity detector traces the log-likelihood by one
with the detected pattern fixed. The detector cannot trace a function whose captured data
or hyperparameters carry AD partials from an outer pass, but the pattern only depends on
the structure of the log-likelihood. So it is detected once here, on the primal values,
and every later preparation, at any eltype, reuses it. Dense backends and backends with an
already known pattern are returned unchanged.
"""
function _fixed_pattern_hessian_backend(backend, loglik_func, n_latent, y, hyperparams)
    backend isa DI.ADTypes.AutoSparse || return backend
    detector = DI.ADTypes.sparsity_detector(backend)
    detector isa DI.ADTypes.KnownHessianSparsityDetector && return backend
    y_primal = _strip_ad_partials(y)
    hp_primal = _strip_ad_partials_hyperparams(hyperparams)
    f = (y === nothing && isempty(hyperparams)) ? loglik_func :
        x -> loglik_func(x; y = y_primal, hp_primal...)
    pattern = DI.ADTypes.hessian_sparsity(f, zeros(n_latent), detector)
    return DI.ADTypes.AutoSparse(
        DI.ADTypes.dense_ad(backend);
        sparsity_detector = DI.ADTypes.KnownHessianSparsityDetector(pattern),
        coloring_algorithm = DI.ADTypes.coloring_algorithm(backend),
    )
end

"""
    _strip_ad_partials_hyperparams(hp::NamedTuple) -> NamedTuple

Strip any AD-partial-carrying values from a hyperparameter `NamedTuple`,
returning the primal-valued counterpart. No-op for non-AD entries. Used at
construction time to size the Float64 prep cache correctly even when the
caller already has AD-tagged hyperparams in scope.
"""
_strip_ad_partials_hyperparams(hp::NamedTuple) = NamedTuple{keys(hp)}(map(_strip_ad_partials, values(hp)))
_strip_ad_partials(x) = x

# Detection of AD-partial sensitivity in stored hyperparams. The actual
# recognition methods live in AD-backend extensions (currently the
# ForwardDiff ext, which extends `_carries_ad_partials` for `Dual`
# scalars and arrays). Main src just provides the default (no-AD)
# fallback so this works without any AD backend loaded.
"""
    _hp_carries_ad_partials(hp::NamedTuple) -> Bool

True if any element of `hp` carries AD partial information (e.g. a
`ForwardDiff.Dual`). AD-backend extensions override `_carries_ad_partials`
for the relevant scalar/array types; the default returns `false` so the
main src doesn't need to know about any specific AD backend.
"""
_hp_carries_ad_partials(hp::NamedTuple) = any(_carries_ad_partials, values(hp))
_carries_ad_partials(::Any) = false

function (obs_model::AutoDiffObservationModel)(y; kwargs...)
    hyperparams = NamedTuple(kwargs)
    return AutoDiffLikelihood(
        obs_model.loglik_func;
        n_latent = obs_model.n_latent,
        y = y,
        hyperparams = hyperparams,
        grad_backend = obs_model.grad_backend,
        hessian_backend = obs_model.hess_backend,
        pointwise_loglik_func = obs_model.pointwise_loglik_func,
        diagonal_hessian_safe = obs_model.diagonal_hessian_safe,
    )
end

# =======================================================================================
# OBSERVATION MODEL INTERFACE IMPLEMENTATION
# =======================================================================================
latent_dimension(obs_model::AutoDiffObservationModel, y::AbstractVector) = obs_model.n_latent
hyperparameters(obs_model::AutoDiffObservationModel) = obs_model.hyperparams

# =======================================================================================
# CORE LIKELIHOOD EVALUATION METHODS
# =======================================================================================

"""
    _build_call(obs_lik) -> Function

Materialize a call closure `x -> loglik_func(x; y, hyperparams...)` from the
stored fields. Re-built each evaluation; the closure type changes with the
hyperparam eltype, which is what the prep cache keys on.

Bare-closure-form likelihoods (constructed without `y`/`hyperparams`)
short-circuit to the stored `loglik_func` directly.

Note: each `_build_call` call returns a fresh closure *object*, but two
closures produced from the same `obs_lik` share a generated closure
*type* (Julia gives one type per closure expression at the same source
location, parameterised by the captures' types). DI's PreparationMismatch
check is type-based, so reusing a prep prepared with an earlier
`_build_call(obs_lik)` against a later one is safe under current Julia
semantics. If Julia ever changes closure-type generation to depend on
captured-value identity rather than just captured-type, this assumption
needs revisiting.
"""
function _build_call(obs_lik::AutoDiffLikelihood)
    if obs_lik.y === nothing && isempty(obs_lik.hyperparams)
        return obs_lik.loglik_func
    end
    return x -> obs_lik.loglik_func(x; y = obs_lik.y, obs_lik.hyperparams...)
end

function _build_pointwise_call(obs_lik::AutoDiffLikelihood)
    obs_lik.pointwise_loglik_func === nothing && return nothing
    if obs_lik.y === nothing && isempty(obs_lik.hyperparams)
        return obs_lik.pointwise_loglik_func
    end
    return x -> obs_lik.pointwise_loglik_func(x; y = obs_lik.y, obs_lik.hyperparams...)
end

"""
    loglik(x, obs_lik::AutoDiffLikelihood) -> Real

Evaluate the stored log-likelihood at latent field `x`.
"""
function loglik(x, obs_lik::AutoDiffLikelihood)
    return _build_call(obs_lik)(x)
end

# Element type at which to prepare (and run) the gradient/Hessian operator. The DI prep's
# result buffers are sized from the *input* eltype, but the output also depends on any
# AD-tagged scalars the likelihood carries through its `y` payload or `hyperparams`. Under
# an outer AD pass those arrive as `Dual`s while `x` stays primal, so we widen `eltype(x)`
# by their value eltypes; preparing (and calling) at this type gives buffers that can hold
# the result. On the common primal path this is just `eltype(x)`, so nothing changes.
function _ad_compute_eltype(x, obs_lik::AutoDiffLikelihood)
    S = promote_type(
        eltype(x), _value_eltype(obs_lik.y), map(_value_eltype, values(obs_lik.hyperparams))...,
    )
    # Widening can land on a non-concrete type (an abstractly-typed numeric payload, e.g.
    # `y::Vector{Real}`); we can't `zeros(S, …)` then. Fall back to `eltype(x)` — the right
    # compute type whenever such a payload actually holds primals (the common case).
    return isconcretetype(S) ? S : eltype(x)
end

# Value (scalar) eltype contributed by a stored payload/hyperparameter. `Union{}` is the
# identity of `promote_type`, so `nothing` and non-numeric payloads (incl. arrays whose
# eltype isn't a `Number`, like `Vector{Any}`) don't widen. AD data must reach the
# likelihood as a `Number` or array of `Number`s through `x`, `y`, or a `hyperparams` value
# to be seen here. `Dual`s hidden inside an opaque `y` (a `Tuple`/`NamedTuple`/struct, or an
# abstractly-typed array) are NOT detected — the prep stays primal-typed and an outer AD
# pass through such a `y` would still hit the issue-#142 buffer mismatch.
_value_eltype(::Nothing) = Union{}
_value_eltype(v::Number) = typeof(v)
_value_eltype(v::AbstractArray{<:Number}) = eltype(v)
_value_eltype(::Any) = Union{}

# Promote `x` to element type `S` for the AD call. Identity (no allocation) on the common
# primal path, where `x` already has eltype `S`; otherwise widen (e.g. a primal `x` lifted
# to `Dual` so it matches an outer pass that entered through `y`/a hyperparameter).
_as_eltype(::Type{S}, x::AbstractArray{S}) where {S} = x
_as_eltype(::Type{S}, x::AbstractArray) where {S} = convert.(S, x)

function loggrad(x, obs_lik::AutoDiffLikelihood)
    f = _build_call(obs_lik)
    S = _ad_compute_eltype(x, obs_lik)
    prep = _get_or_prepare_grad!(obs_lik.prep_cache, f, obs_lik.grad_backend, S)
    return DI.gradient(f, prep, obs_lik.grad_backend, _as_eltype(S, x))
end

function loghessian(x, obs_lik::AutoDiffLikelihood)
    if obs_lik.diagonal_hessian_safe && obs_lik.pointwise_loglik_func !== nothing
        return _diagonal_hessian_via_pointwise(x, obs_lik)
    end
    f = _build_call(obs_lik)
    S = _ad_compute_eltype(x, obs_lik)
    prep = _get_or_prepare_hess!(obs_lik.prep_cache, f, obs_lik.hess_backend, S)
    return DI.hessian(f, prep, obs_lik.hess_backend, _as_eltype(S, x))
end

# Pointwise structured-Hessian fast path. Gated on the user's
# `diagonal_hessian_safe` assertion: only valid when each pointwise term
# `i` depends solely on `x[i]`, so
#
#   loglik(x) = sum_i pointwise[i](x_i; y_i, θ)
#
# and the Hessian is diagonal with `H[i,i] = ∂²pointwise[i]/∂x_i²`. Each
# entry is a 1D second derivative — the cleanest case for nested AD —
# so this path also doubles as the friction-free route for outer-AD
# callers (no DI nested-Dual prep machinery to navigate).
function _diagonal_hessian_via_pointwise(x, obs_lik::AutoDiffLikelihood)
    pf = _build_pointwise_call(obs_lik)
    n = length(x)
    backend = obs_lik.hess_backend
    diag_vals = map(1:n) do i
        # Closure that returns the i-th pointwise contribution as a function
        # of x[i] alone. `pf(x_perturbed)` computes the full vector, but only
        # the i-th entry depends on the perturbed x[i] — others are wasted
        # but correct. (Acceptable cost given this only runs when the dense
        # DI.hessian path would be worse, e.g. nested-AD scenarios.)
        # The comprehension promotes eltype to whatever `xi` is, so this
        # works under outer AD that injects Dual scalars into the closure.
        f_i = function (xi)
            x_perturbed = [j == i ? xi : x[j] for j in 1:n]
            return pf(x_perturbed)[i]
        end
        DI.second_derivative(f_i, backend, x[i])
    end
    return Diagonal(diag_vals)
end

# =======================================================================================
# AUTODIFF INTERFACE IMPLEMENTATION
# =======================================================================================
autodiff_gradient_backend(obs_lik::AutoDiffLikelihood) = obs_lik.grad_backend
autodiff_hessian_backend(obs_lik::AutoDiffLikelihood) = obs_lik.hess_backend
autodiff_gradient_prep(obs_lik::AutoDiffLikelihood) = obs_lik.prep_cache.grad_preps[Float64]
autodiff_hessian_prep(obs_lik::AutoDiffLikelihood) = obs_lik.prep_cache.hess_preps[Float64]

# =======================================================================================
# POINTWISE LOG-LIKELIHOOD IMPLEMENTATION
# =======================================================================================

function _pointwise_loglik(::ConditionallyIndependent, x, obs_lik::AutoDiffLikelihood)
    if obs_lik.pointwise_loglik_func === nothing
        throw(
            ArgumentError(
                "pointwise_loglik not available for this AutoDiffLikelihood.\n"
                    * "To enable pointwise log-likelihood computation, provide the `pointwise_loglik_func` keyword argument\n"
                    * "when constructing AutoDiffObservationModel:\n\n"
                    * "    obs_model = AutoDiffObservationModel(loglik_func;\n"
                    * "                                          n_latent=...,\n"
                    * "                                          pointwise_loglik_func=my_pointwise_func)\n\n"
                    * "The pointwise function should have signature `(x; y, hyperparam_kwargs...) -> Vector{Real}` where\n"
                    * "result[i] = log p(yᵢ | xᵢ) and sum(result) ≈ loglik_func(x; y, hyperparam_kwargs...)."
            )
        )
    end
    return _build_pointwise_call(obs_lik)(x)
end

function _pointwise_loglik!(::ConditionallyIndependent, result, x, obs_lik::AutoDiffLikelihood)
    per_obs = _pointwise_loglik(ConditionallyIndependent(), x, obs_lik)
    copyto!(result, per_obs)
    return result
end

# =======================================================================================
# PRETTY PRINTING
# =======================================================================================

function Base.show(io::IO, obs_model::AutoDiffObservationModel)
    func_name = string(obs_model.loglik_func)
    if occursin("var\"", func_name) || occursin("#", func_name)
        func_name = "user function"
    end
    hyperparams_str = isempty(obs_model.hyperparams) ? "none" : join(obs_model.hyperparams, ", ")
    print(io, "AutoDiffObservationModel(")
    print(io, func_name)
    print(io, "; n_latent=", obs_model.n_latent)
    print(io, ", hyperparams=(", hyperparams_str, ")")
    print(io, ", grad_backend=", Base.typename(typeof(obs_model.grad_backend)).wrapper)
    print(io, ", hess_backend=", Base.typename(typeof(obs_model.hess_backend)).wrapper)
    return print(io, ")")
end

function Base.show(io::IO, obs_lik::AutoDiffLikelihood)
    func_name = string(obs_lik.loglik_func)
    if occursin("var\"", func_name) || occursin("#", func_name)
        func_name = "user function"
    end
    print(io, "AutoDiffLikelihood(")
    print(io, func_name)
    if !isempty(obs_lik.hyperparams)
        print(io, "; hyperparams=(", join(keys(obs_lik.hyperparams), ", "), ")")
    end
    print(io, ", grad_backend=", Base.typename(typeof(obs_lik.grad_backend)).wrapper)
    print(io, ", hess_backend=", Base.typename(typeof(obs_lik.hess_backend)).wrapper)
    return print(io, ")")
end
