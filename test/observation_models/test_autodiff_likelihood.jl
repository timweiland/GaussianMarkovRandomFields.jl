using Test
using GaussianMarkovRandomFields
import DifferentiationInterface as DI
using ForwardDiff, FiniteDiff, Zygote
using SparseConnectivityTracer, SparseMatrixColorings
using LinearAlgebra, SparseArrays, Random

@testset "AutoDiff Likelihood System" begin

    @testset "Backend fallback and warnings" begin
        # Test hessian backend fallback with warning
        loglik_func = x -> -0.5 * sum(x .^ 2)

        # This should trigger the warning path for AutoDiffObservationModel
        obs_model = AutoDiffObservationModel(
            loglik_func;
            n_latent = 2,
            hessian_backend = nothing
        )
        @test obs_model.hess_backend isa DI.AbstractADType

        # This should trigger the warning path for AutoDiffLikelihood
        likelihood = AutoDiffLikelihood(
            loglik_func;
            n_latent = 2,
            hessian_backend = nothing
        )
        @test likelihood.hess_backend isa DI.AbstractADType
    end

    @testset "Observation model interface" begin
        function test_loglik(x; σ = 1.0, y = [1.0, 2.0])
            return -0.5 * sum((x .- y) .^ 2) / σ^2
        end

        # Use Zygote explicitly to avoid Enzyme closure issues
        obs_model = AutoDiffObservationModel(
            test_loglik;
            n_latent = 2,
            hyperparams = (:σ, :y),
            grad_backend = DI.AutoZygote(),
            hessian_backend = DI.AutoZygote()
        )

        # Test interface methods
        @test latent_dimension(obs_model, [1.0]) == 2
        @test hyperparameters(obs_model) == (:σ, :y)

        # Test materialization with hyperparameters - pass y as positional arg
        y_data = [1.1, 1.9]
        likelihood = obs_model(y_data; σ = 0.5)

        x = [1.0, 2.0]
        ll = loglik(x, likelihood)
        grad = loggrad(x, likelihood)
        hess = loghessian(x, likelihood)

        @test ll isa Float64
        @test length(grad) == 2
        @test size(hess) == (2, 2)

        # Verify correctness
        grad_expected = -(x .- y_data) / 0.25
        @test grad ≈ grad_expected
    end

    @testset "AutoDiff interface methods" begin
        likelihood = AutoDiffLikelihood(x -> sum(x .^ 2); n_latent = 2)

        @test GaussianMarkovRandomFields.autodiff_gradient_backend(likelihood) isa DI.AbstractADType
        @test GaussianMarkovRandomFields.autodiff_hessian_backend(likelihood) isa DI.AbstractADType
        @test GaussianMarkovRandomFields.autodiff_gradient_prep(likelihood) !== nothing
        @test GaussianMarkovRandomFields.autodiff_hessian_prep(likelihood) !== nothing
    end

    @testset "Direct construction paths" begin
        # Test AutoDiffObservationModel with default backends
        simple_model = AutoDiffObservationModel(x -> sum(x .^ 2); n_latent = 3)
        @test simple_model.n_latent == 3
        @test simple_model.hyperparams == ()

        # Test direct AutoDiffLikelihood construction
        simple_lik = AutoDiffLikelihood(x -> sum(x .^ 2); n_latent = 3)
        @test simple_lik isa AutoDiffLikelihood

        x = [1.0, 2.0, 3.0]
        @test loglik(x, simple_lik) == sum(x .^ 2)
    end

    @testset "Nested AD through loggrad/loghessian (issue #85)" begin
        # The DI prep cache used to be a single Float64 prep; nested-AD
        # callers (e.g. ForwardDiff over loghessian) hit a
        # PreparationMismatchError. The cache is now eltype-keyed.
        # Pin the inner backends to ForwardDiff so the outer ForwardDiff
        # nests cleanly; default-picked Enzyme can't return Dual values.
        loglik_func = x -> -sum(exp.(x) .- 2 .* x)
        obs_lik = AutoDiffLikelihood(
            loglik_func;
            n_latent = 5,
            grad_backend = DI.AutoForwardDiff(),
            hessian_backend = DI.AutoForwardDiff(),
        )
        x0 = ones(5)
        v = [1.0, 0.0, 0.0, 0.0, 0.0]

        # d/dt sum(loghessian(x0 + t*v)) at t=0 equals -exp(x0[1]) for diagonal H.
        val_h = ForwardDiff.derivative(t -> sum(loghessian(x0 .+ t .* v, obs_lik)), 0.0)
        @test val_h ≈ -exp(x0[1])

        # d/dt sum(loggrad(x0 + t*v)) at t=0 equals -exp(x0[1]).
        val_g = ForwardDiff.derivative(t -> sum(loggrad(x0 .+ t .* v, obs_lik)), 0.0)
        @test val_g ≈ -exp(x0[1])

        # Repeat use exercises the cached Dual prep.
        @test ForwardDiff.derivative(t -> sum(loghessian(x0 .+ t .* v, obs_lik)), 0.0) ≈ val_h

        # Float64 path still produces correct results after the Dual prep is cached.
        @test loggrad(x0, obs_lik) ≈ -(exp.(x0) .- 2)
    end

    @testset "Nested AD through the y payload (issue #142)" begin
        # The prep cache keyed only on `eltype(x)`, so an outer AD pass entering through
        # the `y` payload (with `x` left primal) reused the Float64-typed result buffers,
        # which can't hold the resulting Duals. The key is now the *compute* eltype, which
        # also accounts for AD data carried via `y`/hyperparams. The fix is backend-agnostic
        # (it concerns the prep's buffer eltype), so it covers a dense `AutoForwardDiff`
        # Hessian and a fixed-pattern `AutoSparse(…; KnownHessianSparsityDetector)` equally.
        #
        # We test the dense backend here (self-contained, no sparse-AD extension needed).
        # Note: the *default* sparse Hessian backend uses a `TracerSparsityDetector`, which
        # cannot trace a captured `Dual` y at all (a `Dual`×`Tracer` method ambiguity at
        # sparsity-detection time — a separate limitation, of the same class as the NLSQ
        # residual-curvature detection workaround); that is outside this buffer-eltype fix.
        # Inner backend pinned to ForwardDiff so the outer ForwardDiff nests cleanly.
        x = [0.3, -0.2, 0.5]
        y0 = [1.0, 2.0, -1.0]
        # H = Diagonal(-1 .- 0.6 .* y .* x), g = (y .- x) .- 0.3 .* y .* x .^ 2, with y = c .* y0.
        loglik_func = (x; y) -> -0.5 * sum((y .- x) .^ 2) - 0.1 * sum(y .* x .^ 3)
        ∂H = -0.6 * sum(y0 .* x)                  # d/dc sum(loghessian) at c = 1
        ∂G = sum(y0) - 0.3 * sum(y0 .* x .^ 2)    # d/dc sum(loggrad) at c = 1
        model = AutoDiffObservationModel(
            loglik_func; n_latent = 3,
            grad_backend = DI.AutoForwardDiff(), hessian_backend = DI.AutoForwardDiff(),
        )

        @test ForwardDiff.derivative(c -> sum(loghessian(x, model(c .* y0))), 1.0) ≈ ∂H
        @test ForwardDiff.derivative(c -> sum(loggrad(x, model(c .* y0))), 1.0) ≈ ∂G

        # Primal path is unaffected (still Float64, correct values).
        @test eltype(loghessian(x, model(y0))) == Float64
        @test eltype(loggrad(x, model(y0))) == Float64
        @test sum(loghessian(x, model(y0))) ≈ -3 - 0.6 * sum(y0 .* x)
    end

    @testset "Abstractly-typed y payload stays concrete" begin
        # The compute-eltype widening must not produce a non-concrete eltype: an
        # abstractly-typed numeric payload (e.g. Vector{Any}/Vector{Real}) holding primals
        # must fall back to eltype(x), not attempt `zeros(Any, …)` (issue #142 follow-up).
        x = [0.1, 0.2, 0.3]
        loglik_func = (x; y) -> -0.5 * sum((y .- x) .^ 2)   # ∇ = y .- x
        @testset "eltype $(eltype(yp)) payload" for yp in (Any[1.0, 2.0, 3.0], Real[1.0, 2.0, 3.0])
            model = AutoDiffObservationModel(
                loglik_func; n_latent = 3,
                grad_backend = DI.AutoForwardDiff(), hessian_backend = DI.AutoForwardDiff(),
            )
            lik = model(yp)
            @test eltype(loggrad(x, lik)) == Float64
            @test eltype(loghessian(x, lik)) == Float64
            @test loggrad(x, lik) ≈ Float64.(yp) .- x
        end
    end

    @testset "Pointwise Hessian fast path returns Diagonal" begin
        # With both `pointwise_loglik_func` set and `diagonal_hessian_safe = true`,
        # loghessian returns a `Diagonal` via per-element 1D second derivatives.
        using LinearAlgebra: Diagonal

        function loglik_sum(x; y, σ)
            return -0.5 * sum((y .- x) .^ 2) / σ^2
        end
        function loglik_pointwise(x; y, σ)
            return -0.5 .* ((y .- x) .^ 2) ./ σ^2
        end

        obs_model = AutoDiffObservationModel(
            loglik_sum;
            n_latent = 4,
            hyperparams = (:σ,),
            grad_backend = DI.AutoForwardDiff(),
            hessian_backend = DI.AutoForwardDiff(),
            pointwise_loglik_func = loglik_pointwise,
            diagonal_hessian_safe = true,
        )

        y_data = [1.0, 2.0, 3.0, 4.0]
        x = [1.1, 1.9, 3.2, 3.8]
        obs_lik = obs_model(y_data; σ = 0.5)

        H = loghessian(x, obs_lik)
        @test H isa Diagonal
        # H[i,i] = -1/σ² for this Gaussian likelihood
        @test all(diag(H) .≈ -1 / 0.5^2)

        # Nested ForwardDiff over the pointwise loghessian path — should
        # work cleanly because 1D second derivatives don't trip DI's
        # nested-Dual buffer machinery.
        v = [1.0, 0.0, 0.0, 0.0]
        val = ForwardDiff.derivative(t -> sum(loghessian(x .+ t .* v, obs_lik)), 0.0)
        @test val ≈ 0.0  # H is constant in x for the Gaussian case
    end

    @testset "Diagonal-Hessian shortcut is opt-in (issue #102)" begin
        # `y[i] ~ Normal(Aᵢᵀ x, σ)`: pointwise term `i` mixes latent components,
        # so the Hessian is `-A'A/σ²`, not diagonal.
        using LinearAlgebra: Diagonal

        A = [
            1.0 0.5;
            0.5 1.0;
            0.7 0.3;
        ]

        function lp_loglik(x; y, σ, A)
            r = y .- A * x
            return -0.5 * sum(r .^ 2) / σ^2
        end
        function lp_pointwise(x; y, σ, A)
            r = y .- A * x
            return -0.5 .* (r .^ 2) ./ σ^2
        end

        obs_model_unsafe = AutoDiffObservationModel(
            lp_loglik;
            n_latent = 2,
            hyperparams = (:σ, :A),
            grad_backend = DI.AutoForwardDiff(),
            hessian_backend = DI.AutoForwardDiff(),
            pointwise_loglik_func = lp_pointwise,
        )

        y_data = [1.0, 2.0, 1.5]
        σ = 0.5
        x = [0.7, 1.1]
        obs_lik_unsafe = obs_model_unsafe(y_data; σ = σ, A = A)

        H_full = loghessian(x, obs_lik_unsafe)
        H_expected = -A' * A / σ^2

        @test !(H_full isa Diagonal)
        @test H_full ≈ H_expected
        @test abs(H_full[1, 2]) > 1.0e-3
        @test H_full[1, 1] ≈ -sum(A[:, 1] .^ 2) / σ^2

        obs_model_optedin = AutoDiffObservationModel(
            lp_loglik;
            n_latent = 2,
            hyperparams = (:σ, :A),
            grad_backend = DI.AutoForwardDiff(),
            hessian_backend = DI.AutoForwardDiff(),
            pointwise_loglik_func = lp_pointwise,
            diagonal_hessian_safe = true,
        )
        obs_lik_optedin = obs_model_optedin(y_data; σ = σ, A = A)
        @test loghessian(x, obs_lik_optedin) isa Diagonal
    end
end

@testset "AutoDiff observation model show" begin
    show_loglik(x; σ = 1.0, y = [1.0, 2.0]) = -sum(abs2, x[1:2] .- y) / (2σ^2)
    model = AutoDiffObservationModel(show_loglik; n_latent = 3, hyperparams = (:σ, :y))
    @test startswith(sprint(show, model), "AutoDiffObservationModel(")
    @test occursin("n_latent=3", sprint(show, model))
    @test startswith(sprint(show, model([1.0, 2.0]; σ = 1.0)), "AutoDiffLikelihood(")
end

@testset "Default AD backend" begin
    f(x; σ = 1.0) = -sum(abs2, x) / (2σ^2)
    @test AutoDiffObservationModel(f; n_latent = 2, hyperparams = (:σ,)).grad_backend isa DI.AutoForwardDiff
    @test AutoDiffLatentPrior(f; n = 2, hyperparams = (:σ,)).grad_backend isa DI.AutoForwardDiff
end

@testset "Hyperparameter gradients through gaussian_approximation" begin
    # A 2D grid Laplacian, so the posterior precision has Cholesky fill-in.
    m = 4
    n = m^2
    D = spdiagm(-1 => -ones(m - 1), 0 => 2 * ones(m), 1 => -ones(m - 1))
    L = kron(D, sparse(I, m, m)) + kron(sparse(I, m, m), D)
    Q(τ) = sparse(τ * (L + I))
    Random.seed!(3)
    y = rand(0:6, n)
    # Poisson counts with an exposure scale `s`, written by hand so that the Hessian of
    # the log-likelihood is computed by AD with the default sparse backend.
    poisson_loglik(x; y, s) = sum(y .* (x .+ log(s)) .- s .* exp.(x))
    model = AutoDiffObservationModel(poisson_loglik; n_latent = n, hyperparams = (:s,))
    # The same likelihood with one exposure per observation: a vector-valued hyperparameter.
    poisson_loglik_vec(x; y, s) = sum(y .* (x .+ log.(s)) .- s .* exp.(x))
    model_vec = AutoDiffObservationModel(poisson_loglik_vec; n_latent = n, hyperparams = (:s,))

    function laplace(prior, lik)
        post = gaussian_approximation(prior, lik)
        x = mean(post)
        return logpdf(prior, x) + loglik(x, lik) - logpdf(post, x)
    end

    @testset "sparsity pattern is detected once, on primal values" begin
        lik = model(y; s = ForwardDiff.Dual(0.8, 1.0))
        @test lik.hess_backend isa DI.ADTypes.AutoSparse
        @test DI.ADTypes.sparsity_detector(lik.hess_backend) isa DI.ADTypes.KnownHessianSparsityDetector
    end

    @testset "a known sparsity pattern is kept as given" begin
        known = DI.AutoSparse(
            DI.AutoForwardDiff();
            sparsity_detector = DI.ADTypes.KnownHessianSparsityDetector(sparse(Diagonal(trues(n)))),
            coloring_algorithm = GreedyColoringAlgorithm(),
        )
        model_known = AutoDiffObservationModel(poisson_loglik; n_latent = n, hyperparams = (:s,), hessian_backend = known)
        @test model_known(y; s = 0.8).hess_backend === known
    end

    ws = GMRFWorkspace(Q(1.3))
    cases = [
        ("GMRF prior, prior precision", t -> laplace(GMRF(zeros(n), Q(exp(t[1]))), model(y; s = 0.8)), [0.3]),
        ("GMRF prior, likelihood hyperparameter", t -> laplace(GMRF(zeros(n), Q(1.3)), model(y; s = exp(t[1]))), [0.3]),
        ("GMRF prior, both", t -> laplace(GMRF(zeros(n), Q(exp(t[1]))), model(y; s = exp(t[2]))), [0.3, -0.2]),
        (
            "GMRF prior, vector-valued likelihood hyperparameter",
            t -> laplace(GMRF(zeros(n), Q(1.3)), model_vec(y; s = exp(t[1]) .* ones(n))),
            [0.3],
        ),
        (
            "ConstrainedGMRF prior, likelihood hyperparameter",
            t -> laplace(ConstrainedGMRF(GMRF(zeros(n), Q(1.3)), ones(1, n), [0.0]), model(y; s = exp(t[1]))),
            [0.3],
        ),
        (
            "WorkspaceGMRF prior, likelihood hyperparameter",
            t -> laplace(WorkspaceGMRF(zeros(n), Q(1.3), ws), model(y; s = exp(t[1]))),
            [0.3],
        ),
    ]
    @testset "ForwardDiff matches finite differences: $name" for (name, f, θ) in cases
        @test ForwardDiff.gradient(f, θ) ≈ FiniteDiff.finite_difference_gradient(f, θ) rtol = 1.0e-6
    end

    # The wrappers are built in the body: a `@testset for` header can't see the locals above.
    @testset "reverse mode refuses with an actionable error: $name" for name in
        ("plain", "linearly transformed", "composite")
        wrap = name == "plain" ? identity :
            name == "linearly transformed" ? (lik -> LinearlyTransformedLikelihood(lik, sparse(1.0I, n, n))) :
            (lik -> CompositeLikelihood((lik,)))
        f = t -> laplace(GMRF(zeros(n), Q(exp(t[1]))), wrap(model(y; s = 0.8)))
        err = try
            Zygote.gradient(f, [0.3])
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("AutoDiff observation likelihoods", sprint(showerror, err))
    end
end
