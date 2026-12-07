# Benchmark: Gaussian approximation against R-INLA

Times one Gaussian approximation of the posterior, including all latent marginal
variances, at fixed hyperparameters, in GaussianMarkovRandomFields.jl and in R-INLA.
The model is a Poisson likelihood with a Matérn SPDE prior (α = 2, range 0.3, marginal
standard deviation 1) on a sequence of shared meshes. Both engines solve on the same
mesh, fit the same counts, and compute the same quantity: R-INLA runs with fixed
hyperparameters, the `"gaussian"` strategy and the variational-Bayes mean correction
disabled. `compare.jl` checks that the two latent posteriors agree node by node.

R-INLA runs with either of its sparse solvers: PARDISO, which needs a licence (free for
academic use, see `inla.pardiso()`), or its built-in TAUCS fallback. Both engines take an
optional thread count: BLAS threads for CHOLMOD in GaussianMarkovRandomFields.jl, and
R-INLA's inner threads, which only PARDISO uses. With fixed hyperparameters, R-INLA's
outer threads have nothing to parallelise.

```sh
Rscript paper/benchmark/gen_meshes.R paper/benchmark/_workdir
julia --project=paper/benchmark paper/benchmark/fit_gmrfs.jl paper/benchmark/_workdir 1
(cd paper/benchmark && Rscript fit_rinla.R _workdir pardiso 1)
(cd paper/benchmark && Rscript fit_rinla.R _workdir taucs 1)
julia --project=paper/benchmark paper/benchmark/fit_gmrfs.jl paper/benchmark/_workdir 8
(cd paper/benchmark && Rscript fit_rinla.R _workdir pardiso 8)
julia --project=paper/benchmark paper/benchmark/compare.jl paper/benchmark/_workdir
```

`fit_gmrfs.jl` also simulates the counts (with a fixed seed) and writes them for
`fit_rinla.R`, so it must run first. `compare.jl` pairs each R-INLA run with the
GaussianMarkovRandomFields.jl run that used the same number of threads. Times are medians over repeated fits, warm for GaussianMarkovRandomFields.jl
(after compilation; the first fit is reported separately as `t_first`). For R-INLA,
`results.csv` reports three times:

- `rinla_s`: the whole `inla()` call, as a user experiences it.
- `rinla_running_s`: the external `inla` binary, without R-side preparation and
  post-processing, but including process start-up and file input and output.
- `rinla_compute_s`: the binary's own timing of its approximate inference
  ("Approx inference (total)" in `cpu.intern`), which is the computation itself and the
  fair counterpart of the GaussianMarkovRandomFields.jl time.

`results.csv` was produced on an Apple M1 Max with Julia 1.10.10 and R-INLA 25.6.7.
