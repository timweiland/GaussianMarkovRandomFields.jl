# Compare the two engines' latent posteriors node by node, and collect the timings of
# every R-INLA run against the GaussianMarkovRandomFields.jl run with the same threads.
#
#   julia --project=paper/benchmark paper/benchmark/compare.jl <workdir>

using CSV, DataFrames

workdir = ARGS[1]
rows = DataFrame()
for file in sort(filter(f -> startswith(f, "rinla_") && endswith(f, ".csv"), readdir(workdir)))
    rt = CSV.read(joinpath(workdir, file), DataFrame)
    gfile = joinpath(workdir, "gmrfs_times_t$(rt.threads[1]).csv")
    isfile(gfile) || continue
    gt = CSV.read(gfile, DataFrame)
    for (g, r) in zip(eachrow(gt), eachrow(rt))
        d = joinpath(workdir, "level_$(g.level)")
        gs = CSV.read(joinpath(d, "gmrfs_field_summary.csv"), DataFrame)
        rs = CSV.read(joinpath(d, "rinla_$(r.solver)_field_summary.csv"), DataFrame)
        push!(
            rows, (;
                r.solver, r.threads, g.n, g.m, gmrfs_s = g.t_median, rinla_s = r.t_median,
                rinla_running_s = r.running_median, rinla_compute_s = r.compute_median,
                ratio_compute = r.compute_median / g.t_median,
                max_abs_dmean = maximum(abs.(gs.mean .- rs.mean)),
                max_rel_dsd = maximum(abs.(gs.sd .- rs.sd) ./ rs.sd),
            )
        )
    end
end
show(rows; allcols = true)
println()
CSV.write(joinpath(@__DIR__, "results.csv"), rows)
