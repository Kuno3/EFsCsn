using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))
using Distributions, LinearAlgebra, Plots, Statistics, Random, JLD2, CSV, DataFrames, ProgressMeter, Printf, YAML, StatsBase
using EFsCsn
include(joinpath(@__DIR__, "..", "functions_for_test.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "utils.jl"))

mkpath(joinpath(@__DIR__, "output", "phase3"))

# ============================================================
# Sampling settings (from produc/setting.yaml)
#   TemporalDelta: thinning=2000
#   SpatialDelta:  thinning=10000
# NOTE: SpatialDelta is very heavy (3 chains × 3 kappa0 × 1000 × 10000 iters).
#       Expect several hours for the spatial section.
# ============================================================
NUM_SAMPLE      = 1000
BURN_IN         = 100000
THINNING_TEMP   = 2000
THINNING_SPAT   = 10000

# ============================================================
# Custom mu/nu2 sampler with parameterised kappa0
# ============================================================
function mu_nu2_custom(delta::Vector{Float64}, kappa0::Float64)
    lambda = delta ./ sqrt.(1 .- delta .^ 2)
    n      = length(lambda)
    a_n    = 1 + 0.5 * n
    b_n    = 0.01 + 0.5 * sum((lambda .- mean(lambda)) .^ 2) +
             0.5 * kappa0 * n / (n + kappa0) * mean(lambda) ^ 2
    nu2    = rand(InverseGamma(a_n, b_n))
    mu     = rand(Normal(n / (n + kappa0) * mean(lambda), sqrt(nu2 / (n + kappa0))))
    return mu, nu2
end

# ============================================================
# Generic sampling loop (works for both Temporal and Spatial)
# delta_dim: T (temporal) or K (spatial)
# ============================================================
function run_sampling_custom(sampler, num_sample, burn_in, thinning,
                              delta_prop_scale, tau2_prop_scale, rhoS_prop_scale,
                              kappa0, delta_dim;
                              theta_init=nothing, alpha_init=nothing,
                              beta_init=nothing, sigma2_init=nothing,
                              rhoT_init=nothing, delta_init=nothing,
                              tau2_init=nothing, rhoS_init=nothing,
                              mu_delta_init=nothing, nu2_delta_init=nothing)
    rhoS_ps = (1 - rhoS_prop_scale^2) / rhoS_prop_scale^2
    theta  = isnothing(theta_init)     ? zeros(sampler.T, sampler.K) : copy(theta_init)
    alpha  = isnothing(alpha_init)     ? zeros(sampler.T, sampler.K) : copy(alpha_init)
    beta   = isnothing(beta_init)      ? zeros(sampler.dim)          : copy(beta_init)
    sigma2 = isnothing(sigma2_init)    ? 1.0  : sigma2_init
    rhoT   = isnothing(rhoT_init)      ? 0.5  : rhoT_init
    delta  = isnothing(delta_init)     ? zeros(delta_dim) : copy(delta_init)
    tau2   = isnothing(tau2_init)      ? 1.0  : tau2_init
    rhoS   = isnothing(rhoS_init)      ? 0.5  : rhoS_init
    mu_d   = isnothing(mu_delta_init)  ? 0.0  : mu_delta_init
    nu2_d  = isnothing(nu2_delta_init) ? 1.0  : nu2_delta_init
    lp     = -Inf

    delta_s = zeros(num_sample, delta_dim)
    tau2_s  = zeros(num_sample)
    rhoT_s  = zeros(num_sample)
    rhoS_s  = zeros(num_sample)
    mu_d_s  = zeros(num_sample)
    nu2_d_s = zeros(num_sample)

    for _ in 1:burn_in
        EFsCsn.alpha_sampler!(alpha, sampler, theta, rhoT, delta, tau2, rhoS)
        EFsCsn.theta_sampler!(theta, sampler, alpha, beta, sigma2, rhoT, delta, tau2, rhoS)
        beta   = EFsCsn.beta_sampler(sampler, theta, sigma2)
        sigma2 = EFsCsn.sigma2_sampler(sampler, theta, beta)
        rhoT   = EFsCsn.rhoT_sampler(sampler, theta, alpha, delta, tau2, rhoS)
        EFsCsn.delta_sampler!(delta, sampler, theta, alpha, rhoT, tau2, rhoS, mu_d, nu2_d, delta_prop_scale)
        tau2, lp = EFsCsn.tau2_sampler(sampler, theta, alpha, rhoT, delta, tau2, rhoS, tau2_prop_scale)
        rhoS, lp = EFsCsn.rhoS_sampler(sampler, theta, alpha, rhoT, delta, tau2, rhoS, rhoS_ps, lp)
        mu_d, nu2_d = mu_nu2_custom(delta, kappa0)
    end

    @showprogress for i in 1:num_sample
        for _ in 1:thinning
            EFsCsn.alpha_sampler!(alpha, sampler, theta, rhoT, delta, tau2, rhoS)
            EFsCsn.theta_sampler!(theta, sampler, alpha, beta, sigma2, rhoT, delta, tau2, rhoS)
            beta   = EFsCsn.beta_sampler(sampler, theta, sigma2)
            sigma2 = EFsCsn.sigma2_sampler(sampler, theta, beta)
            rhoT   = EFsCsn.rhoT_sampler(sampler, theta, alpha, delta, tau2, rhoS)
            EFsCsn.delta_sampler!(delta, sampler, theta, alpha, rhoT, tau2, rhoS, mu_d, nu2_d, delta_prop_scale)
            tau2, lp = EFsCsn.tau2_sampler(sampler, theta, alpha, rhoT, delta, tau2, rhoS, tau2_prop_scale)
            rhoS, lp = EFsCsn.rhoS_sampler(sampler, theta, alpha, rhoT, delta, tau2, rhoS, rhoS_ps, lp)
            mu_d, nu2_d = mu_nu2_custom(delta, kappa0)
        end
        delta_s[i, :] = delta
        tau2_s[i]  = tau2
        rhoT_s[i]  = rhoT
        rhoS_s[i]  = rhoS
        mu_d_s[i]  = mu_d
        nu2_d_s[i] = nu2_d
    end
    return Dict("delta" => delta_s, "tau2" => tau2_s, "rhoT" => rhoT_s,
                "rhoS" => rhoS_s, "mu_delta" => mu_d_s, "nu2_delta" => nu2_d_s)
end

# ============================================================
# R-hat (Gelman-Rubin) statistic
# chains: Vector of Vector{Float64}, each of length N
# ============================================================
function rhat(chains::Vector{Vector{Float64}})
    m = length(chains)
    n = length(chains[1])
    chain_means = mean.(chains)
    overall_mean = mean(chain_means)
    B = n / (m - 1) * sum((chain_means .- overall_mean) .^ 2)
    W = mean(var.(chains))
    V_hat = (n - 1) / n * W + B / n
    return sqrt(V_hat / W)
end

# For a matrix parameter (N×D): compute per-column R-hat, return max
function rhat_matrix(chain_list::Vector{Matrix{Float64}})
    D = size(chain_list[1], 2)
    rhats = [rhat([chain_list[c][:, d] for c in 1:length(chain_list)]) for d in 1:D]
    return maximum(rhats), rhats
end

# ============================================================
# Skewness computation
# ============================================================
b_const = sqrt(2 / pi)

function compute_mean_skewness(delta_mat::Matrix{Float64}, tau2_vec, rhoT_vec, rhoS_vec,
                                W, T, K, delta_type)
    N = size(delta_mat, 1)
    out = zeros(N)
    for i in 1:N
        tau2 = tau2_vec[i]; rhoT = rhoT_vec[i]; rhoS = rhoS_vec[i]
        Q       = Symmetric(rhoS * (Diagonal(vec(sum(W, dims=2))) - W) + (1 - rhoS) * I(K))
        Omega   = tau2 * inv(Q)
        Omega_s = sqrt(Symmetric(Omega))
        D       = Symmetric(create_D(T, rhoT))
        invD    = inv(D)
        invD_c  = Matrix(cholesky(Symmetric(invD)).L)
        sigma_ii = diag(invD) * diag(Omega)'
        if delta_type == "temporal"
            dv = delta_mat[i, :]
            gv = 1 ./ sqrt.(1 .- b_const^2 .* dv .^ 2)
            A  = repeat(reshape(gv .* dv, T, 1), 1, K)
        else
            dv = delta_mat[i, :]
            gv = 1 ./ sqrt.(1 .- b_const^2 .* dv .^ 2)
            A  = repeat(reshape(gv .* dv, 1, K), T, 1)
        end
        num3 = (invD_c .^ 3) * ((A .^ 3) * (Omega_s .^ 3))
        out[i] = mean(b_const * (2b_const^2 - 1) .* num3 ./ sigma_ii .^ 1.5)
    end
    return out
end

# ============================================================
# Load produc data
# ============================================================
produc_folder = joinpath(@__DIR__, "..", "produc")
setting_p = YAML.load(open(joinpath(produc_folder, "setting.yaml")))
W_p   = Float64.(Matrix(DataFrame(CSV.File(joinpath(produc_folder, "data/W.csv"), header=false))))
K_p   = size(W_p, 1)
T_p   = setting_p["T"]
y_p   = Float64.(Matrix(DataFrame(CSV.File(joinpath(produc_folder, "data/y.csv"), header=false)))[1:T_p, :])
feat_flat = Matrix(DataFrame(CSV.File(joinpath(produc_folder, "data/feature.csv"), header=false)))
feat_p = Float64.(permutedims(reshape(feat_flat, K_p, setting_p["T"] + setting_p["T_future"],
                                       setting_p["feature_dim"]), [2, 1, 3])[1:T_p, :, :])

kappa0_configs = [
    (0.0001, "LL-A (κ₀=0.0001)"),
    (0.001,  "L-A (κ₀=0.001)"),
    (0.01,   "Base (κ₀=0.01)"),
    (0.1,    "H-A (κ₀=0.1)"),
    (1.0,    "H-B (κ₀=1.0)")
]
colors_kappa   = [:purple, :green, :blue, :orange, :red]

# Chain initialisation helpers
# Chain 1: warm start from reference samples (last iterate)
# Chain 2: warm start but delta perturbed (shrinkage direction)
# Chain 3: cold start (zeros / defaults)
function make_inits_temporal(ref, chain_id)
    if chain_id == 1
        return (theta_init    = ref["theta"][end, :, :],
                alpha_init    = ref["alpha"][end, :, :],
                beta_init     = ref["beta"][end, :],
                sigma2_init   = ref["sigma2"][end],
                rhoT_init     = ref["rhoT"][end],
                delta_init    = ref["delta"][end, :],
                tau2_init     = ref["tau2"][end],
                rhoS_init     = ref["rhoS"][end],
                mu_delta_init = ref["mu_delta"][end],
                nu2_delta_init= ref["nu2_delta"][end])
    elseif chain_id == 2
        return (theta_init    = ref["theta"][end, :, :],
                alpha_init    = ref["alpha"][end, :, :],
                beta_init     = ref["beta"][end, :],
                sigma2_init   = ref["sigma2"][end],
                rhoT_init     = ref["rhoT"][end],
                delta_init    = ref["delta"][end, :] .* 0.3,
                tau2_init     = ref["tau2"][end],
                rhoS_init     = ref["rhoS"][end],
                mu_delta_init = 0.0,
                nu2_delta_init= 1.0)
    else
        # Cold start
        return (theta_init=nothing, alpha_init=nothing, beta_init=nothing,
                sigma2_init=nothing, rhoT_init=nothing, delta_init=nothing,
                tau2_init=nothing, rhoS_init=nothing,
                mu_delta_init=nothing, nu2_delta_init=nothing)
    end
end

function make_inits_spatial(ref, chain_id)
    if chain_id == 1
        return (theta_init    = ref["theta"][end, :, :],
                alpha_init    = ref["alpha"][end, :, :],
                beta_init     = ref["beta"][end, :],
                sigma2_init   = ref["sigma2"][end],
                rhoT_init     = ref["rhoT"][end],
                delta_init    = ref["delta"][end, :],
                tau2_init     = ref["tau2"][end],
                rhoS_init     = ref["rhoS"][end],
                mu_delta_init = ref["mu_delta"][end],
                nu2_delta_init= ref["nu2_delta"][end])
    elseif chain_id == 2
        return (theta_init    = ref["theta"][end, :, :],
                alpha_init    = ref["alpha"][end, :, :],
                beta_init     = ref["beta"][end, :],
                sigma2_init   = ref["sigma2"][end],
                rhoT_init     = ref["rhoT"][end],
                delta_init    = ref["delta"][end, :] .* 0.3,
                tau2_init     = ref["tau2"][end],
                rhoS_init     = ref["rhoS"][end],
                mu_delta_init = 0.0,
                nu2_delta_init= 1.0)
    else
        # Cold start
        return (theta_init=nothing, alpha_init=nothing, beta_init=nothing,
                sigma2_init=nothing, rhoT_init=nothing, delta_init=nothing,
                tau2_init=nothing, rhoS_init=nothing,
                mu_delta_init=nothing, nu2_delta_init=nothing)
    end
end

# ============================================================
# Density plot helper
# ============================================================
function add_density!(p, dat, label, color; bins=50)
    h    = fit(StatsBase.Histogram, dat, nbins=bins)
    edg  = collect(h.edges[1])
    mids = (edg[1:end-1] .+ edg[2:end]) ./ 2
    dens = h.weights ./ (sum(h.weights) * (edg[2] - edg[1]))
    plot!(p, mids, dens, label=label, color=color, linewidth=2)
end

# ============================================================
# TemporalDelta (produc)
# ============================================================
println("\n===== TemporalDelta (produc) =====")
println("  thinning=$(THINNING_TEMP), num_sample=$(NUM_SAMPLE), burn_in=$(BURN_IN), 1 chain per kappa0")

ref_tp = JLD2.load(joinpath(produc_folder, "output/temporaldeltapostsampler/samples.jld2"))["lagged_results"]
sampler_tp = TemporalDeltaPostSampler(y_p, W_p, feat_p)
delta_ps_tp = 0.03; tau2_ps_tp = 0.003; rhoS_ps_tp = 0.1

results_tp = Dict()

for (kappa0, label) in kappa0_configs
    println("\n  === $label ===")
    inits = make_inits_temporal(ref_tp, 1)   # warm start only
    res = run_sampling_custom(
        sampler_tp, NUM_SAMPLE, BURN_IN, THINNING_TEMP,
        delta_ps_tp, tau2_ps_tp, rhoS_ps_tp, kappa0, T_p; inits...)
    res["mean_lambda"]   = vec(mean(res["delta"] ./ sqrt.(1 .- res["delta"] .^ 2), dims=2))
    res["mean_skewness"] = compute_mean_skewness(
        res["delta"], res["tau2"], res["rhoT"], res["rhoS"], W_p, T_p, K_p, "temporal")
    results_tp[label] = res
    @printf("    mean λ=%.4f ± %.4f  |  mean Skew=%.4f ± %.4f\n",
            mean(res["mean_lambda"]), std(res["mean_lambda"]),
            mean(res["mean_skewness"]), std(res["mean_skewness"]))
end

p1 = plot(title="Posterior of mean λ  [TemporalDelta | produc]",
          xlabel="mean λ", ylabel="Density", legend=:topright, size=(750, 500))
p2 = plot(title="Posterior of mean Skewness  [TemporalDelta | produc]",
          xlabel="mean Skewness", ylabel="Density", legend=:topright, size=(750, 500))
for (ci, (_, label)) in enumerate(kappa0_configs)
    add_density!(p1, results_tp[label]["mean_lambda"],   label, colors_kappa[ci])
    add_density!(p2, results_tp[label]["mean_skewness"], label, colors_kappa[ci])
end
savefig(p1, joinpath(@__DIR__, "output", "phase3", "temporal_produc_lambda.png"))
savefig(p2, joinpath(@__DIR__, "output", "phase3", "temporal_produc_skewness.png"))
println("  Saved temporal produc density plots.")

# Trace plots for all kappa0 configs
p_trace = plot(title="Trace: mean λ [TemporalDelta | produc]",
               xlabel="Iteration", ylabel="mean λ", size=(900, 400))
for (ci, (_, label)) in enumerate(kappa0_configs)
    plot!(p_trace, results_tp[label]["mean_lambda"], label=label,
          color=colors_kappa[ci], linewidth=1)
end
savefig(p_trace, joinpath(@__DIR__, "output", "phase3", "temporal_produc_trace.png"))
println("  Saved temporal produc trace plot.")

# ============================================================
# SpatialDelta (produc)
# ============================================================
println("\n===== SpatialDelta (produc) =====")
println("  thinning=$(THINNING_SPAT), num_sample=$(NUM_SAMPLE), burn_in=$(BURN_IN), 1 chain per kappa0")

ref_sp = JLD2.load(joinpath(produc_folder, "output/spatialdeltapostsampler/samples.jld2"))["lagged_results"]
sampler_sp = SpatialDeltaPostSampler(y_p, W_p, feat_p)
delta_ps_sp = 0.05; tau2_ps_sp = 0.005; rhoS_ps_sp = 0.12

results_sp = Dict()

for (kappa0, label) in kappa0_configs
    println("\n  === $label ===")
    inits = make_inits_spatial(ref_sp, 1)   # warm start only
    res = run_sampling_custom(
        sampler_sp, NUM_SAMPLE, BURN_IN, THINNING_SPAT,
        delta_ps_sp, tau2_ps_sp, rhoS_ps_sp, kappa0, K_p; inits...)
    res["mean_lambda"]   = vec(mean(res["delta"] ./ sqrt.(1 .- res["delta"] .^ 2), dims=2))
    res["mean_skewness"] = compute_mean_skewness(
        res["delta"], res["tau2"], res["rhoT"], res["rhoS"], W_p, T_p, K_p, "spatial")
    results_sp[label] = res
    @printf("    mean λ=%.4f ± %.4f  |  mean Skew=%.4f ± %.4f\n",
            mean(res["mean_lambda"]), std(res["mean_lambda"]),
            mean(res["mean_skewness"]), std(res["mean_skewness"]))
end

p3 = plot(title="Posterior of mean λ  [SpatialDelta | produc]",
          xlabel="mean λ", ylabel="Density", legend=:topright, size=(750, 500))
p4 = plot(title="Posterior of mean Skewness  [SpatialDelta | produc]",
          xlabel="mean Skewness", ylabel="Density", legend=:topright, size=(750, 500))
for (ci, (_, label)) in enumerate(kappa0_configs)
    add_density!(p3, results_sp[label]["mean_lambda"],   label, colors_kappa[ci])
    add_density!(p4, results_sp[label]["mean_skewness"], label, colors_kappa[ci])
end
savefig(p3, joinpath(@__DIR__, "output", "phase3", "spatial_produc_lambda.png"))
savefig(p4, joinpath(@__DIR__, "output", "phase3", "spatial_produc_skewness.png"))
println("  Saved spatial produc density plots.")

p_trace2 = plot(title="Trace: mean λ [SpatialDelta | produc]",
                xlabel="Iteration", ylabel="mean λ", size=(900, 400))
for (ci, (_, label)) in enumerate(kappa0_configs)
    plot!(p_trace2, results_sp[label]["mean_lambda"], label=label,
          color=colors_kappa[ci], linewidth=1)
end
savefig(p_trace2, joinpath(@__DIR__, "output", "phase3", "spatial_produc_trace.png"))
println("  Saved spatial produc trace plot.")

# ============================================================
# Summary
# ============================================================
println("\n=== Phase 3 Summary: posterior mean ± std  [produc, single warm-start chain] ===")
println("\n[TemporalDelta | produc]")
println("  Config                  | mean λ ± std      | mean Skew ± std")
println("  " * "-"^65)
for (_, label) in kappa0_configs
    ml = results_tp[label]["mean_lambda"]
    ms = results_tp[label]["mean_skewness"]
    @printf("  %-24s| %7.4f ± %6.4f  | %7.4f ± %6.4f\n",
            label, mean(ml), std(ml), mean(ms), std(ms))
end
println("\n[SpatialDelta | produc]")
println("  Config                  | mean λ ± std      | mean Skew ± std")
println("  " * "-"^65)
for (_, label) in kappa0_configs
    ml = results_sp[label]["mean_lambda"]
    ms = results_sp[label]["mean_skewness"]
    @printf("  %-24s| %7.4f ± %6.4f  | %7.4f ± %6.4f\n",
            label, mean(ml), std(ml), mean(ms), std(ms))
end

println("\nPhase 3 complete. Results saved to test/prior_sensitivity/output/phase3/")
