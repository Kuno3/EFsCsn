using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))
using Distributions, LinearAlgebra, Plots, Statistics, Random, JLD2, CSV, DataFrames, ProgressMeter, Printf, YAML, StatsBase
using EFsCsn
include(joinpath(@__DIR__, "..", "functions_for_test.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "utils.jl"))

mkpath(joinpath(@__DIR__, "output", "phase2b"))

# ============================================================
# Custom sampling loops with parameterised kappa0
# ============================================================

function mu_nu2_hyper(delta::Vector{Float64}, kappa0::Float64)
    lambda = delta ./ sqrt.(1 .- delta .^ 2)
    n      = length(lambda)
    a_n    = 1 + 0.5 * n
    b_n    = 0.01 + 0.5 * sum((lambda .- mean(lambda)) .^ 2) +
             0.5 * kappa0 * n / (n + kappa0) * mean(lambda) ^ 2
    nu2    = rand(InverseGamma(a_n, b_n))
    mu     = rand(Normal(n / (n + kappa0) * mean(lambda), sqrt(nu2 / (n + kappa0))))
    return mu, nu2
end

function run_temporal_chain(sampler, num_sample, burn_in, thinning,
                             delta_prop_scale, tau2_prop_scale, rhoS_prop_scale, kappa0;
                             theta_init=nothing, alpha_init=nothing, beta_init=nothing,
                             sigma2_init=nothing, rhoT_init=nothing, delta_init=nothing,
                             tau2_init=nothing, rhoS_init=nothing,
                             mu_delta_init=nothing, nu2_delta_init=nothing)
    rhoS_ps = (1 - rhoS_prop_scale^2) / rhoS_prop_scale^2
    theta  = isnothing(theta_init)     ? zeros(sampler.T, sampler.K) : theta_init
    alpha  = isnothing(alpha_init)     ? zeros(sampler.T, sampler.K) : alpha_init
    beta   = isnothing(beta_init)      ? zeros(sampler.dim)          : beta_init
    sigma2 = isnothing(sigma2_init)    ? 1.0  : sigma2_init
    rhoT   = isnothing(rhoT_init)      ? 0.5  : rhoT_init
    delta  = isnothing(delta_init)     ? zeros(sampler.T) : delta_init
    tau2   = isnothing(tau2_init)      ? 1.0  : tau2_init
    rhoS   = isnothing(rhoS_init)      ? 0.5  : rhoS_init
    mu_d   = isnothing(mu_delta_init)  ? 0.0  : mu_delta_init
    nu2_d  = isnothing(nu2_delta_init) ? 1.0  : nu2_delta_init
    lp     = -Inf

    delta_s = zeros(num_sample, sampler.T)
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
        mu_d, nu2_d = mu_nu2_hyper(delta, kappa0)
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
            mu_d, nu2_d = mu_nu2_hyper(delta, kappa0)
        end
        delta_s[i, :] = delta
        tau2_s[i]     = tau2
        rhoT_s[i]     = rhoT
        rhoS_s[i]     = rhoS
        mu_d_s[i]     = mu_d
        nu2_d_s[i]    = nu2_d
    end
    return Dict("delta" => delta_s, "tau2" => tau2_s, "rhoT" => rhoT_s,
                "rhoS" => rhoS_s, "mu_delta" => mu_d_s, "nu2_delta" => nu2_d_s)
end

function run_spatial_chain(sampler, num_sample, burn_in, thinning,
                            delta_prop_scale, tau2_prop_scale, rhoS_prop_scale, kappa0;
                            theta_init=nothing, alpha_init=nothing, beta_init=nothing,
                            sigma2_init=nothing, rhoT_init=nothing, delta_init=nothing,
                            tau2_init=nothing, rhoS_init=nothing,
                            mu_delta_init=nothing, nu2_delta_init=nothing)
    rhoS_ps = (1 - rhoS_prop_scale^2) / rhoS_prop_scale^2
    theta  = isnothing(theta_init)     ? zeros(sampler.T, sampler.K) : theta_init
    alpha  = isnothing(alpha_init)     ? zeros(sampler.T, sampler.K) : alpha_init
    beta   = isnothing(beta_init)      ? zeros(sampler.dim)          : beta_init
    sigma2 = isnothing(sigma2_init)    ? 1.0  : sigma2_init
    rhoT   = isnothing(rhoT_init)      ? 0.5  : rhoT_init
    delta  = isnothing(delta_init)     ? zeros(sampler.K) : delta_init
    tau2   = isnothing(tau2_init)      ? 1.0  : tau2_init
    rhoS   = isnothing(rhoS_init)      ? 0.5  : rhoS_init
    mu_d   = isnothing(mu_delta_init)  ? 0.0  : mu_delta_init
    nu2_d  = isnothing(nu2_delta_init) ? 1.0  : nu2_delta_init
    lp     = -Inf

    delta_s = zeros(num_sample, sampler.K)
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
        mu_d, nu2_d = mu_nu2_hyper(delta, kappa0)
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
            mu_d, nu2_d = mu_nu2_hyper(delta, kappa0)
        end
        delta_s[i, :] = delta
        tau2_s[i]     = tau2
        rhoT_s[i]     = rhoT
        rhoS_s[i]     = rhoS
        mu_d_s[i]     = mu_d
        nu2_d_s[i]    = nu2_d
    end
    return Dict("delta" => delta_s, "tau2" => tau2_s, "rhoT" => rhoT_s,
                "rhoS" => rhoS_s, "mu_delta" => mu_d_s, "nu2_delta" => nu2_d_s)
end

# ============================================================
# R-hat (Gelman-Rubin)
# ============================================================
function compute_rhat(chains::Vector{Vector{Float64}})
    M = length(chains)
    N = length(chains[1])
    chain_means = [mean(c) for c in chains]
    chain_vars  = [var(c)  for c in chains]
    grand_mean  = mean(chain_means)
    B = N / (M - 1) * sum((m - grand_mean)^2 for m in chain_means)
    W = mean(chain_vars)
    W == 0 && return NaN
    V_hat = (N - 1) / N * W + B / N
    return sqrt(V_hat / W)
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
            delta_vec = delta_mat[i, :]
            gamma_vec = 1 ./ sqrt.(1 .- b_const^2 .* delta_vec .^ 2)
            A = repeat(reshape(gamma_vec .* delta_vec, T, 1), 1, K)
        else
            delta_vec = delta_mat[i, :]
            gamma_vec = 1 ./ sqrt.(1 .- b_const^2 .* delta_vec .^ 2)
            A = repeat(reshape(gamma_vec .* delta_vec, 1, K), T, 1)
        end
        num3 = (invD_c .^ 3) * ((A .^ 3) * (Omega_s .^ 3))
        skew = b_const * (2b_const^2 - 1) .* num3 ./ sigma_ii .^ 1.5
        out[i] = mean(skew)
    end
    return out
end

# ============================================================
# Data loading
# ============================================================
function load_sim_data(folder, setting_path)
    setting = YAML.load(open(setting_path))
    T_use = setting["T"]
    obs  = joinpath(folder, "observations")
    W    = Matrix(DataFrame(CSV.File(joinpath(obs, "W.csv"), header=false)))
    y_df = Matrix(DataFrame(CSV.File(joinpath(obs, "y.csv"), header=false)))
    feat_flat = Matrix(DataFrame(CSV.File(joinpath(obs, "feature.csv"), header=false)))
    K    = size(W, 1)
    dim  = size(feat_flat, 2)
    y    = Float64.(y_df[1:T_use, :])
    feature = permutedims(reshape(Float64.(feat_flat[1:K*T_use, :]), K, T_use, dim), [2, 1, 3])
    true_p  = JLD2.load(joinpath(folder, "true_parameters.jld2"))["dict_true"]
    return y, Float64.(W), T_use, K, feature, true_p
end

# ============================================================
# Plot helper: density from samples
# ============================================================
function plot_density!(p, samples::Vector{Float64}, label, color; nbins=50)
    h = fit(StatsBase.Histogram, samples, nbins=nbins)
    edges = collect(h.edges[1])
    mids  = (edges[1:end-1] .+ edges[2:end]) ./ 2
    bw    = edges[2] - edges[1]
    dens  = h.weights ./ (sum(h.weights) * bw)
    plot!(p, mids, dens, label=label, color=color, linewidth=2)
end

# ============================================================
# Settings
# ============================================================
kappa0_configs = [
    (0.0001, "LL-A (κ₀=0.0001)"),
    (0.001,  "L-A (κ₀=0.001)"),
    (0.01,   "Base (κ₀=0.01)"),
    (0.1,    "H-A (κ₀=0.1)"),
    (1.0,    "H-B (κ₀=1.0)")
]
colors_kappa = [:purple, :green, :blue, :orange, :red]
NUM_CHAINS  = 4
NUM_SAMPLE  = 1000
BURN_IN     = 10000
THINNING    = 100

# ============================================================
# TemporalDelta simulation
# ============================================================
println("\n===== TemporalDelta Simulator (output/1) =====")
println("  burn_in=$BURN_IN, thinning=$THINNING, num_sample=$NUM_SAMPLE, chains=$NUM_CHAINS")

sim_folder_t   = joinpath(@__DIR__, "..", "temporaldeltasimulator", "output", "1")
setting_path_t = joinpath(@__DIR__, "..", "temporaldeltasimulator", "setting.yaml")
y_t, W_t, T_t, K_t, feat_t, true_t = load_sim_data(sim_folder_t, setting_path_t)
ref_t = JLD2.load(joinpath(sim_folder_t, "temporaldeltapostsampler/samples.jld2"))["lagged_results"]
true_lambda_t = true_t["delta"][1:T_t] ./ sqrt.(1 .- true_t["delta"][1:T_t] .^ 2)
sampler_t  = TemporalDeltaPostSampler(y_t, W_t, feat_t)
delta_ps_t = 0.05; tau2_ps_t = 0.003; rhoS_ps_t = 0.1

# Chain initial values (4 chains)
function make_temporal_inits(ref, chain_id, T)
    if chain_id == 1
        return (theta_init=ref["theta"][end,:,:], alpha_init=ref["alpha"][end,:,:],
                beta_init=ref["beta"][end,:], sigma2_init=ref["sigma2"][end],
                rhoT_init=ref["rhoT"][end], delta_init=ref["delta"][end,:],
                tau2_init=ref["tau2"][end], rhoS_init=ref["rhoS"][end],
                mu_delta_init=ref["mu_delta"][end], nu2_delta_init=ref["nu2_delta"][end])
    elseif chain_id == 2
        return (theta_init=nothing, alpha_init=nothing, beta_init=nothing,
                sigma2_init=nothing, rhoT_init=nothing, delta_init=zeros(T),
                tau2_init=nothing, rhoS_init=nothing,
                mu_delta_init=0.0, nu2_delta_init=1.0)
    elseif chain_id == 3
        return (theta_init=nothing, alpha_init=nothing, beta_init=nothing,
                sigma2_init=nothing, rhoT_init=nothing, delta_init=fill(0.4, T),
                tau2_init=nothing, rhoS_init=nothing,
                mu_delta_init=0.5, nu2_delta_init=0.5)
    else
        return (theta_init=nothing, alpha_init=nothing, beta_init=nothing,
                sigma2_init=nothing, rhoT_init=nothing, delta_init=fill(-0.4, T),
                tau2_init=nothing, rhoS_init=nothing,
                mu_delta_init=-0.5, nu2_delta_init=0.5)
    end
end

# Results storage: results_t[label][chain_id] = Dict(...)
results_t = Dict{String, Vector{Dict}}()
for (kappa0, label) in kappa0_configs
    results_t[label] = Vector{Dict}(undef, NUM_CHAINS)
end

for (kappa0, label) in kappa0_configs
    println("\n  --- $label ---")
    for cid in 1:NUM_CHAINS
        println("    Chain $cid ...")
        inits = make_temporal_inits(ref_t, cid, T_t)
        res = run_temporal_chain(
            sampler_t, NUM_SAMPLE, BURN_IN, THINNING,
            delta_ps_t, tau2_ps_t, rhoS_ps_t, kappa0; inits...)
        res["mean_lambda"] = vec(mean(res["delta"] ./ sqrt.(1 .- res["delta"] .^ 2), dims=2))
        res["mean_skewness"] = compute_mean_skewness(
            res["delta"], res["tau2"], res["rhoT"], res["rhoS"], W_t, T_t, K_t, "temporal")
        results_t[label][cid] = res
    end
end

# True skewness
true_skew_t = compute_mean_skewness(
    reshape(true_t["delta"][1:T_t], 1, :), [true_t["tau2"]], [true_t["rhoT"]], [true_t["rhoS"]],
    W_t, T_t, K_t, "temporal")[1]

# R-hat
println("\n  [TemporalDelta] R-hat (should be < 1.1):")
for (_, label) in kappa0_configs
    chains_lam  = [results_t[label][c]["mean_lambda"]   for c in 1:NUM_CHAINS]
    chains_skew = [results_t[label][c]["mean_skewness"] for c in 1:NUM_CHAINS]
    rhat_lam  = compute_rhat(chains_lam)
    rhat_skew = compute_rhat(chains_skew)
    @printf("    %-24s  R-hat λ=%.4f  R-hat Skew=%.4f  %s\n",
            label, rhat_lam, rhat_skew,
            (rhat_lam < 1.1 && rhat_skew < 1.1) ? "[OK]" : "[NOT CONVERGED]")
end

# Density plots (pooled chains)
p1 = plot(title="Posterior of mean λ  [TemporalDelta sim]",
          xlabel="mean λ", ylabel="Density", legend=:topright, size=(700,450))
vline!(p1, [mean(true_lambda_t)], color=:black, linestyle=:dash, label="true")
for (ci, (_, label)) in enumerate(kappa0_configs)
    pooled = vcat([results_t[label][c]["mean_lambda"] for c in 1:NUM_CHAINS]...)
    plot_density!(p1, pooled, label, colors_kappa[ci])
end
savefig(p1, joinpath(@__DIR__, "output", "phase2b", "temporal_sim_lambda.png"))

p2 = plot(title="Posterior of mean Skewness  [TemporalDelta sim]",
          xlabel="mean Skewness", ylabel="Density", legend=:topright, size=(700,450))
vline!(p2, [true_skew_t], color=:black, linestyle=:dash, label="true")
for (ci, (_, label)) in enumerate(kappa0_configs)
    pooled = vcat([results_t[label][c]["mean_skewness"] for c in 1:NUM_CHAINS]...)
    plot_density!(p2, pooled, label, colors_kappa[ci])
end
savefig(p2, joinpath(@__DIR__, "output", "phase2b", "temporal_sim_skewness.png"))

# Trace plots (one subplot per kappa0, 4 chains overlaid)
trace_colors = [:blue, :red, :green, :purple]
tp_plots = []
for (_, label) in kappa0_configs
    pt = plot(title=label, xlabel="Iteration", ylabel="mean λ", legend=:topright, size=(700,300))
    for cid in 1:NUM_CHAINS
        plot!(pt, results_t[label][cid]["mean_lambda"],
              label="Chain $cid", color=trace_colors[cid], linewidth=0.8, alpha=0.8)
    end
    push!(tp_plots, pt)
end
pt_combined = plot(tp_plots..., layout=(length(kappa0_configs), 1),
                   size=(800, 300*length(kappa0_configs)))
savefig(pt_combined, joinpath(@__DIR__, "output", "phase2b", "temporal_sim_trace.png"))

println("  Saved temporal sim plots.")

# ============================================================
# SpatialDelta simulation
# ============================================================
println("\n===== SpatialDelta Simulator (output/1) =====")
println("  burn_in=$BURN_IN, thinning=$THINNING, num_sample=$NUM_SAMPLE, chains=$NUM_CHAINS")

sim_folder_s   = joinpath(@__DIR__, "..", "spatialdeltasimulator", "output", "1")
setting_path_s = joinpath(@__DIR__, "..", "spatialdeltasimulator", "setting.yaml")
y_s, W_s, T_s, K_s, feat_s, true_s = load_sim_data(sim_folder_s, setting_path_s)
ref_s = JLD2.load(joinpath(sim_folder_s, "spatialdeltapostsampler/samples.jld2"))["lagged_results"]
true_lambda_s = true_s["delta"] ./ sqrt.(1 .- true_s["delta"] .^ 2)
sampler_s  = SpatialDeltaPostSampler(y_s, W_s, feat_s)
delta_ps_s = 0.05; tau2_ps_s = 0.005; rhoS_ps_s = 0.12

function make_spatial_inits(ref, chain_id, K)
    if chain_id == 1
        return (theta_init=ref["theta"][end,:,:], alpha_init=ref["alpha"][end,:,:],
                beta_init=ref["beta"][end,:], sigma2_init=ref["sigma2"][end],
                rhoT_init=ref["rhoT"][end], delta_init=ref["delta"][end,:],
                tau2_init=ref["tau2"][end], rhoS_init=ref["rhoS"][end],
                mu_delta_init=ref["mu_delta"][end], nu2_delta_init=ref["nu2_delta"][end])
    elseif chain_id == 2
        return (theta_init=nothing, alpha_init=nothing, beta_init=nothing,
                sigma2_init=nothing, rhoT_init=nothing, delta_init=zeros(K),
                tau2_init=nothing, rhoS_init=nothing,
                mu_delta_init=0.0, nu2_delta_init=1.0)
    elseif chain_id == 3
        return (theta_init=nothing, alpha_init=nothing, beta_init=nothing,
                sigma2_init=nothing, rhoT_init=nothing, delta_init=fill(0.4, K),
                tau2_init=nothing, rhoS_init=nothing,
                mu_delta_init=0.5, nu2_delta_init=0.5)
    else
        return (theta_init=nothing, alpha_init=nothing, beta_init=nothing,
                sigma2_init=nothing, rhoT_init=nothing, delta_init=fill(-0.4, K),
                tau2_init=nothing, rhoS_init=nothing,
                mu_delta_init=-0.5, nu2_delta_init=0.5)
    end
end

results_s = Dict{String, Vector{Dict}}()
for (_, label) in kappa0_configs
    results_s[label] = Vector{Dict}(undef, NUM_CHAINS)
end

for (kappa0, label) in kappa0_configs
    println("\n  --- $label ---")
    for cid in 1:NUM_CHAINS
        println("    Chain $cid ...")
        inits = make_spatial_inits(ref_s, cid, K_s)
        res = run_spatial_chain(
            sampler_s, NUM_SAMPLE, BURN_IN, THINNING,
            delta_ps_s, tau2_ps_s, rhoS_ps_s, kappa0; inits...)
        res["mean_lambda"] = vec(mean(res["delta"] ./ sqrt.(1 .- res["delta"] .^ 2), dims=2))
        res["mean_skewness"] = compute_mean_skewness(
            res["delta"], res["tau2"], res["rhoT"], res["rhoS"], W_s, T_s, K_s, "spatial")
        results_s[label][cid] = res
    end
end

true_skew_s = compute_mean_skewness(
    reshape(true_s["delta"], 1, :), [true_s["tau2"]], [true_s["rhoT"]], [true_s["rhoS"]],
    W_s, T_s, K_s, "spatial")[1]

# R-hat
println("\n  [SpatialDelta] R-hat (should be < 1.1):")
for (_, label) in kappa0_configs
    chains_lam  = [results_s[label][c]["mean_lambda"]   for c in 1:NUM_CHAINS]
    chains_skew = [results_s[label][c]["mean_skewness"] for c in 1:NUM_CHAINS]
    rhat_lam  = compute_rhat(chains_lam)
    rhat_skew = compute_rhat(chains_skew)
    @printf("    %-24s  R-hat λ=%.4f  R-hat Skew=%.4f  %s\n",
            label, rhat_lam, rhat_skew,
            (rhat_lam < 1.1 && rhat_skew < 1.1) ? "[OK]" : "[NOT CONVERGED]")
end

# Density plots
p3 = plot(title="Posterior of mean λ  [SpatialDelta sim]",
          xlabel="mean λ", ylabel="Density", legend=:topright, size=(700,450))
vline!(p3, [mean(true_lambda_s)], color=:black, linestyle=:dash, label="true")
for (ci, (_, label)) in enumerate(kappa0_configs)
    pooled = vcat([results_s[label][c]["mean_lambda"] for c in 1:NUM_CHAINS]...)
    plot_density!(p3, pooled, label, colors_kappa[ci])
end
savefig(p3, joinpath(@__DIR__, "output", "phase2b", "spatial_sim_lambda.png"))

p4 = plot(title="Posterior of mean Skewness  [SpatialDelta sim]",
          xlabel="mean Skewness", ylabel="Density", legend=:topright, size=(700,450))
vline!(p4, [true_skew_s], color=:black, linestyle=:dash, label="true")
for (ci, (_, label)) in enumerate(kappa0_configs)
    pooled = vcat([results_s[label][c]["mean_skewness"] for c in 1:NUM_CHAINS]...)
    plot_density!(p4, pooled, label, colors_kappa[ci])
end
savefig(p4, joinpath(@__DIR__, "output", "phase2b", "spatial_sim_skewness.png"))

# Trace plots
sp_plots = []
for (_, label) in kappa0_configs
    pt = plot(title=label, xlabel="Iteration", ylabel="mean λ", legend=:topright, size=(700,300))
    for cid in 1:NUM_CHAINS
        plot!(pt, results_s[label][cid]["mean_lambda"],
              label="Chain $cid", color=trace_colors[cid], linewidth=0.8, alpha=0.8)
    end
    push!(sp_plots, pt)
end
sp_combined = plot(sp_plots..., layout=(length(kappa0_configs), 1),
                   size=(800, 300*length(kappa0_configs)))
savefig(sp_combined, joinpath(@__DIR__, "output", "phase2b", "spatial_sim_trace.png"))

println("  Saved spatial sim plots.")

# ============================================================
# Summary table
# ============================================================
println("\n=== Phase 2b Summary: posterior mean ± std, RMSE, R-hat vs true  [4 chains pooled] ===")

println("\n[TemporalDelta simulation]")
@printf("  true mean λ        = %.4f\n", mean(true_lambda_t))
@printf("  true mean Skewness = %.4f\n", true_skew_t)
println("  " * "-"^90)
println("  Config                    | mean λ ± std        | RMSE(λ)  | mean Skew ± std     | RMSE(Skew) | R-hat(λ) R-hat(Skew)")
println("  " * "-"^90)
for (_, label) in kappa0_configs
    pooled_lam  = vcat([results_t[label][c]["mean_lambda"]   for c in 1:NUM_CHAINS]...)
    pooled_skew = vcat([results_t[label][c]["mean_skewness"] for c in 1:NUM_CHAINS]...)
    chains_lam  = [results_t[label][c]["mean_lambda"]   for c in 1:NUM_CHAINS]
    chains_skew = [results_t[label][c]["mean_skewness"] for c in 1:NUM_CHAINS]
    rhat_lam  = compute_rhat(chains_lam)
    rhat_skew = compute_rhat(chains_skew)
    rmse_lam  = sqrt(mean((pooled_lam  .- mean(true_lambda_t)) .^ 2))
    rmse_skew = sqrt(mean((pooled_skew .- true_skew_t)         .^ 2))
    @printf("  %-26s| %7.4f ± %6.4f   | %8.4f | %7.4f ± %6.4f  | %10.4f | %.3f     %.3f\n",
            label, mean(pooled_lam), std(pooled_lam), rmse_lam,
            mean(pooled_skew), std(pooled_skew), rmse_skew,
            rhat_lam, rhat_skew)
end

println("\n[SpatialDelta simulation]")
@printf("  true mean λ        = %.4f\n", mean(true_lambda_s))
@printf("  true mean Skewness = %.4f\n", true_skew_s)
println("  " * "-"^90)
println("  Config                    | mean λ ± std        | RMSE(λ)  | mean Skew ± std     | RMSE(Skew) | R-hat(λ) R-hat(Skew)")
println("  " * "-"^90)
for (_, label) in kappa0_configs
    pooled_lam  = vcat([results_s[label][c]["mean_lambda"]   for c in 1:NUM_CHAINS]...)
    pooled_skew = vcat([results_s[label][c]["mean_skewness"] for c in 1:NUM_CHAINS]...)
    chains_lam  = [results_s[label][c]["mean_lambda"]   for c in 1:NUM_CHAINS]
    chains_skew = [results_s[label][c]["mean_skewness"] for c in 1:NUM_CHAINS]
    rhat_lam  = compute_rhat(chains_lam)
    rhat_skew = compute_rhat(chains_skew)
    rmse_lam  = sqrt(mean((pooled_lam  .- mean(true_lambda_s)) .^ 2))
    rmse_skew = sqrt(mean((pooled_skew .- true_skew_s)         .^ 2))
    @printf("  %-26s| %7.4f ± %6.4f   | %8.4f | %7.4f ± %6.4f  | %10.4f | %.3f     %.3f\n",
            label, mean(pooled_lam), std(pooled_lam), rmse_lam,
            mean(pooled_skew), std(pooled_skew), rmse_skew,
            rhat_lam, rhat_skew)
end

println("\nPhase 2b complete. Results saved to test/prior_sensitivity/output/phase2b/")
