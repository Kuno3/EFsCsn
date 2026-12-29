using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))
using Distributions, LinearAlgebra, Plots, Statistics, Random, JLD2, CSV, DataFrames, ProgressMeter, Printf, YAML, StatsBase
using EFsCsn
include(joinpath(@__DIR__, "..", "functions_for_test.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "utils.jl"))

mkpath(joinpath(@__DIR__, "output", "phase2"))

# ============================================================
# Custom sampling loops with parameterised kappa0
# ============================================================

function mu_nu2_temporal(delta::Vector{Float64}, kappa0::Float64)
    lambda = delta ./ sqrt.(1 .- delta .^ 2)
    n      = length(lambda)
    a_n    = 1 + 0.5 * n
    b_n    = 0.01 + 0.5 * sum((lambda .- mean(lambda)) .^ 2) +
             0.5 * kappa0 * n / (n + kappa0) * mean(lambda) ^ 2
    nu2    = rand(InverseGamma(a_n, b_n))
    mu     = rand(Normal(n / (n + kappa0) * mean(lambda), sqrt(nu2 / (n + kappa0))))
    return mu, nu2
end

function mu_nu2_spatial(delta::Vector{Float64}, kappa0::Float64)
    lambda = delta ./ sqrt.(1 .- delta .^ 2)
    n      = length(lambda)
    a_n    = 1 + 0.5 * n
    b_n    = 0.01 + 0.5 * sum((lambda .- mean(lambda)) .^ 2) +
             0.5 * kappa0 * n / (n + kappa0) * mean(lambda) ^ 2
    nu2    = rand(InverseGamma(a_n, b_n))
    mu     = rand(Normal(n / (n + kappa0) * mean(lambda), sqrt(nu2 / (n + kappa0))))
    return mu, nu2
end

function run_temporal_sampling(sampler, num_sample, burn_in, thinning,
                                delta_prop_scale, tau2_prop_scale, rhoS_prop_scale,
                                kappa0;
                                theta_init=nothing, alpha_init=nothing,
                                beta_init=nothing, sigma2_init=nothing,
                                rhoT_init=nothing, delta_init=nothing,
                                tau2_init=nothing, rhoS_init=nothing,
                                mu_delta_init=nothing, nu2_delta_init=nothing)
    rhoS_ps = (1 - rhoS_prop_scale^2) / rhoS_prop_scale^2
    theta    = isnothing(theta_init)    ? zeros(sampler.T, sampler.K)  : theta_init
    alpha    = isnothing(alpha_init)    ? zeros(sampler.T, sampler.K)  : alpha_init
    beta     = isnothing(beta_init)     ? zeros(sampler.dim)           : beta_init
    sigma2   = isnothing(sigma2_init)   ? 1.0   : sigma2_init
    rhoT     = isnothing(rhoT_init)     ? 0.5   : rhoT_init
    delta    = isnothing(delta_init)    ? zeros(sampler.T) : delta_init
    tau2     = isnothing(tau2_init)     ? 1.0   : tau2_init
    rhoS     = isnothing(rhoS_init)     ? 0.5   : rhoS_init
    mu_d     = isnothing(mu_delta_init) ? 0.0   : mu_delta_init
    nu2_d    = isnothing(nu2_delta_init) ? 1.0   : nu2_delta_init
    lp       = -Inf

    delta_s  = zeros(num_sample, sampler.T)
    tau2_s   = zeros(num_sample)
    rhoT_s   = zeros(num_sample)
    rhoS_s   = zeros(num_sample)
    mu_d_s   = zeros(num_sample)
    nu2_d_s  = zeros(num_sample)

    for _ in 1:burn_in
        EFsCsn.alpha_sampler!(alpha, sampler, theta, rhoT, delta, tau2, rhoS)
        EFsCsn.theta_sampler!(theta, sampler, alpha, beta, sigma2, rhoT, delta, tau2, rhoS)
        beta   = EFsCsn.beta_sampler(sampler, theta, sigma2)
        sigma2 = EFsCsn.sigma2_sampler(sampler, theta, beta)
        rhoT   = EFsCsn.rhoT_sampler(sampler, theta, alpha, delta, tau2, rhoS)
        EFsCsn.delta_sampler!(delta, sampler, theta, alpha, rhoT, tau2, rhoS, mu_d, nu2_d, delta_prop_scale)
        tau2, lp = EFsCsn.tau2_sampler(sampler, theta, alpha, rhoT, delta, tau2, rhoS, tau2_prop_scale)
        rhoS, lp = EFsCsn.rhoS_sampler(sampler, theta, alpha, rhoT, delta, tau2, rhoS, rhoS_ps, lp)
        mu_d, nu2_d = mu_nu2_temporal(delta, kappa0)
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
            mu_d, nu2_d = mu_nu2_temporal(delta, kappa0)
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

function run_spatial_sampling(sampler, num_sample, burn_in, thinning,
                               delta_prop_scale, tau2_prop_scale, rhoS_prop_scale,
                               kappa0;
                               theta_init=nothing, alpha_init=nothing,
                               beta_init=nothing, sigma2_init=nothing,
                               rhoT_init=nothing, delta_init=nothing,
                               tau2_init=nothing, rhoS_init=nothing,
                               mu_delta_init=nothing, nu2_delta_init=nothing)
    rhoS_ps = (1 - rhoS_prop_scale^2) / rhoS_prop_scale^2
    theta    = isnothing(theta_init)    ? zeros(sampler.T, sampler.K)  : theta_init
    alpha    = isnothing(alpha_init)    ? zeros(sampler.T, sampler.K)  : alpha_init
    beta     = isnothing(beta_init)     ? zeros(sampler.dim)           : beta_init
    sigma2   = isnothing(sigma2_init)   ? 1.0   : sigma2_init
    rhoT     = isnothing(rhoT_init)     ? 0.5   : rhoT_init
    delta    = isnothing(delta_init)    ? zeros(sampler.K) : delta_init
    tau2     = isnothing(tau2_init)     ? 1.0   : tau2_init
    rhoS     = isnothing(rhoS_init)     ? 0.5   : rhoS_init
    mu_d     = isnothing(mu_delta_init) ? 0.0   : mu_delta_init
    nu2_d    = isnothing(nu2_delta_init) ? 1.0   : nu2_delta_init
    lp       = -Inf

    delta_s  = zeros(num_sample, sampler.K)
    tau2_s   = zeros(num_sample)
    rhoT_s   = zeros(num_sample)
    rhoS_s   = zeros(num_sample)
    mu_d_s   = zeros(num_sample)
    nu2_d_s  = zeros(num_sample)

    for _ in 1:burn_in
        EFsCsn.alpha_sampler!(alpha, sampler, theta, rhoT, delta, tau2, rhoS)
        EFsCsn.theta_sampler!(theta, sampler, alpha, beta, sigma2, rhoT, delta, tau2, rhoS)
        beta   = EFsCsn.beta_sampler(sampler, theta, sigma2)
        sigma2 = EFsCsn.sigma2_sampler(sampler, theta, beta)
        rhoT   = EFsCsn.rhoT_sampler(sampler, theta, alpha, delta, tau2, rhoS)
        EFsCsn.delta_sampler!(delta, sampler, theta, alpha, rhoT, tau2, rhoS, mu_d, nu2_d, delta_prop_scale)
        tau2, lp = EFsCsn.tau2_sampler(sampler, theta, alpha, rhoT, delta, tau2, rhoS, tau2_prop_scale)
        rhoS, lp = EFsCsn.rhoS_sampler(sampler, theta, alpha, rhoT, delta, tau2, rhoS, rhoS_ps, lp)
        mu_d, nu2_d = mu_nu2_spatial(delta, kappa0)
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
            mu_d, nu2_d = mu_nu2_spatial(delta, kappa0)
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
            delta_vec = delta_mat[i, :]           # T-vector
            gamma_vec = 1 ./ sqrt.(1 .- b_const^2 .* delta_vec .^ 2)
            A = repeat(reshape(gamma_vec .* delta_vec, T, 1), 1, K)
        else
            delta_vec = delta_mat[i, :]           # K-vector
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
# Data loading helpers
# ============================================================
function load_sim_data(folder, setting_path)
    setting = YAML.load(open(setting_path))
    T_use = setting["T"]   # use only first T rows (y.csv has T+T_future rows)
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
# kappa0 settings
# ============================================================
kappa0_configs = [(0.01, "Base (κ₀=0.01)"), (0.1, "H-A (κ₀=0.1)"), (1.0, "H-B (κ₀=1.0)")]
colors_kappa   = [:blue, :orange, :red]
num_sample     = 1000
burn_in        = 1000
thinning       = 30

# ============================================================
# --- TemporalDelta simulation ---
# ============================================================
println("\n===== TemporalDelta Simulator (output/1) =====")
sim_folder_t = joinpath(@__DIR__, "..", "temporaldeltasimulator", "output", "1")
setting_path_t = joinpath(@__DIR__, "..", "temporaldeltasimulator", "setting.yaml")
y_t, W_t, T_t, K_t, feat_t, true_t = load_sim_data(sim_folder_t, setting_path_t)

# Load existing Base result as init
ref_t = JLD2.load(joinpath(sim_folder_t, "temporaldeltapostsampler/samples.jld2"))["lagged_results"]

# True lambda (temporal: T-vector, truncate to T since simulator saves T+T_future elements)
true_lambda_t = true_t["delta"][1:T_t] ./ sqrt.(1 .- true_t["delta"][1:T_t] .^ 2)

sampler_t = TemporalDeltaPostSampler(y_t, W_t, feat_t)

# Fetch proposal scales from existing log (use setting.yaml defaults as fallback)
setting_t = YAML.load(open(joinpath(@__DIR__, "..", "temporaldeltasimulator", "setting.yaml")))
delta_ps_t  = 0.05
tau2_ps_t   = 0.003
rhoS_ps_t   = 0.1

results_t = Dict()
for (kappa0, label) in kappa0_configs
    println("\n  Running $label ...")
    res = run_temporal_sampling(
        sampler_t, num_sample, burn_in, thinning,
        delta_ps_t, tau2_ps_t, rhoS_ps_t, kappa0;
        theta_init    = ref_t["theta"][end, :, :],
        alpha_init    = ref_t["alpha"][end, :, :],
        beta_init     = ref_t["beta"][end, :],
        sigma2_init   = ref_t["sigma2"][end],
        rhoT_init     = ref_t["rhoT"][end],
        delta_init    = ref_t["delta"][end, :],
        tau2_init     = ref_t["tau2"][end],
        rhoS_init     = ref_t["rhoS"][end],
        mu_delta_init = ref_t["mu_delta"][end],
        nu2_delta_init= ref_t["nu2_delta"][end]
    )
    res["mean_lambda"] = vec(mean(res["delta"] ./ sqrt.(1 .- res["delta"] .^ 2), dims=2))
    res["mean_skewness"] = compute_mean_skewness(
        res["delta"], res["tau2"], res["rhoT"], res["rhoS"], W_t, T_t, K_t, "temporal")
    results_t[label] = res
end

# --- Plot: mean lambda posterior (TemporalDelta simulation) ---
p1 = plot(title="Posterior of mean λ  [TemporalDelta sim]",
          xlabel="mean λ", ylabel="Density", legend=:topright, size=(700, 450))
vline!(p1, [mean(true_lambda_t)], color=:black, linestyle=:dash, label="true mean λ")
for (ci, (kappa0, label)) in enumerate(kappa0_configs)
    dat = results_t[label]["mean_lambda"]
    h   = fit(StatsBase.Histogram, dat, nbins=40)
    edges = collect(h.edges[1])
    mids  = (edges[1:end-1] .+ edges[2:end]) ./ 2
    dens  = h.weights ./ (sum(h.weights) * (edges[2] - edges[1]))
    plot!(p1, mids, dens, label=label, color=colors_kappa[ci], linewidth=2)
end
savefig(p1, joinpath(@__DIR__, "output", "phase2", "temporal_sim_lambda.png"))

# --- Plot: mean skewness posterior (TemporalDelta simulation) ---
# True skewness
true_delta_t  = true_t["delta"]
true_tau2_t   = true_t["tau2"]
true_rhoT_t   = true_t["rhoT"]
true_rhoS_t   = true_t["rhoS"]
true_skew_t   = compute_mean_skewness(
    reshape(true_delta_t[1:T_t], 1, :), [true_tau2_t], [true_rhoT_t], [true_rhoS_t],
    W_t, T_t, K_t, "temporal")[1]

p2 = plot(title="Posterior of mean Skewness  [TemporalDelta sim]",
          xlabel="mean Skewness", ylabel="Density", legend=:topright, size=(700, 450))
vline!(p2, [true_skew_t], color=:black, linestyle=:dash, label="true mean Skewness")
for (ci, (kappa0, label)) in enumerate(kappa0_configs)
    dat = results_t[label]["mean_skewness"]
    h   = fit(StatsBase.Histogram, dat, nbins=40)
    edges = collect(h.edges[1])
    mids  = (edges[1:end-1] .+ edges[2:end]) ./ 2
    dens  = h.weights ./ (sum(h.weights) * (edges[2] - edges[1]))
    plot!(p2, mids, dens, label=label, color=colors_kappa[ci], linewidth=2)
end
savefig(p2, joinpath(@__DIR__, "output", "phase2", "temporal_sim_skewness.png"))
println("Saved temporal sim plots.")

# ============================================================
# --- SpatialDelta simulation ---
# ============================================================
println("\n===== SpatialDelta Simulator (output/1) =====")
sim_folder_s = joinpath(@__DIR__, "..", "spatialdeltasimulator", "output", "1")
setting_path_s = joinpath(@__DIR__, "..", "spatialdeltasimulator", "setting.yaml")
y_s, W_s, T_s, K_s, feat_s, true_s = load_sim_data(sim_folder_s, setting_path_s)

ref_s = JLD2.load(joinpath(sim_folder_s, "spatialdeltapostsampler/samples.jld2"))["lagged_results"]
true_lambda_s = true_s["delta"] ./ sqrt.(1 .- true_s["delta"] .^ 2)

sampler_s = SpatialDeltaPostSampler(y_s, W_s, feat_s)

setting_s  = YAML.load(open(joinpath(@__DIR__, "..", "spatialdeltasimulator", "setting.yaml")))
delta_ps_s  = 0.05
tau2_ps_s   = 0.005
rhoS_ps_s   = 0.12

results_s = Dict()
for (kappa0, label) in kappa0_configs
    println("\n  Running $label ...")
    res = run_spatial_sampling(
        sampler_s, num_sample, burn_in, thinning,
        delta_ps_s, tau2_ps_s, rhoS_ps_s, kappa0;
        theta_init    = ref_s["theta"][end, :, :],
        alpha_init    = ref_s["alpha"][end, :, :],
        beta_init     = ref_s["beta"][end, :],
        sigma2_init   = ref_s["sigma2"][end],
        rhoT_init     = ref_s["rhoT"][end],
        delta_init    = ref_s["delta"][end, :],
        tau2_init     = ref_s["tau2"][end],
        rhoS_init     = ref_s["rhoS"][end],
        mu_delta_init = ref_s["mu_delta"][end],
        nu2_delta_init= ref_s["nu2_delta"][end]
    )
    res["mean_lambda"] = vec(mean(res["delta"] ./ sqrt.(1 .- res["delta"] .^ 2), dims=2))
    res["mean_skewness"] = compute_mean_skewness(
        res["delta"], res["tau2"], res["rhoT"], res["rhoS"], W_s, T_s, K_s, "spatial")
    results_s[label] = res
end

# True skewness (spatial)
true_skew_s = compute_mean_skewness(
    reshape(true_s["delta"], 1, :), [true_s["tau2"]], [true_s["rhoT"]], [true_s["rhoS"]],
    W_s, T_s, K_s, "spatial")[1]

p3 = plot(title="Posterior of mean λ  [SpatialDelta sim]",
          xlabel="mean λ", ylabel="Density", legend=:topright, size=(700, 450))
vline!(p3, [mean(true_lambda_s)], color=:black, linestyle=:dash, label="true mean λ")
for (ci, (kappa0, label)) in enumerate(kappa0_configs)
    dat = results_s[label]["mean_lambda"]
    h   = fit(StatsBase.Histogram, dat, nbins=40)
    edges = collect(h.edges[1])
    mids  = (edges[1:end-1] .+ edges[2:end]) ./ 2
    dens  = h.weights ./ (sum(h.weights) * (edges[2] - edges[1]))
    plot!(p3, mids, dens, label=label, color=colors_kappa[ci], linewidth=2)
end
savefig(p3, joinpath(@__DIR__, "output", "phase2", "spatial_sim_lambda.png"))

p4 = plot(title="Posterior of mean Skewness  [SpatialDelta sim]",
          xlabel="mean Skewness", ylabel="Density", legend=:topright, size=(700, 450))
vline!(p4, [true_skew_s], color=:black, linestyle=:dash, label="true mean Skewness")
for (ci, (kappa0, label)) in enumerate(kappa0_configs)
    dat = results_s[label]["mean_skewness"]
    h   = fit(StatsBase.Histogram, dat, nbins=40)
    edges = collect(h.edges[1])
    mids  = (edges[1:end-1] .+ edges[2:end]) ./ 2
    dens  = h.weights ./ (sum(h.weights) * (edges[2] - edges[1]))
    plot!(p4, mids, dens, label=label, color=colors_kappa[ci], linewidth=2)
end
savefig(p4, joinpath(@__DIR__, "output", "phase2", "spatial_sim_skewness.png"))
println("Saved spatial sim plots.")

# ============================================================
# Summary table
# ============================================================
println("\n=== Phase 2 Summary: posterior mean ± std vs true ===")
println("\n[TemporalDelta simulation]")
println("  true mean λ       = $(round(mean(true_lambda_t), digits=4))")
println("  true mean Skewness = $(round(true_skew_t, digits=4))")
for (_, label) in kappa0_configs
    ml = results_t[label]["mean_lambda"]
    ms = results_t[label]["mean_skewness"]
    @printf("  %-22s: λ = %.4f ± %.4f  |  Skew = %.4f ± %.4f\n",
            label, mean(ml), std(ml), mean(ms), std(ms))
end

println("\n[SpatialDelta simulation]")
println("  true mean λ       = $(round(mean(true_lambda_s), digits=4))")
println("  true mean Skewness = $(round(true_skew_s, digits=4))")
for (_, label) in kappa0_configs
    ml = results_s[label]["mean_lambda"]
    ms = results_s[label]["mean_skewness"]
    @printf("  %-22s: λ = %.4f ± %.4f  |  Skew = %.4f ± %.4f\n",
            label, mean(ml), std(ml), mean(ms), std(ms))
end

println("\nPhase 2 complete. Plots saved to test/prior_sensitivity/output/phase2/")
