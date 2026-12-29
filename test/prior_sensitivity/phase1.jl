using Pkg
Pkg.activate(".")
using Distributions, LinearAlgebra, Plots, Statistics, Random, Printf, StatsBase

# --- Inline helpers (from functions_for_test.jl and utils.jl) ---
function generate_grid_adjacency(N)
    n = N * N
    A = zeros(Int, n, n)
    for row in 1:N, col in 1:N
        cur = (row-1)*N + col
        row > 1 && (nb = (row-2)*N+col;  A[cur,nb]=1; A[nb,cur]=1)
        row < N && (nb = row*N+col;       A[cur,nb]=1; A[nb,cur]=1)
        col > 1 && (nb = (row-1)*N+col-1; A[cur,nb]=1; A[nb,cur]=1)
        col < N && (nb = (row-1)*N+col+1; A[cur,nb]=1; A[nb,cur]=1)
    end
    return A
end

function create_D(N, a)
    M = zeros(Float64, N, N)
    for i in 1:N
        M[i,i] = (i < N) ? (1 + a^2) : 1.0
        i > 1 && (M[i,i-1] = -a)
        i < N && (M[i,i+1] = -a)
    end
    return M
end

Random.seed!(42)

# --- Model parameters (simulation setting) ---
T       = 50
K       = 25   # 5×5 grid
tau2    = 1.0
rhoT    = 0.5
rhoS    = 0.5
W_raw   = generate_grid_adjacency(5)   # 0/1 adjacency (unnormalized), K×K

# Row-normalize W for the CAR model (matching what postsampler uses internally)
# Note: postsampler uses Diagonal(sum(W,2)) - W directly, so we pass W_raw as-is
W = Float64.(W_raw)

# --- Precompute fixed spatial/temporal quantities ---
Q       = Symmetric(rhoS * (Diagonal(vec(sum(W, dims=2))) - W) + (1 - rhoS) * I(K))
Omega   = tau2 * inv(Q)
Omega_s = sqrt(Symmetric(Omega))        # K×K symmetric square root
D       = Symmetric(create_D(T, rhoT))
invD    = inv(D)
invD_c  = Matrix(cholesky(Symmetric(invD)).L)  # T×T lower Cholesky of D⁻¹
b       = sqrt(2 / pi)
sigma_ii = diag(invD) * diag(Omega)'    # T×K

# --- Skewness from a delta vector ---
function mean_skewness_temporal(lambda_vec::Vector{Float64})
    delta_vec = lambda_vec ./ sqrt.(1 .+ lambda_vec .^ 2)
    # clamp to avoid numerical issues near ±1
    delta_vec = clamp.(delta_vec, -0.9999, 0.9999)
    gamma_vec = 1 ./ sqrt.(1 .- b^2 .* delta_vec .^ 2)
    A = repeat(reshape(gamma_vec .* delta_vec, T, 1), 1, K)   # T×K
    num3 = (invD_c .^ 3) * ((A .^ 3) * (Omega_s .^ 3))
    skew = b * (2b^2 - 1) .* num3 ./ sigma_ii .^ 1.5
    return mean(skew)
end

function mean_skewness_spatial(lambda_vec::Vector{Float64})
    delta_vec = lambda_vec ./ sqrt.(1 .+ lambda_vec .^ 2)
    delta_vec = clamp.(delta_vec, -0.9999, 0.9999)
    gamma_vec = 1 ./ sqrt.(1 .- b^2 .* delta_vec .^ 2)
    A = repeat(reshape(gamma_vec .* delta_vec, 1, K), T, 1)   # T×K
    num3 = (invD_c .^ 3) * ((A .^ 3) * (Omega_s .^ 3))
    skew = b * (2b^2 - 1) .* num3 ./ sigma_ii .^ 1.5
    return mean(skew)
end

# --- Prior configurations ---
mus    = [0.0, 1.0, 2.0]
sigmas = [0.5, 1.0, 2.0]
N_draw = 5000   # draws per configuration

configs = [(mu, sigma) for mu in mus for sigma in sigmas]
labels  = ["μ=$(mu), σ=$(sigma)" for (mu, sigma) in configs]

# --- Sample lambda and compute skewness ---
println("Sampling lambda and computing skewness for Phase 1 ...")

lambda_draws     = [rand(Normal(mu, sigma), N_draw) for (mu, sigma) in configs]
skew_temporal    = Vector{Vector{Float64}}(undef, length(configs))
skew_spatial     = Vector{Vector{Float64}}(undef, length(configs))

for (i, (mu, sigma)) in enumerate(configs)
    println("  Config $i/$(length(configs)): μ=$(mu), σ=$(sigma)")
    st = Float64[]
    ss = Float64[]
    for n in 1:N_draw
        lam_t = rand(Normal(mu, sigma), T)
        lam_s = rand(Normal(mu, sigma), K)
        push!(st, mean_skewness_temporal(lam_t))
        push!(ss, mean_skewness_spatial(lam_s))
    end
    skew_temporal[i] = st
    skew_spatial[i]  = ss
end

# --- Plot helper ---
mkpath("/tmp/prior_sensitivity_results/phase1")

# Color by sigma, linestyle by mu
colors     = [:blue, :red, :green]
linestyles = [:solid, :dash, :dot]

function make_density_plot(data_list, labels, title_str, xlabel_str)
    p = plot(title=title_str, xlabel=xlabel_str, ylabel="Density", legend=:topright, size=(800, 500))
    for (i, (dat, lab)) in enumerate(zip(data_list, labels))
        mu_idx    = (i - 1) ÷ length(sigmas) + 1
        sigma_idx = (i - 1) % length(sigmas) + 1
        # approximate density via histogram normalization
        h = fit(Histogram, dat, nbins=60)
        edges = collect(h.edges[1])
        mids  = (edges[1:end-1] .+ edges[2:end]) ./ 2
        dens  = h.weights ./ (sum(h.weights) * (edges[2] - edges[1]))
        plot!(p, mids, dens,
              label=lab,
              color=colors[sigma_idx],
              linestyle=linestyles[mu_idx],
              linewidth=2)
    end
    return p
end

# --- Fig 1: lambda distribution ---
p_lambda = make_density_plot(lambda_draws, labels, "Prior distribution of λ  [Normal(μ, σ)]", "λ")
savefig(p_lambda, "/tmp/prior_sensitivity_results/phase1/lambda_prior.png")
println("Saved lambda_prior.png")

# --- Fig 2: mean skewness (Temporal) ---
p_skew_t = make_density_plot(skew_temporal, labels, "Prior predictive: mean Skewness [TemporalDelta]", "Mean Skewness")
savefig(p_skew_t, "/tmp/prior_sensitivity_results/phase1/skewness_temporal.png")
println("Saved skewness_temporal.png")

# --- Fig 3: mean skewness (Spatial) ---
p_skew_s = make_density_plot(skew_spatial, labels, "Prior predictive: mean Skewness [SpatialDelta]", "Mean Skewness")
savefig(p_skew_s, "/tmp/prior_sensitivity_results/phase1/skewness_spatial.png")
println("Saved skewness_spatial.png")

# --- Summary table ---
println("\n=== Summary: Prior predictive mean ± std ===")
println("Config                      | λ mean±std         | Skew(T) mean±std    | Skew(S) mean±std")
println("-"^90)
for (i, lab) in enumerate(labels)
    lam = lambda_draws[i]
    st  = skew_temporal[i]
    ss  = skew_spatial[i]
    @printf("%-28s | %7.3f ± %6.3f   | %7.4f ± %6.4f   | %7.4f ± %6.4f\n",
            lab, mean(lam), std(lam), mean(st), std(st), mean(ss), std(ss))
end

println("\nPhase 1 complete. Plots saved to /tmp/prior_sensitivity_results/phase1/")
