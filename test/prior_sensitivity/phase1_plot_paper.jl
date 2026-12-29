using Pkg
Pkg.activate(".")
using Distributions, LinearAlgebra, Plots, Statistics, Random, StatsBase, Printf

# --- Grid / matrix helpers ---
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

T    = 50
K    = 25
tau2 = 1.0
rhoT = 0.5
rhoS = 0.5
W    = Float64.(generate_grid_adjacency(5))

Q      = Symmetric(rhoS * (Diagonal(vec(sum(W, dims=2))) - W) + (1 - rhoS) * I(K))
Omega  = tau2 * inv(Q)
Omega_s = sqrt(Symmetric(Omega))
D      = Symmetric(create_D(T, rhoT))
invD   = inv(D)
invD_c = Matrix(cholesky(Symmetric(invD)).L)
b      = sqrt(2 / pi)
sigma_ii = diag(invD) * diag(Omega)'

function mean_skewness_temporal(lambda_vec)
    dv = clamp.(lambda_vec ./ sqrt.(1 .+ lambda_vec .^ 2), -0.9999, 0.9999)
    gv = 1 ./ sqrt.(1 .- b^2 .* dv .^ 2)
    A  = repeat(reshape(gv .* dv, T, 1), 1, K)
    num3 = (invD_c .^ 3) * ((A .^ 3) * (Omega_s .^ 3))
    return mean(b * (2b^2 - 1) .* num3 ./ sigma_ii .^ 1.5)
end

function mean_skewness_spatial(lambda_vec)
    dv = clamp.(lambda_vec ./ sqrt.(1 .+ lambda_vec .^ 2), -0.9999, 0.9999)
    gv = 1 ./ sqrt.(1 .- b^2 .* dv .^ 2)
    A  = repeat(reshape(gv .* dv, 1, K), T, 1)
    num3 = (invD_c .^ 3) * ((A .^ 3) * (Omega_s .^ 3))
    return mean(b * (2b^2 - 1) .* num3 ./ sigma_ii .^ 1.5)
end

# --- Configurations ---
mus    = [0.0, 1.0, 2.0]
sigmas = [0.5, 1.0, 2.0]
N_draw = 5000

configs = [(mu, sigma) for mu in mus for sigma in sigmas]

println("Sampling ...")
skew_temporal = Vector{Vector{Float64}}(undef, length(configs))
skew_spatial  = Vector{Vector{Float64}}(undef, length(configs))

for (i, (mu, sigma)) in enumerate(configs)
    println("  Config $i/$(length(configs)): μ=$(mu), σ=$(sigma)")
    st, ss = Float64[], Float64[]
    for _ in 1:N_draw
        push!(st, mean_skewness_temporal(rand(Normal(mu, sigma), T)))
        push!(ss, mean_skewness_spatial(rand(Normal(mu, sigma), K)))
    end
    skew_temporal[i] = st
    skew_spatial[i]  = ss
end

# --- Plot settings ---
# color by mu (3 levels), linestyle by sigma (3 levels)
mu_colors  = [:steelblue, :firebrick, :forestgreen]
sig_styles = [:solid, :dash, :dot]
sig_labels = ["0.5", "1.0", "2.0"]
mu_labels  = ["0", "1", "2"]
lw = 2.0

function add_kde_curve!(p, data, color, lstyle, lab)
    h = fit(Histogram, data, nbins=80)
    edges = collect(h.edges[1])
    mids  = (edges[1:end-1] .+ edges[2:end]) ./ 2
    dens  = h.weights ./ (sum(h.weights) * (edges[2] - edges[1]))
    # smooth with a simple moving average (window=5)
    w = 5
    dens_s = [mean(dens[max(1,i-w÷2):min(end,i+w÷2)]) for i in 1:length(dens)]
    plot!(p, mids, dens_s; label=lab, color=color, linestyle=lstyle, linewidth=lw)
end

# ---- TL (TemporalDelta) ----
pt = plot(
    xlabel = "Mean Skewness",
    ylabel = "Density",
    title  = "TL model",
    legend = :topright,
    size   = (520, 380),
    titlefontsize  = 13,
    guidefontsize  = 11,
    tickfontsize   = 9,
    legendfontsize = 8,
    grid   = false,
    framestyle = :box,
)
for (i, (mu, sigma)) in enumerate(configs)
    mu_idx  = findfirst(==(mu),    mus)
    sig_idx = findfirst(==(sigma), sigmas)
    lab = (sig_idx == 1) ? "μ₀=$(mu_labels[mu_idx])" : ""
    add_kde_curve!(pt, skew_temporal[i],
                   mu_colors[mu_idx], sig_styles[sig_idx], lab)
end
# dummy entries for sigma legend
for (j, sl) in enumerate(sig_labels)
    plot!(pt, [NaN], [NaN]; label="σ₀=$sl", color=:gray,
          linestyle=sig_styles[j], linewidth=lw)
end

# ---- SL (SpatialDelta) ----
ps = plot(
    xlabel = "Mean Skewness",
    ylabel = "Density",
    title  = "SL model",
    legend = :topright,
    size   = (520, 380),
    titlefontsize  = 13,
    guidefontsize  = 11,
    tickfontsize   = 9,
    legendfontsize = 8,
    grid   = false,
    framestyle = :box,
)
for (i, (mu, sigma)) in enumerate(configs)
    mu_idx  = findfirst(==(mu),    mus)
    sig_idx = findfirst(==(sigma), sigmas)
    lab = (sig_idx == 1) ? "μ₀=$(mu_labels[mu_idx])" : ""
    add_kde_curve!(ps, skew_spatial[i],
                   mu_colors[mu_idx], sig_styles[sig_idx], lab)
end
for (j, sl) in enumerate(sig_labels)
    plot!(ps, [NaN], [NaN]; label="σ₀=$sl", color=:gray,
          linestyle=sig_styles[j], linewidth=lw)
end

# ---- Combined 1×2 figure ----
pcombined = plot(pt, ps;
    layout = (1, 2),
    size   = (1000, 400),
    left_margin  = 5Plots.mm,
    bottom_margin = 5Plots.mm,
)

mkpath("/tmp/prior_sensitivity_results/phase1")
savefig(pcombined, "/tmp/prior_sensitivity_results/phase1/skewness_TL_SL_paper.png")
println("Saved: skewness_TL_SL_paper.png")

savefig(pt, "/tmp/prior_sensitivity_results/phase1/skewness_TL_paper.png")
savefig(ps, "/tmp/prior_sensitivity_results/phase1/skewness_SL_paper.png")
println("Saved: skewness_TL_paper.png, skewness_SL_paper.png")
