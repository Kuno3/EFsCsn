using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))
using LinearAlgebra
using Distributions
using Plots

# ============================================================
# EFS-CSN probability density function (2D case)
#
# p(w) = 2^N · φ_N(w; μ_csn, Σ_csn)
#             · ∏ᵢ Φ( [D(w - μ_csn)]ᵢ / sqrt(1 - δᵢ²) )
#
# CSN parameters:
#   b      = sqrt(2/π)
#   δᵢ     = λᵢ / sqrt(1 + λᵢ²)
#   γᵢ     = 1 / sqrt(1 - b²δᵢ²)
#   μ_csn  = μ - b S Γ Δ 1_N        (S = Σ^{1/2})
#   Σ_csn  = S Γ² Sᵀ
#   D      = Δ Γ⁻¹ S⁻¹
#   Ω      = I_N - Δ²  (diagonal → CDF factorizes)
# ============================================================

# --- Two choices of matrix square root ---

"""Cholesky factor: lower-triangular L such that LLᵀ = M."""
function msqrt_chol(M::AbstractMatrix)
    return Matrix(cholesky(Symmetric(M)).L)
end

"""Symmetric matrix square root: S = V Λ^{1/2} Vᵀ (eigendecomposition)."""
function msqrt_sym(M::AbstractMatrix)
    F = eigen(Symmetric(M))
    return F.vectors * Diagonal(sqrt.(F.values)) * F.vectors'
end

# --------------------------------------------------------
"""
Compute EFS-CSN parameters given Σ^{1/2} = S explicitly.

Returns: μ_csn, Σ_csn, D, δ
"""
function efscn_params(μ::Vector, S::Matrix, λ::Vector)
    b  = sqrt(2 / π)
    δ  = λ ./ sqrt.(1 .+ λ .^ 2)
    γ  = 1 ./ sqrt.(1 .- b^2 .* δ .^ 2)

    S_inv  = inv(S)

    μ_csn = μ .- b .* (S * (γ .* δ))
    Σ_csn = Symmetric((γ .* S) * (γ .* S)')
    D     = (δ ./ γ) .* S_inv

    return μ_csn, Σ_csn, D, δ
end

"""Evaluate EFS-CSN PDF at a single point w."""
function efscn_pdf(w::Vector, μ_csn::Vector, Σ_csn::AbstractMatrix,
                   D::Matrix, δ::Vector)
    N     = length(w)
    φ     = pdf(MvNormal(μ_csn, Σ_csn), w)
    z     = D * (w .- μ_csn)
    Φ_prod = prod(cdf(Normal(), z[i] / sqrt(1 - δ[i]^2)) for i in 1:N)
    return (2.0^N) * φ * Φ_prod
end

# ============================================================
# Parameters
# ============================================================
μ = [0.0, 0.0]
Σ = [1.0 0.75; 0.75 1.0]

λ_list = [[1.0, 1.0], [1.0, 6.0], [6.0, 1.0], [6.0, 6.0]]

n_grid  = 300
x_range = range(-3, 3, length=n_grid)
y_range = range(-3, 3, length=n_grid)

# ============================================================
# Build 2×4 grid of plots
#   rows: Cholesky L  /  Symmetric sqrt
#   cols: four λ patterns
# ============================================================
sqrts = [
    ("Cholesky",     msqrt_chol(Σ)),
    ("Square root",  msqrt_sym(Σ)),
]

all_plts = Plots.Plot[]

for (label, S) in sqrts
    for λ in λ_list
        μ_c, Σ_c, D_i, δ_i = efscn_params(μ, S, λ)
        Z = [efscn_pdf([xi, yi], μ_c, Σ_c, D_i, δ_i) for yi in y_range, xi in x_range]

        fs_csn_suffix = (label == "Cholesky" && λ[1] == λ[2]) ? " (=FS-CSN)" : ""
        p = contourf(x_range, y_range, Z;
            title     = "$(label) (λ=$(λ))$(fs_csn_suffix)",
            titlefont = font(18),
            tickfontsize = 14,
            xlabel    = "", ylabel = "",
            color     = :viridis,
            linewidth = 0.3,
            levels    = 12,
            aspect_ratio = :equal,
            colorbar  = false)

        scatter!(p, [μ[1]], [μ[2]];
            label = "", color = :red,
            marker = :cross, markersize = 8, markerstrokewidth = 2)

        push!(all_plts, p)
    end
end

plt_grid = plot(all_plts...;
    layout = (2, 4),
    size   = (2200, 1100),
    margin = 8Plots.mm)

display(plt_grid)
out_dir = joinpath(@__DIR__, "output")
mkpath(out_dir)
savefig(plt_grid, joinpath(out_dir, "efscn_contour_grid.png"))
savefig(plt_grid, joinpath(out_dir, "efscn_contour_grid.pdf"))
run(`gs -dBATCH -dNOPAUSE -sDEVICE=eps2write -sOutputFile=$(joinpath(out_dir, "efscn_contour_grid.eps")) $(joinpath(out_dir, "efscn_contour_grid.pdf"))`)
println("Saved: efscn_contour_grid.png / .pdf / .eps")
