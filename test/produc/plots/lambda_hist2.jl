using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "..", ".."))
using JLD2, Plots, Statistics
const mm = Plots.mm

folder_parent = joinpath(@__DIR__, "..")
out_dir       = joinpath(folder_parent, "output_analysis")

# ── Load samples ──────────────────────────────────────────────
s_fixed = JLD2.load(joinpath(folder_parent, "output/fixeddeltapostsampler/samples.jld2"))["lagged_results"]
s_tl    = JLD2.load(joinpath(folder_parent, "output/temporaldeltapostsampler/samples.jld2"))["lagged_results"]
s_sl    = JLD2.load(joinpath(folder_parent, "output/spatialdeltapostsampler/samples.jld2"))["lagged_results"]

to_lambda(d) = d ./ sqrt.(1 .- d.^2)

lam_fixed    = to_lambda.(s_fixed["delta"])   # (N,)
lam_tl       = to_lambda.(s_tl["delta"])      # (N, T)
lam_sl       = to_lambda.(s_sl["delta"])      # (N, K)

T = size(lam_tl, 2)   # 15
K = size(lam_sl, 2)   # 48

# ── common xlims and bin edges ────────────────────────────────
xl   = (-10.0, 10.0)
bins = range(xl[1], xl[2], length=41)  # 40 bins of width 0.5

# ── Panel 1: Fixed — single histogram ─────────────────────────
p1 = histogram(lam_fixed,
    bins         = bins,
    xlabel       = "λ",
    ylabel       = "Frequency",
    title        = "",
    xlims        = xl,
    legend       = false,
    color        = :steelblue,
    alpha        = 0.7,
    left_margin  = 10mm,
    bottom_margin = 8mm,
    top_margin   = 3mm,
)
savefig(p1, joinpath(out_dir, "plot_lambda_fixed.png"))
println("Saved: plot_lambda_fixed.png")

# ── Panel 2: TL — overlapping histograms per year ─────────────
years = 1970:1984
colors_tl = palette(:viridis, T)

p2 = plot(
    xlabel       = "λ",
    ylabel       = "Frequency",
    title        = "",
    xlims        = xl,
    legend       = false,
    left_margin  = 10mm,
    bottom_margin = 8mm,
    top_margin   = 3mm,
)
for t in 1:T
    histogram!(p2, lam_tl[:, t],
        bins  = bins,
        alpha = 0.3,
        color = colors_tl[t],
        label = string(years[t]),
    )
end
savefig(p2, joinpath(out_dir, "plot_lambda_tl.png"))
println("Saved: plot_lambda_tl.png")

# ── Panel 3: SL — overlapping histograms per state ────────────
colors_sl = palette(:rainbow, K)

p3 = plot(
    xlabel       = "λ",
    ylabel       = "Frequency",
    title        = "",
    xlims        = xl,
    legend       = false,
    left_margin  = 10mm,
    bottom_margin = 8mm,
    top_margin   = 3mm,
)
for k in 1:K
    histogram!(p3, lam_sl[:, k],
        bins  = bins,
        alpha = 0.2,
        color = colors_sl[k],
        label = string(k),
    )
end
savefig(p3, joinpath(out_dir, "plot_lambda_sl.png"))
println("Saved: plot_lambda_sl.png")
