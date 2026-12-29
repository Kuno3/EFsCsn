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

lam_fixed = to_lambda.(s_fixed["delta"])   # (N,)
lam_tl    = to_lambda.(s_tl["delta"])      # (N, T)
lam_sl    = to_lambda.(s_sl["delta"])      # (N, K)

T     = size(lam_tl, 2)   # 15
K     = size(lam_sl, 2)   # 48
years = collect(1970:1984)

# ── Panel 1: Fixed — histogram ────────────────────────────────
p1 = histogram(lam_fixed,
    bins         = range(-10, 10, length=41),
    xlabel       = "λ",
    ylabel       = "Frequency",
    title        = "",
    xlims        = (-10, 10),
    legend       = false,
    color        = :steelblue,
    alpha        = 0.7,
    left_margin  = 12mm,
    bottom_margin = 8mm,
    top_margin   = 3mm,
)
savefig(p1, joinpath(out_dir, "plot_lambda_fixed.png"))
println("Saved: plot_lambda_fixed.png")

# ── Panel 2: TL — time series with 95% CI ribbon ──────────────
tl_mean = vec(mean(lam_tl, dims=1))
tl_lo   = vec(mapslices(v -> quantile(v, 0.025), lam_tl, dims=1))
tl_hi   = vec(mapslices(v -> quantile(v, 0.975), lam_tl, dims=1))

p2 = plot(years, tl_mean,
    ribbon      = (tl_mean .- tl_lo, tl_hi .- tl_mean),
    fillalpha   = 0.3,
    color       = :darkorange,
    linewidth   = 2,
    marker      = :circle,
    markersize  = 5,
    xlabel      = "Year",
    ylabel      = "λ",
    title       = "",
    legend      = false,
    xticks      = years,
    xrotation   = 45,
    left_margin  = 12mm,
    bottom_margin = 10mm,
    top_margin   = 3mm,
)
hline!(p2, [0.0], color=:black, linestyle=:dash, linewidth=1, label="")
savefig(p2, joinpath(out_dir, "plot_lambda_tl.png"))
println("Saved: plot_lambda_tl.png")

# ── Panel 3: SL — sorted dot plot with 95% CI ─────────────────
sl_mean = vec(mean(lam_sl, dims=1))
sl_lo   = vec(mapslices(v -> quantile(v, 0.025), lam_sl, dims=1))
sl_hi   = vec(mapslices(v -> quantile(v, 0.975), lam_sl, dims=1))

# sort by posterior mean
idx     = sortperm(sl_mean)
sl_mean_s = sl_mean[idx]
sl_lo_s   = sl_lo[idx]
sl_hi_s   = sl_hi[idx]
xs        = 1:K

p3 = plot(legend=false, title="",
    xlabel       = "Rank (sorted by posterior mean)",
    ylabel       = "λ",
    left_margin  = 12mm,
    bottom_margin = 8mm,
    top_margin   = 3mm,
)
# CI segments
for i in 1:K
    plot!(p3, [i, i], [sl_lo_s[i], sl_hi_s[i]],
        color=:seagreen, alpha=0.4, linewidth=1.5, label="")
end
# dots
scatter!(p3, xs, sl_mean_s,
    color      = :seagreen,
    markersize = 4,
    markerstrokewidth = 0,
    label      = "",
)
hline!(p3, [0.0], color=:black, linestyle=:dash, linewidth=1, label="")
savefig(p3, joinpath(out_dir, "plot_lambda_sl.png"))
println("Saved: plot_lambda_sl.png")
