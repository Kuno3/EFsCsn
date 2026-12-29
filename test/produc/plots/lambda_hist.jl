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

# Fixed: N=4000 posterior samples of scalar lambda
lam_fixed = to_lambda.(s_fixed["delta"])          # length N

# TL: posterior mean of lambda_t for each t (T=15 values)
lam_tl_samples = to_lambda.(s_tl["delta"])        # N×T
lam_tl_means   = vec(mean(lam_tl_samples, dims=1))  # T values

# SL: posterior mean of lambda_k for each k (K=48 values)
lam_sl_samples = to_lambda.(s_sl["delta"])        # N×K
lam_sl_means   = vec(mean(lam_sl_samples, dims=1))  # K values

# ── Common x-axis range ────────────────────────────────────────
all_vals = vcat(lam_fixed, lam_tl_means, lam_sl_means)
xmin = floor(minimum(all_vals) - 0.5)
xmax = ceil( maximum(all_vals) + 0.5)
xl   = (xmin, xmax)

# ── Build 3 panels ────────────────────────────────────────────
p1 = histogram(lam_fixed,
    bins     = 40,
    xlabel   = "",
    ylabel   = "Frequency",
    title    = "FS-CSN",
    xlims    = xl,
    legend   = false,
    color    = :steelblue,
    left_margin  = 10mm,
    bottom_margin = 2mm,
    top_margin   = 3mm,
)

p2 = histogram(lam_tl_means,
    bins     = 8,
    xlabel   = "",
    ylabel   = "Frequency",
    title    = "TL  (posterior mean per year, T = 15)",
    xlims    = xl,
    legend   = false,
    color    = :darkorange,
    left_margin  = 10mm,
    bottom_margin = 2mm,
    top_margin   = 3mm,
)

p3 = histogram(lam_sl_means,
    bins     = 12,
    xlabel   = "λ",
    ylabel   = "Frequency",
    title    = "SL  (posterior mean per state, K = 48)",
    xlims    = xl,
    legend   = false,
    color    = :seagreen,
    left_margin  = 10mm,
    bottom_margin = 8mm,
    top_margin   = 3mm,
)

fig = plot(p1, p2, p3,
    layout = (3, 1),
    size   = (600, 750),
    link   = :x,
)

out_png = joinpath(out_dir, "plot_lambda_hist.png")
savefig(fig, out_png)
println("Saved: $out_png")

# ── Summary stats ──────────────────────────────────────────────
println("\nFixed  : mean=$(round(mean(lam_fixed),digits=3)),  95%CI=[$(round(quantile(lam_fixed,0.025),digits=3)), $(round(quantile(lam_fixed,0.975),digits=3))]")
println("TL means: min=$(round(minimum(lam_tl_means),digits=3)),  max=$(round(maximum(lam_tl_means),digits=3)),  mean=$(round(mean(lam_tl_means),digits=3))")
println("SL means: min=$(round(minimum(lam_sl_means),digits=3)),  max=$(round(maximum(lam_sl_means),digits=3)),  mean=$(round(mean(lam_sl_means),digits=3))")
