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
years = 1970 .+ (0:T-1)

# Posterior means
lam_fixed_mean = mean(lam_fixed)                       # scalar
lam_tl_mean    = vec(mean(lam_tl, dims=1))             # (T,)
lam_sl_mean    = vec(mean(lam_sl, dims=1))             # (K,)

# ── Global y-axis range ───────────────────────────────────────
all_vals = vcat([lam_fixed_mean], lam_tl_mean, lam_sl_mean)
ymin = minimum(all_vals); ymax = maximum(all_vals)
margin_y = 0.08 * (ymax - ymin)
yl = (ymin - margin_y, ymax + margin_y)

K_colors = palette(:rainbow, K)

# ── Helper: common plot setup ─────────────────────────────────
function base_plot(; is_bottom=false)
    plot(
        xlabel        = is_bottom ? "Year" : "",
        ylabel        = "λ",
        ylims         = yl,
        legend        = false,
        xticks        = (1:T, string.(years)),
        xrotation     = 45,
        left_margin   = 14mm,
        right_margin  = 2mm,
        bottom_margin = is_bottom ? 8mm : 2mm,
        top_margin    = 2mm,
    )
end

# ── Panel 1: Fixed — single horizontal line ───────────────────
p1 = base_plot()
hline!(p1, [lam_fixed_mean],
    color = :steelblue, linewidth = 2, label = "1")

# ── Panel 2: TL — time series line ───────────────────────────
p2 = base_plot()
plot!(p2, 1:T, lam_tl_mean,
    color = :darkorange, linewidth = 2, label = "1")
hline!(p2, [0.0], color=:black, linestyle=:dash, linewidth=1, label="")

# ── Panel 3: SL — K horizontal lines (sorted by value) ───────
p3 = base_plot(is_bottom=true)
hline!(p3, [0.0], color=:black, linestyle=:dash, linewidth=1, label="")
for k in 1:K
    hline!(p3, [lam_sl_mean[k]],
        color = K_colors[k], linewidth = 1.2, alpha = 0.7, label = string(k))
end

# ── Legend panel (NaN series, numbered 1..K) ──────────────────
legend_p = plot(
    axis       = false,
    grid       = false,
    border     = :none,
    legend     = :inside,
    legendfontsize      = 9,
    legendtitle         = "Component",
    legendtitlefontsize = 10,
    background_color_inside = :transparent,
    foreground_color_border = :white,
    top_margin    = 0mm,
    bottom_margin = 0mm,
    left_margin   = -5mm,
    right_margin  = 0mm,
)
for k in 1:K
    plot!(legend_p, [NaN], [NaN],
        label = string(k), color = K_colors[k], linewidth = 1.5)
end

# ── Combine ───────────────────────────────────────────────────
l   = @layout [ [a; b; c] d{0.30w} ]
fig = plot(p1, p2, p3, legend_p,
    layout = l,
    size   = (1100, 900),
)

out_png = joinpath(out_dir, "plot_lambda_combined.png")
savefig(fig, out_png)
println("Saved: $out_png")
