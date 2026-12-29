using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "..", ".."))
using CSV, DataFrames, Plots
const mm = Plots.mm

folder_parent = joinpath(@__DIR__, "..")

# State names from usaww.csv
usaww = CSV.read(joinpath(folder_parent, "data/usaww.csv"), DataFrame)
state_names = String.(usaww[:, 1])
K = length(state_names)
T = 15
years = 1970 .+ (0:T-1)

post_samplers = [
    ("fixeddeltapostsampler",    "Fixed Delta"),
    ("temporaldeltapostsampler", "Temporal Delta"),
    ("spatialdeltapostsampler",  "Spatial Delta"),
]

# Load skewness matrices
skew_mats = []
for (ps, _) in post_samplers
    csv_path = joinpath(folder_parent, "output_analysis",
                        "theoretical_skewness_$(ps).csv")
    mat = Matrix(CSV.read(csv_path, DataFrame, header=false))
    push!(skew_mats, mat)
end

# Global y range across all 3 post_samplers
all_vals = vcat([vec(m) for m in skew_mats]...)
ymin, ymax = minimum(all_vals), maximum(all_vals)
margin_y = 0.05 * (ymax - ymin)
yl = (ymin - margin_y, ymax + margin_y)

# 48 distinct colors
line_colors = palette(:rainbow, K)

# ============================================================
# 3 data subplots (no legend, no annotation)
# ============================================================
subplots = []
for (idx, ((ps, _), skew_mat)) in enumerate(zip(post_samplers, skew_mats))
    p = plot(
        xlabel = (idx == 3 ? "Year" : ""),
        ylabel = "Skewness",
        ylims = yl,
        legend = false,
        xticks = (1:T, string.(years)),
        xrotation = 45,
        left_margin  = 14mm,
        right_margin = 2mm,
        bottom_margin = (idx == 3 ? 8mm : 2mm),
        top_margin = 2mm,
    )
    for k in 1:K
        plot!(p, 1:T, skew_mat[:, k],
              color = line_colors[k],
              linewidth = 1.0,
              alpha = 0.85,
              label = state_names[k])
    end
    push!(subplots, p)
end

# ============================================================
# Legend-only subplot (invisible axes, NaN series for each state)
# ============================================================
legend_p = plot(
    axis = false,
    grid = false,
    border = :none,
    legend = :inside,
    legendfontsize = 9,
    legendtitle = "State",
    legendtitlefontsize = 10,
    background_color_inside = :transparent,
    foreground_color_border = :white,
    top_margin = 0mm,
    bottom_margin = 0mm,
    left_margin = -5mm,
    right_margin = 0mm,
)
for k in 1:K
    plot!(legend_p, [NaN], [NaN],
          label = state_names[k],
          color = line_colors[k],
          linewidth = 1.5)
end

# ============================================================
# Layout: 3 stacked plots on left, legend panel on right
# ============================================================
l = @layout [ [a; b; c] d{0.30w} ]

fig = plot(subplots..., legend_p,
           layout = l,
           size = (1100, 900))

out_png = joinpath(folder_parent, "output_analysis",
                   "plot_skewness_combined.png")
savefig(fig, out_png)
println("Saved: $out_png")
