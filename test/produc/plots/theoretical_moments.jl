using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "..", ".."))
using JLD2, CSV, DataFrames, LinearAlgebra, Statistics, YAML, Plots

include(joinpath(@__DIR__, "..", "..", "functions_for_moments.jl"))

# ============================================================
folder_parent = joinpath(@__DIR__, "..")
setting = load_yaml(joinpath(folder_parent, "setting.yaml"))
T = setting["T"]
W = Matrix(DataFrame(CSV.File(joinpath(folder_parent, "data/W.csv"), header=false)))
K = size(W, 1)
N = setting["num_sample"]
println("T=$T, K=$K, N=$N")

# State names from usaww.csv (first column)
usaww = CSV.read(joinpath(folder_parent, "data/usaww.csv"), DataFrame)
state_names = String.(usaww[:, 1])   # K=48 state names
println("States: ", state_names[1:5], "...")

# Year axis
year_start = 1970
years = year_start .+ (0:T-1)

mkpath(joinpath(folder_parent, "output_analysis"))

post_samplers = [
    ("fixeddeltapostsampler",    "fixed",    "Fixed Delta"),
    ("temporaldeltapostsampler", "temporal", "Temporal Delta"),
    ("spatialdeltapostsampler",  "spatial",  "Spatial Delta"),
]

# Storage for all results: 4 metrics × 3 post_samplers
metrics = ["skewness", "kurtosis", "moment3", "moment4"]
results = Dict{String, Dict{String, Matrix{Float64}}}()
for ps in [p[1] for p in post_samplers]
    results[ps] = Dict()
end

# ============================================================
# Compute posterior means for all metrics
# ============================================================
for (post_sampler, delta_type, _) in post_samplers
    println("\nProcessing: $post_sampler")
    samples = JLD2.load(joinpath(folder_parent, "output", post_sampler, "samples.jld2"))["lagged_results"]

    sum_skew = zeros(T, K)
    sum_kurt = zeros(T, K)
    sum_m3   = zeros(T, K)
    sum_m4   = zeros(T, K)

    for n in 1:N
        if delta_type == "fixed"
            delta_params = samples["delta"][n]
        else
            delta_params = samples["delta"][n, :]
        end
        sk, ku, m3, m4 = compute_all_moments(
            delta_type, W, T, K,
            samples["tau2"][n], samples["rhoT"][n], samples["rhoS"][n],
            delta_params
        )
        sum_skew .+= sk
        sum_kurt .+= ku
        sum_m3   .+= m3
        sum_m4   .+= m4
        if n % 1000 == 0; println("  sample $n/$N done"); end
    end

    results[post_sampler]["skewness"] = sum_skew ./ N
    results[post_sampler]["kurtosis"] = sum_kurt ./ N
    results[post_sampler]["moment3"]  = sum_m3   ./ N
    results[post_sampler]["moment4"]  = sum_m4   ./ N

    # Save CSVs
    for (metric, mat) in results[post_sampler]
        csv_path = joinpath(folder_parent, "output_analysis",
                            "theoretical_$(metric)_$(post_sampler).csv")
        CSV.write(csv_path, DataFrame(mat, :auto), header=false)
    end
    println("  CSVs saved.")
end

# ============================================================
# Determine global y-axis ranges per metric
# ============================================================
ylims_dict = Dict{String, Tuple{Float64,Float64}}()
for metric in metrics
    all_vals = vcat([vec(results[ps][metric]) for ps in [p[1] for p in post_samplers]]...)
    ymin, ymax = minimum(all_vals), maximum(all_vals)
    margin = 0.05 * (ymax - ymin)
    ylims_dict[metric] = (ymin - margin, ymax + margin)
end

# ============================================================
# 48 distinct colors using rainbow palette
# ============================================================
line_colors = palette(:rainbow, K)

metric_labels = Dict(
    "skewness" => "Skewness",
    "kurtosis" => "Kurtosis",
    "moment3"  => "3rd Moment (Skewness numerator)",
    "moment4"  => "4th Moment (Kurtosis numerator)",
)
metric_ylabels = Dict(
    "skewness" => "Skewness",
    "kurtosis" => "Kurtosis (excess)",
    "moment3"  => "3rd Moment",
    "moment4"  => "4th Moment",
)

# ============================================================
# Generate plots: 4 metrics × 3 post_samplers = 12 plots
# ============================================================
println("\nGenerating plots...")
for metric in metrics
    yl = ylims_dict[metric]
    for (post_sampler, _, ps_label) in post_samplers
        mat = results[post_sampler][metric]  # T × K
        p = plot(
            title = "$(metric_labels[metric]) — $ps_label",
            xlabel = "Year",
            ylabel = metric_ylabels[metric],
            legend = :outerright,
            size = (1000, 500),
            ylims = yl,
            xticks = (1:T, string.(years)),
            xrotation = 45,
            legendfontsize = 6,
        )
        for k in 1:K
            plot!(p, 1:T, mat[:, k],
                  label = state_names[k],
                  color = line_colors[k],
                  linewidth = 1.2,
                  alpha = 0.85)
        end
        out_png = joinpath(folder_parent, "output_analysis",
                           "plot_$(metric)_$(post_sampler).png")
        savefig(p, out_png)
        println("  Saved: $out_png")
    end
end

println("\nDone!")
