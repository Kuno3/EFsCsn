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

mkpath(joinpath(folder_parent, "output_analysis"))

post_samplers = [
    ("fixeddeltapostsampler",   "fixed"),
    ("temporaldeltapostsampler","temporal"),
    ("spatialdeltapostsampler", "spatial"),
]

# For plotting: collect skewness mean matrices
skewness_results = Dict{String, Matrix{Float64}}()

for (post_sampler, delta_type) in post_samplers
    println("\nProcessing: $post_sampler")
    samples = JLD2.load(joinpath(folder_parent, "output", post_sampler, "samples.jld2"))["lagged_results"]

    skew_sum = zeros(T, K)
    kurt_sum = zeros(T, K)

    for n in 1:N
        if delta_type == "fixed"
            delta_params = samples["delta"][n]
        elseif delta_type == "temporal"
            delta_params = samples["delta"][n, :]
        elseif delta_type == "spatial"
            delta_params = samples["delta"][n, :]
        end

        sk, ku, _, _ = compute_all_moments(
            delta_type, W, T, K,
            samples["tau2"][n], samples["rhoT"][n], samples["rhoS"][n],
            delta_params
        )
        skew_sum .+= sk
        kurt_sum .+= ku

        if n % 1000 == 0
            println("  sample $n/$N done")
        end
    end

    skew_mean = skew_sum ./ N
    kurt_mean = kurt_sum ./ N

    # Save CSVs (T rows × K cols)
    skew_csv = joinpath(folder_parent, "output_analysis", "theoretical_skewness_$(post_sampler).csv")
    kurt_csv = joinpath(folder_parent, "output_analysis", "theoretical_kurtosis_$(post_sampler).csv")
    CSV.write(skew_csv, DataFrame(skew_mean, :auto), header=false)
    CSV.write(kurt_csv, DataFrame(kurt_mean, :auto), header=false)
    println("  Saved: $skew_csv")
    println("  Saved: $kurt_csv")

    skewness_results[post_sampler] = skew_mean
end

# ============================================================
# Plot: for each post_sampler, x=time, y=skewness, all K locations
# ============================================================
println("\nGenerating plots...")

label_map = Dict(
    "fixeddeltapostsampler"    => "Fixed Delta",
    "temporaldeltapostsampler" => "Temporal Delta",
    "spatialdeltapostsampler"  => "Spatial Delta",
)

for (post_sampler, _) in post_samplers
    skew_mat = skewness_results[post_sampler]  # T × K
    p = plot(
        title = label_map[post_sampler],
        xlabel = "Time",
        ylabel = "Skewness",
        legend = false,
        size = (700, 400),
        linewidth = 0.8,
        alpha = 0.6,
    )
    for k in 1:K
        plot!(p, 1:T, skew_mat[:, k], color = :blue, alpha = 0.4, linewidth = 0.8)
    end
    out_png = joinpath(folder_parent, "output_analysis", "plot_theoretical_skewness_$(post_sampler).png")
    savefig(p, out_png)
    println("  Saved: $out_png")
end

println("\nDone!")
