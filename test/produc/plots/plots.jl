using Pkg
Pkg.activate(".")
using JLD2, CSV, DataFrames, LinearAlgebra, Statistics, YAML, Plots

function load_yaml(file_path::String)
    open(file_path, "r") do file
        YAML.load(file)
    end
end

function create_D(N, a)
    matrix = zeros(Float64, N, N)
    for i in 1:N
        matrix[i, i] = (i < N) ? (1 + a^2) : 1
        if i > 1; matrix[i, i - 1] = -a; end
        if i < N; matrix[i, i + 1] = -a; end
    end
    return matrix
end

# Returns (skewness, kurtosis, 3rd_moment_num, 4th_moment_num) as T×K matrices
function compute_all_moments(delta_type, W, T, K, tau2, rhoT, rhoS, delta_params)
    b = sqrt(2 / pi)
    Q = Symmetric(rhoS * (Diagonal(sum(W, dims=2)[:]) - W) + (1 - rhoS) * I(K))
    Omega = tau2 * inv(Q)
    Omega_s = sqrt(Symmetric(Omega))
    D = Symmetric(create_D(T, rhoT))
    invD = inv(D)
    invD_c = Matrix(cholesky(Symmetric(invD)).L)

    if delta_type == "fixed"
        delta_s = delta_params
        gamma_s = 1.0 / sqrt(1 - b^2 * delta_s^2)
        gamma_arr = fill(gamma_s, T, K)
        delta_arr = fill(delta_s, T, K)
    elseif delta_type == "temporal"
        delta_t = delta_params
        gamma_t = 1.0 ./ sqrt.(1 .- b^2 .* delta_t .^ 2)
        gamma_arr = repeat(reshape(gamma_t, T, 1), 1, K)
        delta_arr = repeat(reshape(delta_t, T, 1), 1, K)
    elseif delta_type == "spatial"
        delta_k = delta_params
        gamma_k = 1.0 ./ sqrt.(1 .- b^2 .* delta_k .^ 2)
        gamma_arr = repeat(reshape(gamma_k, 1, K), T, 1)
        delta_arr = repeat(reshape(delta_k, 1, K), T, 1)
    end

    A = gamma_arr .* delta_arr
    invD_diag = diag(invD)
    Omega_diag = diag(Omega)
    sigma_ii_mat = invD_diag * Omega_diag'

    # 3rd moment numerator: b*(2b²-1) * Σⱼ(Aⱼ * [kron(invD_c, Omega_s)]_{i,j})^3
    OmegaS3 = Omega_s .^ 3
    invDc3   = invD_c .^ 3
    num3 = invDc3 * ((A .^ 3) * OmegaS3)
    m3_num = b * (2 * b^2 - 1) .* num3          # 3rd moment (numerator of Skewness)
    skew   = m3_num ./ (sigma_ii_mat .^ 1.5)    # Skewness

    # 4th moment numerator: 2b²*(2-3b²) * Σⱼ(Aⱼ * [kron(invD_c, Omega_s)]_{i,j})^4
    OmegaS4 = Omega_s .^ 4
    invDc4   = invD_c .^ 4
    num4 = invDc4 * ((A .^ 4) * OmegaS4)
    m4_num = 2 * b^2 * (2 - 3 * b^2) .* num4   # 4th moment (numerator of Kurtosis)
    kurt   = m4_num ./ (sigma_ii_mat .^ 2)      # Kurtosis

    return skew, kurt, m3_num, m4_num
end

# ============================================================
folder_parent = "/workspaces/EFsCsn/test/produc"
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
