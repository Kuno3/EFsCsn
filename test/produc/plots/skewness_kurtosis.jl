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

# Returns T×K skewness and kurtosis matrices for one posterior sample
function compute_skew_kurt(delta_type, W, T, K, tau2, rhoT, rhoS, delta_params)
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

    # Skewness
    OmegaS3 = Omega_s .^ 3
    invDc3 = invD_c .^ 3
    num3 = invDc3 * ((A .^ 3) * OmegaS3)
    skew_mat = b * (2 * b^2 - 1) .* num3 ./ (sigma_ii_mat .^ 1.5)

    # Kurtosis
    OmegaS4 = Omega_s .^ 4
    invDc4 = invD_c .^ 4
    num4 = invDc4 * ((A .^ 4) * OmegaS4)
    kurt_mat = 2 * b^2 * (2 - 3 * b^2) .* num4 ./ (sigma_ii_mat .^ 2)

    return skew_mat, kurt_mat
end

# ============================================================
folder_parent = "/workspaces/EFsCsn/test/produc"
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

        sk, ku = compute_skew_kurt(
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
