using Pkg
Pkg.activate(".")
using JLD2, CSV, DataFrames, LinearAlgebra, Statistics, YAML, Printf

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

function compute_kurtosis_matrix(delta_type, W, T, K, tau2, rhoT, rhoS, delta_params)
    b = sqrt(2 / pi)
    Q = Symmetric(rhoS * (Diagonal(sum(W, dims=2)[:]) - W) + (1 - rhoS) * I(K))
    Omega = tau2 * inv(Q)
    Omega_s = sqrt(Symmetric(Omega))
    D = Symmetric(create_D(T, rhoT))
    invD = inv(D)
    invD_c = Matrix(cholesky(Symmetric(invD)).L)

    if delta_type == "zero"
        return zeros(T, K)
    elseif delta_type == "fixed"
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
    OmegaS4 = Omega_s .^ 4
    invDc4 = invD_c .^ 4
    num_mat = invDc4 * ((A .^ 4) * OmegaS4)
    invD_diag = diag(invD)
    Omega_diag = diag(Omega)
    sigma_ii_mat = invD_diag * Omega_diag'
    kurtosis_mat = 2 * b^2 * (2 - 3 * b^2) .* num_mat ./ (sigma_ii_mat .^ 2)
    return kurtosis_mat
end

function post_sampler_delta_type(post_sampler)
    if post_sampler == "zerodeltapostsampler"; return "zero"
    elseif post_sampler == "fixeddeltapostsampler"; return "fixed"
    elseif post_sampler == "temporaldeltapostsampler"; return "temporal"
    elseif post_sampler == "spatialdeltapostsampler"; return "spatial"
    end
end

function get_posterior_delta(post_sampler, samples, n)
    if post_sampler == "zerodeltapostsampler"; return 0.0
    elseif post_sampler == "fixeddeltapostsampler"; return samples["delta"][n]
    elseif post_sampler == "temporaldeltapostsampler"; return samples["delta"][n, :]
    elseif post_sampler == "spatialdeltapostsampler"; return samples["delta"][n, :]
    end
end

function get_true_delta(simulator_type, dict_true, T)
    if simulator_type == "zerodelta"; return 0.0
    elseif simulator_type == "fixeddelta"; return dict_true["delta"]
    elseif simulator_type == "temporaldelta"; return dict_true["delta"][1:T]
    elseif simulator_type == "spatialdelta"; return dict_true["delta"]
    end
end

function get_true_delta_type(simulator_type)
    if simulator_type == "zerodelta"; return "zero"
    elseif simulator_type == "fixeddelta"; return "fixed"
    elseif simulator_type == "temporaldelta"; return "temporal"
    elseif simulator_type == "spatialdelta"; return "spatial"
    end
end

# ============================================================
# Step 1: Add kurtosis column to all CSVs
# ============================================================

simulators = [
    ("zerodelta",  "/workspaces/EFsCsn/test/zerodeltasimulator"),
    ("fixeddelta", "/workspaces/EFsCsn/test/fixeddeltasimulator"),
    ("temporaldelta", "/workspaces/EFsCsn/test/temporaldeltasimulator"),
    ("spatialdelta",  "/workspaces/EFsCsn/test/spatialdeltasimulator"),
]

post_samplers = ["zerodeltapostsampler", "fixeddeltapostsampler",
                 "temporaldeltapostsampler", "spatialdeltapostsampler"]

for (simulator_type, folder_parent) in simulators
    println("\n========== Simulator: $simulator_type ==========")
    folder = joinpath(folder_parent, "output")
    setting = load_yaml(joinpath(folder_parent, "setting.yaml"))
    T = setting["T"]
    N = setting["num_sample"]

    items = readdir(folder)
    directories = filter(item -> isdir(joinpath(folder, item)), items)
    directories = sort(directories, by=s -> parse(Int, s))
    num_dir = length(directories)
    println("  Found $num_dir directories")

    for post_sampler in post_samplers
        println("  Processing: $post_sampler")
        csv_path = joinpath(folder_parent, "output_analysis", "rmse_$post_sampler.csv")
        existing_df = CSV.read(csv_path, DataFrame)

        if "kurtosis" in names(existing_df)
            println("    kurtosis column already exists, skipping.")
            continue
        end

        kurtosis_rmse_list = zeros(num_dir)
        post_delta_type = post_sampler_delta_type(post_sampler)
        true_delta_type = get_true_delta_type(simulator_type)

        for (i, directory_path) in enumerate(directories)
            directory = joinpath(folder, directory_path)
            W = Matrix(DataFrame(CSV.File(joinpath(directory, "observations/W.csv"), header=false)))
            K = size(W, 1)

            dict_true = JLD2.load(joinpath(directory, "true_parameters.jld2"))["dict_true"]
            samples = JLD2.load(joinpath(directory, joinpath(post_sampler, "samples.jld2")))["lagged_results"]

            true_delta = get_true_delta(simulator_type, dict_true, T)
            true_kurtosis = compute_kurtosis_matrix(
                true_delta_type, W, T, K,
                dict_true["tau2"], dict_true["rhoT"], dict_true["rhoS"], true_delta
            )

            mse_kurt = 0.0
            for n in 1:N
                post_delta = get_posterior_delta(post_sampler, samples, n)
                post_kurtosis = compute_kurtosis_matrix(
                    post_delta_type, W, T, K,
                    samples["tau2"][n], samples["rhoT"][n], samples["rhoS"][n], post_delta
                )
                mse_kurt += sum((post_kurtosis .- true_kurtosis) .^ 2)
            end
            kurtosis_rmse_list[i] = sqrt(mse_kurt / N / T / K)

            if i % 10 == 0
                println("    dir $i/$num_dir done, kurtosis_rmse=$(round(kurtosis_rmse_list[i], digits=5))")
            end
        end

        existing_df[!, :kurtosis] = kurtosis_rmse_list
        CSV.write(csv_path, existing_df)
        println("    Written: $csv_path")
        println("    Mean kurtosis RMSE: $(round(mean(kurtosis_rmse_list), digits=5))")
    end
end

# ============================================================
# Step 2: Print median RMSE table for each simulator
# ============================================================

println("\n\n============================================================")
println("MEDIAN RMSE TABLE")
println("============================================================")

for (simulator_type, folder_parent) in simulators
    println("\n--- Simulator: $simulator_type ---")
    header_printed = false
    for post_sampler in post_samplers
        csv_path = joinpath(folder_parent, "output_analysis", "rmse_$post_sampler.csv")
        df = CSV.read(csv_path, DataFrame)
        medians = [median(df[!, col]) for col in names(df)]
        if !header_printed
            println(join(["post_sampler"; names(df)], ","))
            header_printed = true
        end
        row = [post_sampler; [@sprintf("%.4f", v) for v in medians]]
        println(join(row, ","))
    end
end

println("\nDone!")
