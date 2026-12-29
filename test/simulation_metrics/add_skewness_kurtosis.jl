# Append RMSE of the theoretical skewness and kurtosis to the existing rmse_*.csv files,
# then print the median RMSE table. Columns that already exist are skipped, so delete a
# column first to recompute it.
using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))
using JLD2, CSV, DataFrames, LinearAlgebra, Statistics, YAML, Printf
include(joinpath(@__DIR__, "..", "functions_for_moments.jl"))

const TEST_DIR = normpath(joinpath(@__DIR__, ".."))
const SIMULATORS = ["zerodelta", "fixeddelta", "temporaldelta", "spatialdelta"]
const POST_SAMPLERS = SIMULATORS .* "postsampler"
const METRICS = ["skewness", "kurtosis"]  # same order as compute_all_moments

# (skewness RMSE, kurtosis RMSE) for one replication
function moment_rmse(simulator_type, post_sampler, directory, T, N)
    W = Matrix(DataFrame(CSV.File(joinpath(directory, "observations/W.csv"), header=false)))
    K = size(W, 1)
    dict_true = JLD2.load(joinpath(directory, "true_parameters.jld2"))["dict_true"]
    samples = JLD2.load(joinpath(directory, post_sampler, "samples.jld2"))["lagged_results"]

    true_type = delta_type_of(simulator_type)
    post_type = delta_type_of(post_sampler)
    true_skew, true_kurt = compute_all_moments(
        true_type, W, T, K,
        dict_true["tau2"], dict_true["rhoT"], dict_true["rhoS"],
        get_true_delta(true_type, dict_true, T)
    )

    mse_skew = 0.0
    mse_kurt = 0.0
    for n in 1:N
        skew, kurt = compute_all_moments(
            post_type, W, T, K,
            samples["tau2"][n], samples["rhoT"][n], samples["rhoS"][n],
            get_posterior_delta(post_type, samples, n)
        )
        mse_skew += sum((skew .- true_skew) .^ 2)
        mse_kurt += sum((kurt .- true_kurt) .^ 2)
    end
    return sqrt(mse_skew / N / T / K), sqrt(mse_kurt / N / T / K)
end

function add_moments(simulator_type)
    println("\n========== Simulator: $simulator_type ==========")
    folder_parent = joinpath(TEST_DIR, simulator_type * "simulator")
    folder = joinpath(folder_parent, "output")
    setting = load_yaml(joinpath(folder_parent, "setting.yaml"))

    directories = filter(item -> isdir(joinpath(folder, item)), readdir(folder))
    directories = sort(directories, by=s -> parse(Int, s))
    println("  Found $(length(directories)) directories")

    for post_sampler in POST_SAMPLERS
        println("  Processing: $post_sampler")
        csv_path = joinpath(folder_parent, "output_analysis", "rmse_$post_sampler.csv")
        df = CSV.read(csv_path, DataFrame)
        missing_metrics = filter(m -> !(m in names(df)), METRICS)
        if isempty(missing_metrics)
            println("    skewness and kurtosis columns already exist, skipping.")
            continue
        end

        rmse = zeros(length(directories), length(METRICS))
        for (i, dir_name) in enumerate(directories)
            rmse[i, :] .= moment_rmse(
                simulator_type, post_sampler, joinpath(folder, dir_name),
                setting["T"], setting["num_sample"]
            )
            i % 10 == 0 && println("    dir $i/$(length(directories)) done")
        end

        for metric in missing_metrics
            df[!, metric] = rmse[:, findfirst(==(metric), METRICS)]
        end
        CSV.write(csv_path, df)
        println("    Written: $csv_path")
    end
end

function print_median_table()
    println("\n\nMEDIAN RMSE TABLE")
    for simulator_type in SIMULATORS
        println("\n--- Simulator: $simulator_type ---")
        for (j, post_sampler) in enumerate(POST_SAMPLERS)
            csv_path = joinpath(TEST_DIR, simulator_type * "simulator", "output_analysis", "rmse_$post_sampler.csv")
            df = CSV.read(csv_path, DataFrame)
            j == 1 && println(join(["post_sampler"; names(df)], ","))
            println(join([post_sampler; [@sprintf("%.4f", median(df[!, col])) for col in names(df)]], ","))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    foreach(add_moments, SIMULATORS)
    print_median_table()
end
