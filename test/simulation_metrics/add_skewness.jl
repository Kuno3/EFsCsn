using Pkg
Pkg.activate("/workspaces/EFsCsn")
using JLD2, CSV, DataFrames, LinearAlgebra, YAML, ProgressMeter, Distributions

include("/workspaces/EFsCsn/test/zerodeltasimulator/output_analysis.jl")

function add_skewness_to_existing(folder_parent)
    folder = joinpath(folder_parent, "output")
    setting = load_yaml(joinpath(folder_parent, "setting.yaml"))
    T = setting["T"]
    N = setting["num_sample"]

    items = readdir(folder)
    directories = filter(item -> isdir(joinpath(folder, item)), items)
    directories = sort(directories, by=s -> parse(Int, s))
    num_dir = length(directories)

    for post_sampler in ["fixeddeltapostsampler", "temporaldeltapostsampler", "spatialdeltapostsampler"]
        println("Computing skewness for $post_sampler ...")
        csv_path = joinpath(folder_parent, "output_analysis", "rmse_$post_sampler.csv")
        df = CSV.read(csv_path, DataFrame)

        skewness_rmse_list = zeros(num_dir)

        @showprogress for (i, directory_path) in enumerate(directories)
            directory = joinpath(folder, directory_path)
            W = Matrix(DataFrame(CSV.File(joinpath(directory, "observations/W.csv"), header=false)))
            K = size(W, 1)

            samples = JLD2.load(joinpath(directory, joinpath(post_sampler, "samples.jld2")))["lagged_results"]

            mse_skew = 0.0
            for n in 1:N
                if post_sampler == "fixeddeltapostsampler"
                    delta_params = samples["delta"][n]
                elseif post_sampler == "temporaldeltapostsampler"
                    delta_params = samples["delta"][n, :]
                elseif post_sampler == "spatialdeltapostsampler"
                    delta_params = samples["delta"][n, :]
                end
                sk = compute_skewness_matrix(
                    post_sampler, W, T, K,
                    samples["tau2"][n], samples["rhoT"][n], samples["rhoS"][n],
                    delta_params
                )
                mse_skew += sum(sk .^ 2)
            end
            skewness_rmse_list[i] = sqrt(mse_skew / N / T / K)
        end

        df.skewness = skewness_rmse_list
        CSV.write(csv_path, df)
        println("  -> Saved: $csv_path")
        println("  Skewness RMSE: ", round.(skewness_rmse_list, digits=6))
    end
end

add_skewness_to_existing("/workspaces/EFsCsn/test/zerodeltasimulator")
