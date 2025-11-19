using Pkg
Pkg.activate(".")
using Random, JLD2, YAML, Plots, Printf, Statistics, LinearAlgebra, Distributions, ProgressMeter, CSV, DataFrames, MvNormalCDF, StatsBase
using EFsCsn

function load_yaml(file_path::String)
    open(file_path, "r") do file
        YAML.load(file)
    end
end

function skew()
    folder_parent = "/workspaces/EFsCsn/test_sem/produc"
    output_analysis_for_each_simulator(folder_parent)
end

function output_analysis_for_each_simulator(folder_parent)
    directory = joinpath(folder_parent, "output")
    setting = load_yaml(joinpath(folder_parent, "setting.yaml"))
    mkpath(joinpath(folder_parent, "output_analysis"))

    W = Matrix(DataFrame(CSV.File(joinpath(folder_parent, "data/W.csv"), header=false)))
    K = size(W, 1)
    T = setting["T"]
    for post_sampler in ["zerodeltapostsampler", "fixeddeltapostsampler", "temporaldeltapostsampler", "spatialdeltapostsampler"]
        skewness_list = zeros(T, K)

        samples = JLD2.load(joinpath(directory, joinpath(post_sampler, "samples.jld2")))["lagged_results"]
        for t in 1:T
            for k in 1:K
                skewness_list[t, k] = skewness(samples["theta"][:, t, k])
            end
        end

        df = DataFrame(skewness_list, :auto)
        CSV.write(joinpath(joinpath(folder_parent, "output_analysis"), "skewness_$post_sampler.csv"), df, header=false)
    end

end