using Pkg
Pkg.activate(".")
using Random, JLD2, YAML, Plots, Printf, Statistics, LinearAlgebra, Distributions, ProgressMeter, CSV, DataFrames, MvNormalCDF, StatsBase
using EFsCsn

function load_yaml(file_path::String)
    open(file_path, "r") do file
        YAML.load(file)
    end
end

function percentile()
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
    percentile_list = zeros(11, 12)
    for (i, post_sampler) in enumerate(["zerodeltapostsampler", "fixeddeltapostsampler", "temporaldeltapostsampler", "spatialdeltapostsampler"])
        samples = JLD2.load(joinpath(directory, joinpath(post_sampler, "samples.jld2")))["lagged_results"]
        for d in 1:7
            percentile_list[d, (i-1)*3+1] = quantile(samples["beta"][:, d], 0.05)
            percentile_list[d, (i-1)*3+2] = quantile(samples["beta"][:, d], 0.5)
            percentile_list[d, (i-1)*3+3] = quantile(samples["beta"][:, d], 0.9)
        end
        percentile_list[8, (i-1)*3+1] = quantile(sqrt.(samples["sigma2"]), 0.05)
        percentile_list[8, (i-1)*3+2] = quantile(sqrt.(samples["sigma2"]), 0.5)
        percentile_list[8, (i-1)*3+3] = quantile(sqrt.(samples["sigma2"]), 0.9)
        percentile_list[9, (i-1)*3+1] = quantile(samples["rhoT"], 0.05)
        percentile_list[9, (i-1)*3+2] = quantile(samples["rhoT"], 0.5)
        percentile_list[9, (i-1)*3+3] = quantile(samples["rhoT"], 0.9)
        percentile_list[10, (i-1)*3+1] = quantile(sqrt.(samples["tau2"]), 0.05)
        percentile_list[10, (i-1)*3+2] = quantile(sqrt.(samples["tau2"]), 0.5)
        percentile_list[10, (i-1)*3+3] = quantile(sqrt.(samples["tau2"]), 0.9)
        percentile_list[11, (i-1)*3+1] = quantile(samples["rhoS"], 0.05)
        percentile_list[11, (i-1)*3+2] = quantile(samples["rhoS"], 0.5)
        percentile_list[11, (i-1)*3+3] = quantile(samples["rhoS"], 0.9)
    end
    df = DataFrame(percentile_list, :auto)
    CSV.write(joinpath(joinpath(folder_parent, "output_analysis"), "percentile.csv"), df, header=false)
end