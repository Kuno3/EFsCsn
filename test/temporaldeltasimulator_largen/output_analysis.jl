using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Random, JLD2, YAML, Plots, Printf, Statistics, LinearAlgebra, Distributions, ProgressMeter, CSV, DataFrames, MvNormalCDF
using EFsCsn
include(joinpath(@__DIR__, "..", "functions_for_output_analysis.jl"))

function rmse(
    post_sampler,
    dict_true,
    samples,
    setting
)
    N = setting["num_sample"]
    T = setting["T"]
    K = size(samples["theta"], 3)

    rmse_list = [sqrt(sum(sum([(samples["theta"][:, t, k] .- dict_true["theta"][t, k]).^2 for t in 1:T for k in 1:K])) / (N * T * K))]
    if post_sampler == "zerodeltapostsampler"
        append!(rmse_list, [sqrt(sum([(abs(randn()) - dict_true["alpha"][t, k])^2 for t in 1:T for k in 1:K])) / (T * K)])
    else
        append!(rmse_list, [sqrt(sum(sum([(samples["alpha"][:, t, k] .- dict_true["alpha"][t, k]).^2 for t in 1:T for k in 1:K])) / (N * T * K))])
    end
    append!(rmse_list, [sqrt(sum((samples["beta"][:, i] .- dict_true["beta"][i]).^2) / N) for i in 1:size(samples["beta"], 2)])
    append!(rmse_list, [sqrt(sum((sqrt.(samples["sigma2"]) .- sqrt(dict_true["sigma2"])).^2) / N)])
    append!(rmse_list, [sqrt(sum((samples["rhoT"] .- dict_true["rhoT"]).^2) / N)])
    if post_sampler == "zerodeltapostsampler"
        mse = 0
        delta_true = dict_true["delta"][1:T]
        lambda_true = delta_true ./ sqrt.(1 .- delta_true.^2)
        mse += sum((0.0 .- lambda_true).^2)
        append!(rmse_list, [sqrt(mse / K)])
    elseif post_sampler == "fixeddeltapostsampler"
        mse = 0
        for n in 1:N
            delta = samples["delta"][n]
            lambda = delta ./ sqrt.(1 .- delta.^2)
            delta_true = dict_true["delta"][1:T]
            lambda_true = delta_true ./ sqrt.(1 .- delta_true.^2)
            mse += sum((lambda .- lambda_true).^2)
        end
        append!(rmse_list, [sqrt(mse / N / T)])
    elseif post_sampler == "temporaldeltapostsampler"
        mse = 0
        for n in 1:N
            delta = samples["delta"][n, :]
            lambda = delta ./ sqrt.(1 .- delta.^2)
            delta_true = dict_true["delta"][1:T]
            lambda_true = delta_true ./ sqrt.(1 .- delta_true.^2)
            mse += sum((lambda .- lambda_true).^2)
        end
        append!(rmse_list, [sqrt(mse / N / T)])
    elseif post_sampler == "spatialdeltapostsampler"
        mse = 0
        for n in 1:N
            for t in 1:T
                delta = samples["delta"][n, :]
                lambda = delta ./ sqrt.(1 .- delta.^2)
                delta_true = dict_true["delta"][t]
                lambda_true = delta_true ./ sqrt.(1 .- delta_true.^2)
                mse += sum((lambda .- lambda_true).^2)
            end
        end
        append!(rmse_list, [sqrt(mse / N / T / K)])
    end
    append!(rmse_list, [sqrt(sum((sqrt.(samples["tau2"]) .- dict_true["tau2"]).^2) / N)])
    append!(rmse_list, [sqrt(sum((samples["rhoS"] .- dict_true["rhoS"]).^2) / N)])
    return rmse_list
end

function output_analysis()
    folder_parent = joinpath(@__DIR__, "..", "temporaldeltasimulator")
    output_analysis_for_each_simulator(folder_parent)
end

if abspath(PROGRAM_FILE) == @__FILE__
    output_analysis()
end
