using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using JLD2, Random, Plots, YAML, CSV, DataFrames
using EFsCsn
include(joinpath(@__DIR__, "..", "functions_for_test.jl"))

# Replications that already have an output folder are skipped; delete the folder to rerun one.
function test(patterns=1:1)
    folder = joinpath(@__DIR__, "output")
    setting = load_yaml(joinpath(@__DIR__, "setting.yaml"))

    W = generate_grid_adjacency(setting["grid_dim"])
    # W = generate_2N_by_N_grid_adjacency(setting["grid_dim"])
    K = size(W, 1)
    T = setting["T"]
    T_future = setting["T_future"]
    dim = setting["feature_dim"]

    # load parameters
    beta = [1.0; 0.5]
    sigma2 = 0.01
    rhoT = 0.5
    tau2 = 1.0
    rhoS = 0.5

    for i in patterns
        if ispath(joinpath(folder, "$i"))
            println("pattern $i already exists, skipping")
            continue
        end
        println("start pattern $i")
        Random.seed!(i)

        lambda = 2.5 .+ 3.0 * randn(T+T_future)
        delta = lambda ./ sqrt.(1.0 .+ lambda.^2)

        feature = randn(T+T_future, K, dim)
        feature[:, :, dim] = ones(T+T_future, K)

        pattern = "$(i)"
        mkpath(joinpath(folder, "$(pattern)/observations"))

        # Generate data
        simulator = TemporalDeltaSimulator(
            T+T_future,
            W,
            feature,
            beta=beta,
            sigma2=sigma2,
            rhoT=rhoT,
            delta=delta, 
            tau2=tau2,
            rhoS=rhoS,
            seed=i
        )
        simulate(simulator)
        
        CSV.write(joinpath(folder, "$(pattern)/observations/W.csv"), DataFrame(W, :auto), header=false)
        feature_reshaped = reshape(permutedims(feature, [2, 1, 3]), (T+T_future) * K, dim)
        CSV.write(joinpath(folder, "$(pattern)/observations/feature.csv"), DataFrame(feature_reshaped, :auto), header=false)
        CSV.write(joinpath(folder, "$(pattern)/observations/y.csv"), DataFrame(simulator.y, :auto), header=false)

        # save true parameters
        dict_true = Dict(
            "alpha" => simulator.alpha,
            "theta" => simulator.theta,
            "beta" => simulator.beta,
            "sigma2" => simulator.sigma2,
            "rhoT" => simulator.rhoT,
            "delta" => simulator.delta,
            "tau2" => simulator.tau2,
            "rhoS" => simulator.rhoS
        )
        @save joinpath(folder, "$(pattern)/true_parameters.jld2") dict_true

        # Sampling
        # test_zerodelta(
        #     simulator,
        #     setting,
        #     joinpath(folder, "$(pattern)/zerodeltapostsampler/"),
        # )
        # test_fixeddelta(
        #     simulator,
        #     setting,
        #     joinpath(folder, "$(pattern)/fixeddeltapostsampler/"),
        # )
        test_temporaldelta(
            simulator,
            setting,
            joinpath(folder, "$(pattern)/temporaldeltapostsampler/"),
        )
        # test_spatialdelta(
        #     simulator,
        #     setting,
        #     joinpath(folder, "$(pattern)/spatialdeltapostsampler/"),
        # )
    end
end

# usage: julia test.jl [first last]
if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) ? test() : test(parse(Int, ARGS[1]):parse(Int, ARGS[end]))
end
