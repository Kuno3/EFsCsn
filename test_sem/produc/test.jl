using Pkg
Pkg.activate(".")
using JLD2, Random, Plots, YAML, CSV, DataFrames, Statistics
using EFsCsn

function test()
    folder = "/workspaces/EFsCsn/test_sem/produc"
    setting = load_yaml("/workspaces/EFsCsn/test_sem/produc/setting.yaml")
    Random.seed!(1234)

    W = Matrix(DataFrame(CSV.File(joinpath(folder, "data/W.csv"), header=false)))
    W = row_standardize(W)
    K = size(W, 1)
    T = setting["T"]
    T_future = setting["T_future"]
    dim = setting["feature_dim"]
    y = Matrix(DataFrame(CSV.File(joinpath(folder, "data/y.csv"), header=false)))
    y = y[1:T, :]
    feature = permutedims(reshape(Matrix(DataFrame(CSV.File(joinpath(folder, "data/feature.csv"), header=false))), K, T+T_future, dim), [2, 1, 3])
    feature = feature[1:T, :, :]

    # Sampling
    # test_zerodelta(
    #     y,
    #     W,
    #     feature,
    #     setting,
    #     joinpath(folder, "output/zerodeltapostsampler/"),
    # )
    # test_fixeddelta(
    #     y,
    #     W,
    #     feature,
    #     setting,
    #     joinpath(folder, "output/fixeddeltapostsampler/"),
    # )
    # test_temporaldelta(
    #     y,
    #     W,
    #     feature,
    #     setting,
    #     joinpath(folder, "output/temporaldeltapostsampler/"),
    # )
    test_spatialdelta(
        y,
        W,
        feature,
        setting,
        joinpath(folder, "output/spatialdeltapostsampler/"),
    )
end

function load_yaml(file_path::String)
    open(file_path, "r") do file
        YAML.load(file)
    end
end

# for autocorrelation
function autocorrelation_fixed_lag(x, lag)
    n = length(x)
    if lag >= n
        throw(ArgumentError("lag must be smaller than the length of the array"))
    end
    mean_x = mean(x)
    var_x = sum((x .- mean_x).^2) / n
    autocorr = sum((x[1:n - lag] .- mean_x) .* (x[lag + 1:n] .- mean_x)) / (n - lag) / var_x
    return autocorr
end

function autocorrelate(array, lag)
    autocorrelations = Float64[]

    for col in eachcol(array)
        # 自己相関の計算
        autocor_values = autocorrelation_fixed_lag(col, lag)
        # 最大値の抽出
        push!(autocorrelations, autocor_values)
    end
    return maximum(autocorrelations)
end

function search_autocorrelation_threshold(data, threshold=0.3)
    N = size(data[collect(keys(data))[1]])[1]
    combined_array = zeros(N)
    for (key, array) in data
        if ndims(array) == 1
            array = reshape(array, :, 1)
        elseif ndims(array) == 3
            array = reshape(array, size(array, 1), :)
        end
        if key != "lp"
            combined_array = hcat(combined_array, [array[:, i] for i in 1:size(array, 2)]...)
        end
    end
    combined_array = combined_array[:, 2:end]
    
    low, high = 1, N - 1
    
    autocorr = Inf
    while low < high - 1
        mid = (low + high) ÷ 2
        autocorr = autocorrelate(combined_array, mid)
    
        if autocorr < threshold
            high = mid
        else
            low = mid
        end
    end 

    return (low + high) ÷ 2 
end

# for thinning
function lagged_dict_arrays(dict::Dict{String, Array{Float64}}, lag::Int, num_sample::Int)
    # 新しい辞書を作成します。これに結果を格納します。
    new_dict = Dict{Any, Array{Float64}}()

    # 辞書内の各キーに対してループします。
    for (key, array) in dict
        # 配列の次元数に応じて処理を分けます。
        if ndims(array) == 1
            # 1次元配列の場合
            lagged_array = array[1:lag:end]
            if size(lagged_array, 1) > num_sample
                lagged_array = array[1:num_sample]
            end
        elseif ndims(array) == 2
            # 2次元配列の場合
            lagged_array = array[1:lag:end, :]
            if size(lagged_array, 1) > num_sample
                lagged_array = array[1:num_sample, :]
            end
        elseif ndims(array) == 3
            # 3次元配列の場合
            lagged_array = array[1:lag:end, :, :]
            if size(lagged_array, 1) > num_sample
                lagged_array = array[1:num_sample, :, :]
            end
        else
            # 予期しない次元数の場合、エラーを投げます。
            throw(ArgumentError("Unsupported array dimension: $(ndims(array))"))
        end

        # 結果を新しい辞書に追加します。
        new_dict[key] = lagged_array
    end

    return new_dict
end

function find_good_prop(sampler, limit=20)
    delta_prop_scale_low, delta_prop_scale_high = 0, 10.0
    tau2_prop_scale_low, tau2_prop_scale_high = 0, 0.000001
    rhoS_prop_scale_low, rhoS_prop_scale_high = 0, 0.5
    delta_prop_scale = (delta_prop_scale_low + delta_prop_scale_high) / 2
    tau2_prop_scale = (tau2_prop_scale_low + tau2_prop_scale_high) / 2
    rhoS_prop_scale = (rhoS_prop_scale_low + rhoS_prop_scale_high) / 2

    result_ref = JLD2.load("/workspaces/EFsCsn/test_sem/produc/output/spatialdeltapostsampler/samples.jld2")["lagged_results"]

    accept_ratio_delta = 0
    accept_ratio_tau2 = 0
    accept_ratio_rhoS = 0
    i = 0
    println("start tuning parameters of proposal distribution")
    while ((
        (accept_ratio_delta < 0.4) ||
        (accept_ratio_delta > 0.6) ||
        (accept_ratio_tau2 < 0.4) ||
        (accept_ratio_tau2 > 0.6) ||
        (accept_ratio_rhoS < 0.4) ||
        (accept_ratio_rhoS > 0.6)
    ) && (i < limit))

        if typeof(sampler) == FixedDeltaSemPostSampler
            results = sampling(
                sampler,
                10000,
                burn_in=10000,
                thinning=1,
                delta_prop_scale=delta_prop_scale,
                tau2_prop_scale=tau2_prop_scale,
                rhoS_prop_scale=rhoS_prop_scale,
                theta_init=result_ref["theta"][end, :, :],
                alpha_init=result_ref["alpha"][end, :, :],
                beta_init=result_ref["beta"][end, :],
                sigma2_init=result_ref["sigma2"][end],
                rhoT_init=result_ref["rhoT"][end],
                delta_init=result_ref["delta"][end],
                tau2_init=result_ref["tau2"][end],
                rhoS_init=result_ref["rhoS"][end],
                mu_delta_init=result_ref["mu_delta"][end],
                nu2_delta_init=result_ref["nu2_delta"][end]
            )
        else
            results = sampling(
                sampler,
                10000,
                burn_in=10000,
                thinning=1,
                delta_prop_scale=delta_prop_scale,
                tau2_prop_scale=tau2_prop_scale,
                rhoS_prop_scale=rhoS_prop_scale,
                theta_init=result_ref["theta"][end, :, :],
                alpha_init=result_ref["alpha"][end, :, :],
                beta_init=result_ref["beta"][end, :],
                sigma2_init=result_ref["sigma2"][end],
                rhoT_init=result_ref["rhoT"][end],
                delta_init=result_ref["delta"][end, :],
                tau2_init=result_ref["tau2"][end],
                rhoS_init=result_ref["rhoS"][end],
                mu_delta_init=result_ref["mu_delta"][end],
                nu2_delta_init=result_ref["nu2_delta"][end]
            )
        end
        accept_ratio_delta = length(unique(results["delta"])) / (10000 * size(results["delta"], 2))
        accept_ratio_tau2 = length(unique(results["tau2"])) / 10000
        accept_ratio_rhoS = length(unique(results["rhoS"])) / 10000

        if accept_ratio_delta < 0.4
            delta_prop_scale_high = delta_prop_scale
        elseif accept_ratio_delta > 0.6
            delta_prop_scale_low = delta_prop_scale
        end
        if accept_ratio_tau2 < 0.4
            tau2_prop_scale_high = tau2_prop_scale
        elseif accept_ratio_tau2 > 0.6
            tau2_prop_scale_low = tau2_prop_scale
        end
        if accept_ratio_rhoS < 0.4
            rhoS_prop_scale_high = rhoS_prop_scale
        elseif accept_ratio_rhoS > 0.6
            rhoS_prop_scale_low = rhoS_prop_scale
        end
        println("current scale for delta: $delta_prop_scale, tau2: $tau2_prop_scale and rhoS: $rhoS_prop_scale")
        println("current acceptance ratio for delta: $accept_ratio_delta, tau2: $accept_ratio_tau2 and rhoS: $accept_ratio_rhoS")
        
        delta_prop_scale = (delta_prop_scale_low + delta_prop_scale_high) / 2
        tau2_prop_scale = (tau2_prop_scale_low + tau2_prop_scale_high) / 2
        rhoS_prop_scale = (rhoS_prop_scale_low + rhoS_prop_scale_high) / 2

        i += 1
    end
    println("end tuning parameters of proposal distribution")
    return delta_prop_scale, tau2_prop_scale, rhoS_prop_scale
end

# for test function
function test_zerodelta(
    y,
    W,
    feature,
    setting,
    folder
)
    println("start ZeroDeltaPostSampler")
    mkpath(folder)
    result_ref = JLD2.load("/workspaces/EFsCsn/test_sem/produc/output/zerodeltapostsampler/samples.jld2")["lagged_results"]

    sampler = ZeroDeltaSemPostSampler(
        y,
        W,
        feature
    )
    results = sampling(
        sampler,
        setting["num_sample"],
        burn_in=setting["burn_in"],
        thinning=setting["ZeroDelta"]["thinning"],
        rhoS_prop_scale=setting["ZeroDelta"]["rhoS_prop_scale"],
        theta_init=result_ref["theta"][end, :, :],
        beta_init=result_ref["beta"][end, :],
        sigma2_init=result_ref["sigma2"][end],
        rhoT_init=result_ref["rhoT"][end],
        tau2_init=result_ref["tau2"][end],
        rhoS_init=result_ref["rhoS"][end]
    )

    lag = search_autocorrelation_threshold(results, setting["threshold"])
    effective_num_sample = trunc(Int, length(results["lp"]) / lag)
    while effective_num_sample < setting["num_sample"]
        println("Effective sample size is $effective_num_sample, so resampling 500 samples")
        new_results = sampling(
            sampler,
            500,
            burn_in=0,
            thinning=setting["ZeroDelta"]["thinning"],
            rhoS_prop_scale=setting["ZeroDelta"]["rhoS_prop_scale"],
            theta_init=results["theta"][end, :, :],
            beta_init=results["beta"][end, :],
            sigma2_init=results["sigma2"][end],
            rhoT_init=results["rhoT"][end],
            tau2_init=results["tau2"][end],
            rhoS_init=results["rhoS"][end]
        )
        for key in keys(results)
            results[key] = vcat(results[key], new_results[key])
        end
        lag = search_autocorrelation_threshold(results, setting["threshold"])
        effective_num_sample = trunc(Int, length(results["lp"]) / lag)
    end
    
    # @save joinpath(folder, "all_samples.jld2") results
    lagged_results = lagged_dict_arrays(results, lag, setting["num_sample"])
    @save joinpath(folder, "samples.jld2") lagged_results

    # plot
    plots = []
    for i in 1:size(lagged_results["beta"], 2)
        p = plot(lagged_results["beta"][:, i], title="beta_$i", label=nothing)
        push!(plots, p)
    end
    for key in ["sigma2", "rhoT", "tau2", "rhoS", "lp"]
        p = plot(lagged_results[key], title="$key", label=nothing)
        push!(plots, p)
    end
    combined_plot = plot(plots..., layout = (3, 4), size = (1000, 600))
    savefig(combined_plot, joinpath(folder, "plot.png"))

    # histogram
    plots = []
    for i in 1:size(lagged_results["beta"], 2)
        p = histogram(lagged_results["beta"][:, i], title="beta_$i", label=nothing)
        push!(plots, p)
    end
    for key in ["sigma2", "rhoT", "tau2", "rhoS"]
        p = histogram(lagged_results[key], title="$key", label=nothing)
        push!(plots, p)
    end
    combined_plot = plot(plots..., layout = (3, 4), size = (1000, 600))
    savefig(combined_plot, joinpath(folder, "histogram.png"))

    # log
    open(joinpath(folder, "log.txt"), "w") do file
        write(file, "number of unique rhoS: $(length(unique(results["rhoS"])))\n")
    end

    println("end ZeroDeltaPostSampler")
end

function test_fixeddelta(
    y,
    W,
    feature,
    setting,
    folder
)
    println("start FixedDeltaPostSampler")
    sampler_name = "FixedDelta"
    mkpath(folder)

    result_ref = JLD2.load("/workspaces/EFsCsn/test_sem/produc/output/zerodeltapostsampler/samples.jld2")["lagged_results"]
    sampler = FixedDeltaSemPostSampler(
        y,
        W,
        feature
    )

    if setting[sampler_name]["tuning"] == true
        delta_prop_scale, tau2_prop_scale, rhoS_prop_scale = find_good_prop(sampler)
    else
        delta_prop_scale=setting[sampler_name]["delta_prop_scale"]
        tau2_prop_scale=setting[sampler_name]["tau2_prop_scale"]
        rhoS_prop_scale=setting[sampler_name]["rhoS_prop_scale"]
    end

    results = sampling(
        sampler,
        setting["num_sample"],
        burn_in=setting["burn_in"],
        thinning=setting[sampler_name]["thinning"],
        delta_prop_scale=delta_prop_scale,
        tau2_prop_scale=tau2_prop_scale,
        rhoS_prop_scale=rhoS_prop_scale,
        theta_init=result_ref["theta"][end, :, :],
        beta_init=result_ref["beta"][end, :],
        sigma2_init=result_ref["sigma2"][end],
        rhoT_init=result_ref["rhoT"][end],
        tau2_init=result_ref["tau2"][end],
        rhoS_init=result_ref["rhoS"][end]
    )

    lag = search_autocorrelation_threshold(results, setting["threshold"])
    effective_num_sample = trunc(Int, length(results["lp"]) / lag)
    while effective_num_sample < setting["num_sample"]
        println("Effective sample size is $effective_num_sample, so resampling 500 samples")
        new_results = sampling(
            sampler,
            500,
            burn_in=0,
            thinning=setting[sampler_name]["thinning"],
            delta_prop_scale=delta_prop_scale,
            tau2_prop_scale=tau2_prop_scale,
            rhoS_prop_scale=rhoS_prop_scale,
            theta_init=results["theta"][end, :, :],
            alpha_init=results["alpha"][end, :, :],
            beta_init=results["beta"][end, :],
            sigma2_init=results["sigma2"][end],
            rhoT_init=results["rhoT"][end],
            delta_init=results["delta"][end],
            tau2_init=results["tau2"][end],
            rhoS_init=results["rhoS"][end],
            mu_delta_init=results["mu_delta"][end],
            nu2_delta_init=results["nu2_delta"][end]
        )
        for key in keys(results)
            results[key] = vcat(results[key], new_results[key])
        end
        lag = search_autocorrelation_threshold(results, setting["threshold"])
        effective_num_sample = trunc(Int, length(results["lp"]) / lag)
    end

    # @save joinpath(folder, "all_samples.jld2") results
    lagged_results = lagged_dict_arrays(results, lag, setting["num_sample"])
    @save joinpath(folder, "samples.jld2") lagged_results

    # plot
    plots = []
    for i in 1:size(lagged_results["beta"], 2)
        p = plot(lagged_results["beta"][:, i], title="beta_$i", label=nothing)
        push!(plots, p)
    end
    for key in ["sigma2", "rhoT", "tau2", "rhoS"]
        p = plot(lagged_results[key], title="$key", label=nothing)
        push!(plots, p)
    end
    for key in ["mu_delta", "nu2_delta",  "lp"]
        p = plot(lagged_results[key], title="$key", label=nothing)
        push!(plots, p)
    end
    combined_plot = plot(plots..., layout = (4, 4), size = (1000, 600))
    savefig(combined_plot, joinpath(folder, "plot.png"))

    plots = []
    for i in 1:size(lagged_results["beta"], 2)
        p = histogram(lagged_results["beta"][:, i], title="beta_$i", label=nothing)
        push!(plots, p)
    end
    for key in ["sigma2", "rhoT", "tau2", "rhoS"]
        p = histogram(lagged_results[key], title="$key", label=nothing)
        push!(plots, p)
    end
    for key in ["mu_delta", "nu2_delta"]
        p = histogram(lagged_results[key], title="$key", label=nothing)
        push!(plots, p)
    end
    combined_plot = plot(plots..., layout = (4, 4), size = (1000, 600))
    savefig(combined_plot, joinpath(folder, "histogram.png"))

    # plot for delta
    plots = []
    p = plot(lagged_results["delta"], title="delta", label=nothing)
    push!(plots, p)
    combined_plot = plot(plots..., layout = (1, 1), size = (1000, 600))
    savefig(combined_plot, joinpath(folder, "plot_of_delta.png"))

    plots = []
    p = histogram(lagged_results["delta"], title="delta", label=nothing)
    push!(plots, p)
    combined_plot = plot(plots..., layout = (1, 1), size = (1000, 600))
    savefig(combined_plot, joinpath(folder, "histogram_of_delta.png"))

    # log
    open(joinpath(folder, "log.txt"), "w") do file
        write(file, "number of unique delta: $(length(unique(results["delta"])))\n")
        write(file, "number of unique tau2: $(length(unique(results["tau2"])))\n")
        write(file, "number of unique rhoS: $(length(unique(results["rhoS"])))\n")
    end
    println("end FixedDeltaPostSampler")
end

function test_temporaldelta(
    y,
    W,
    feature,
    setting,
    folder
)
    println("start TemporalDeltaPostSampler")
    sampler_name = "TemporalDelta"
    mkpath(folder)

    result_ref = JLD2.load("/workspaces/EFsCsn/test_sem/produc/output/zerodeltapostsampler/samples.jld2")["lagged_results"]
    sampler = TemporalDeltaSemPostSampler(
        y,
        W,
        feature
    )

    if setting[sampler_name]["tuning"] == true
        delta_prop_scale, tau2_prop_scale, rhoS_prop_scale = find_good_prop(sampler)
    else
        delta_prop_scale=setting[sampler_name]["delta_prop_scale"]
        tau2_prop_scale=setting[sampler_name]["tau2_prop_scale"]
        rhoS_prop_scale=setting[sampler_name]["rhoS_prop_scale"]
    end

    results = sampling(
        sampler,
        setting["num_sample"],
        burn_in=setting["burn_in"],
        thinning=setting[sampler_name]["thinning"],
        delta_prop_scale=delta_prop_scale,
        tau2_prop_scale=tau2_prop_scale,
        rhoS_prop_scale=rhoS_prop_scale,
        theta_init=result_ref["theta"][end, :, :],
        beta_init=result_ref["beta"][end, :],
        sigma2_init=result_ref["sigma2"][end],
        rhoT_init=result_ref["rhoT"][end],
        tau2_init=result_ref["tau2"][end],
        rhoS_init=result_ref["rhoS"][end]
    )

    lag = search_autocorrelation_threshold(results, setting["threshold"])
    effective_num_sample = trunc(Int, length(results["lp"]) / lag)
    while effective_num_sample < setting["num_sample"]
        println("Effective sample size is $effective_num_sample, so resampling 500 samples")
        new_results = sampling(
            sampler,
            500,
            burn_in=0,
            thinning=setting[sampler_name]["thinning"],
            delta_prop_scale=delta_prop_scale,
            tau2_prop_scale=tau2_prop_scale,
            rhoS_prop_scale=rhoS_prop_scale,
            theta_init=results["theta"][end, :, :],
            alpha_init=results["alpha"][end, :, :],
            beta_init=results["beta"][end, :],
            sigma2_init=results["sigma2"][end],
            rhoT_init=results["rhoT"][end],
            delta_init=results["delta"][end, :],
            tau2_init=results["tau2"][end],
            rhoS_init=results["rhoS"][end],
            mu_delta_init=results["mu_delta"][end],
            nu2_delta_init=results["nu2_delta"][end]
        )
        for key in keys(results)
            results[key] = vcat(results[key], new_results[key])
        end
        lag = search_autocorrelation_threshold(results, setting["threshold"])
        effective_num_sample = trunc(Int, length(results["lp"]) / lag)
    end

    # @save joinpath(folder, "all_samples.jld2") results
    lagged_results = lagged_dict_arrays(results, lag, setting["num_sample"])
    @save joinpath(folder, "samples.jld2") lagged_results

    # plot
    plots = []
    for i in 1:size(lagged_results["beta"], 2)
        p = plot(lagged_results["beta"][:, i], title="beta_$i", label=nothing)
        push!(plots, p)
    end
    for key in ["sigma2", "rhoT", "tau2", "rhoS"]
        p = plot(lagged_results[key], title="$key", label=nothing)
        push!(plots, p)
    end
    for key in ["mu_delta", "nu2_delta",  "lp"]
        p = plot(lagged_results[key], title="$key", label=nothing)
        push!(plots, p)
    end
    combined_plot = plot(plots..., layout = (4, 4), size = (1000, 600))
    savefig(combined_plot, joinpath(folder, "plot.png"))

    plots = []
    for i in 1:size(lagged_results["beta"], 2)
        p = histogram(lagged_results["beta"][:, i], title="beta_$i", label=nothing)
        push!(plots, p)
    end
    for key in ["sigma2", "rhoT", "tau2", "rhoS"]
        p = histogram(lagged_results[key], title="$key", label=nothing)
        push!(plots, p)
    end
    for key in ["mu_delta", "nu2_delta"]
        p = histogram(lagged_results[key], title="$key", label=nothing)
        push!(plots, p)
    end
    combined_plot = plot(plots..., layout = (4, 4), size = (1000, 600))
    savefig(combined_plot, joinpath(folder, "histogram.png"))

    # plot for delta
    mkpath(joinpath(folder, "plot_of_delta"))
    for i in 1:(trunc(Int, setting["T"]/12)+1)
        plots = []
        for j in 1:min(12, setting["T"] - 12*(i-1))
            p = plot(lagged_results["delta"][:, 12*(i-1)+j], title="delta_$(12*(i-1)+j)", label=nothing)
            push!(plots, p)
        end
        combined_plot = plot(plots..., layout = (4, 3), size = (1000, 800))
        savefig(combined_plot, joinpath(folder, "plot_of_delta/plot_of_delta_$i.png"))

        plots = []
        for j in 1:min(12, setting["T"] - 12*(i-1))
            p = histogram(lagged_results["delta"][:, 12*(i-1)+j], title="delta_$(12*(i-1)+j)", label=nothing)
            push!(plots, p)
        end
        combined_plot = plot(plots..., layout = (4, 3), size = (1000, 800))
        savefig(combined_plot, joinpath(folder, "plot_of_delta/histogram_of_delta_$i.png"))
    end

    # log
    open(joinpath(folder, "log.txt"), "w") do file
        for i in 1:setting["T"]
            write(file, "number of unique delta_$i: $(length(unique(results["delta"][:, i])))\n")
        end
        write(file, "number of unique tau2: $(length(unique(results["tau2"])))\n")
        write(file, "number of unique rhoS: $(length(unique(results["rhoS"])))\n")
    end
    println("end TemporalDeltaPostSampler")
end

function test_spatialdelta(
    y,
    W,
    feature,
    setting,
    folder
)
    println("start SpatialDeltaPostSampler")
    sampler_name = "SpatialDelta"
    mkpath(folder)

    result_ref = JLD2.load("/workspaces/EFsCsn/test_sem/produc/output/spatialdeltapostsampler/samples.jld2")["lagged_results"]
    sampler = SpatialDeltaSemPostSampler(
        y,
        W,
        feature
    )

    if setting[sampler_name]["tuning"] == true
        delta_prop_scale, tau2_prop_scale, rhoS_prop_scale = find_good_prop(sampler)
    else
        delta_prop_scale=setting[sampler_name]["delta_prop_scale"]
        tau2_prop_scale=setting[sampler_name]["tau2_prop_scale"]
        rhoS_prop_scale=setting[sampler_name]["rhoS_prop_scale"]
    end

    results = sampling(
        sampler,
        setting["num_sample"],
        burn_in=setting["burn_in"],
        thinning=setting[sampler_name]["thinning"],
        delta_prop_scale=delta_prop_scale,
        tau2_prop_scale=tau2_prop_scale,
        rhoS_prop_scale=rhoS_prop_scale,
        theta_init=result_ref["theta"][end, :, :],
        alpha_init=result_ref["alpha"][end, :, :],
        beta_init=result_ref["beta"][end, :],
        sigma2_init=result_ref["sigma2"][end],
        rhoT_init=result_ref["rhoT"][end],
        delta_init=result_ref["delta"][end, :],
        tau2_init=result_ref["tau2"][end],
        rhoS_init=result_ref["rhoS"][end],
        mu_delta_init=result_ref["mu_delta"][end],
        nu2_delta_init=result_ref["nu2_delta"][end]
    )
    lag = search_autocorrelation_threshold(results, setting["threshold"])
    effective_num_sample = trunc(Int, length(results["lp"]) / lag)
    while effective_num_sample < setting["num_sample"]
        println("Effective sample size is $effective_num_sample, so resampling 500 samples")
        new_results = sampling(
            sampler,
            500,
            burn_in=0,
            thinning=setting[sampler_name]["thinning"],
            delta_prop_scale=delta_prop_scale,
            tau2_prop_scale=tau2_prop_scale,
            rhoS_prop_scale=rhoS_prop_scale,
            theta_init=results["theta"][end, :, :],
            alpha_init=results["alpha"][end, :, :],
            beta_init=results["beta"][end, :],
            sigma2_init=results["sigma2"][end],
            rhoT_init=results["rhoT"][end],
            delta_init=results["delta"][end, :],
            tau2_init=results["tau2"][end],
            rhoS_init=results["rhoS"][end],
            mu_delta_init=results["mu_delta"][end],
            nu2_delta_init=results["nu2_delta"][end]
        )
        for key in keys(results)
            results[key] = vcat(results[key], new_results[key])
        end
        lag = search_autocorrelation_threshold(results, setting["threshold"])
        effective_num_sample = trunc(Int, length(results["lp"]) / lag)
    end

    # @save joinpath(folder, "all_samples.jld2") results
    lagged_results = lagged_dict_arrays(results, lag, setting["num_sample"])
    @save joinpath(folder, "samples_2.jld2") lagged_results

    # plot
    plots = []
    for i in 1:size(lagged_results["beta"], 2)
        p = plot(lagged_results["beta"][:, i], title="beta_$i", label=nothing)
        push!(plots, p)
    end
    for key in ["sigma2", "rhoT", "tau2", "rhoS"]
        p = plot(lagged_results[key], title="$key", label=nothing)
        push!(plots, p)
    end
    for key in ["mu_delta", "nu2_delta",  "lp"]
        p = plot(lagged_results[key], title="$key", label=nothing)
        push!(plots, p)
    end
    combined_plot = plot(plots..., layout = (4, 4), size = (1000, 600))
    savefig(combined_plot, joinpath(folder, "plot.png"))

    plots = []
    for i in 1:size(lagged_results["beta"], 2)
        p = histogram(lagged_results["beta"][:, i], title="beta_$i", label=nothing)
        push!(plots, p)
    end
    for key in ["sigma2", "rhoT", "tau2", "rhoS"]
        p = histogram(lagged_results[key], title="$key", label=nothing)
        push!(plots, p)
    end
    for key in ["mu_delta", "nu2_delta"]
        p = histogram(lagged_results[key], title="$key", label=nothing)
        push!(plots, p)
    end
    combined_plot = plot(plots..., layout = (4, 4), size = (1000, 600))
    savefig(combined_plot, joinpath(folder, "histogram.png"))

    # plot for delta
    mkpath(joinpath(folder, "plot_of_delta"))
    for i in 1:(trunc(Int, size(W, 1)/12)+1)
        plots = []
        for j in 1:min(12, size(W, 1) - 12*(i-1))
            p = plot(lagged_results["delta"][:, 12*(i-1)+j], title="delta_$(12*(i-1)+j)", label=nothing)
            push!(plots, p)
        end
        combined_plot = plot(plots..., layout = (4, 3), size = (1000, 800))
        savefig(combined_plot, joinpath(folder, "plot_of_delta/plot_of_delta_$i.png"))

        plots = []
        for j in 1:min(12, size(W, 1) - 12*(i-1))
            p = histogram(lagged_results["delta"][:, 12*(i-1)+j], title="delta_$(12*(i-1)+j)", label=nothing)
            push!(plots, p)
        end
        combined_plot = plot(plots..., layout = (4, 3), size = (1000, 800))
        savefig(combined_plot, joinpath(folder, "plot_of_delta/histogram_of_delta_$i.png"))
    end

    # log
    open(joinpath(folder, "log.txt"), "w") do file
        for i in 1:size(W, 1)
            write(file, "number of unique delta_$i: $(length(unique(results["delta"][:, i])))\n")
        end
        write(file, "number of unique tau2: $(length(unique(results["tau2"])))\n")
        write(file, "number of unique rhoS: $(length(unique(results["rhoS"])))\n")
    end
    println("end SpatialDeltaPostSampler")
end

function row_standardize(W::AbstractMatrix)
    W_standardized = copy(W)  # 元の行列を壊さないようにコピー
    for i in 1:size(W, 1)
        row_sum = sum(W[i, :])
        if row_sum != 0
            W_standardized[i, :] /= row_sum
        end
    end
    return W_standardized
end
