using Statistics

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
                lagged_array = lagged_array[1:num_sample]
            end
        elseif ndims(array) == 2
            # 2次元配列の場合
            lagged_array = array[1:lag:end, :]
            if size(lagged_array, 1) > num_sample
                lagged_array = lagged_array[1:num_sample, :]
            end
        elseif ndims(array) == 3
            # 3次元配列の場合
            lagged_array = array[1:lag:end, :, :]
            if size(lagged_array, 1) > num_sample
                lagged_array = lagged_array[1:num_sample, :, :]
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

# for adjacency matrix
function generate_grid_adjacency(N)
    n = N * N  # ノードの総数
    adjacency_matrix = zeros(Int, n, n)  # 隣接行列の初期化

    for row in 1:N
        for col in 1:N
            current = (row - 1) * N + col  # 現在のノードのインデックス

            # 上のノードとの接続
            if row > 1
                neighbor = (row - 2) * N + col
                adjacency_matrix[current, neighbor] = 1
                adjacency_matrix[neighbor, current] = 1
            end

            # 下のノードとの接続
            if row < N
                neighbor = row * N + col
                adjacency_matrix[current, neighbor] = 1
                adjacency_matrix[neighbor, current] = 1
            end

            # 左のノードとの接続
            if col > 1
                neighbor = (row - 1) * N + col - 1
                adjacency_matrix[current, neighbor] = 1
                adjacency_matrix[neighbor, current] = 1
            end

            # 右のノードとの接続
            if col < N
                neighbor = (row - 1) * N + col + 1
                adjacency_matrix[current, neighbor] = 1
                adjacency_matrix[neighbor, current] = 1
            end
        end
    end

    return adjacency_matrix
end

# 2N×N の長方形グリッド（縦=2N, 横=N）の隣接行列（4近傍）を生成
function generate_2N_by_N_grid_adjacency(N)
    rows = 2 * N
    cols = N
    n = rows * cols  # ノードの総数
    adjacency_matrix = zeros(Int, n, n)  # 隣接行列の初期化

    for row in 1:rows
        for col in 1:cols
            current = (row - 1) * cols + col  # 現在のノードのインデックス（行優先）

            # 上のノードとの接続
            if row > 1
                neighbor = (row - 2) * cols + col
                adjacency_matrix[current, neighbor] = 1
                adjacency_matrix[neighbor, current] = 1
            end

            # 下のノードとの接続
            if row < rows
                neighbor = row * cols + col
                adjacency_matrix[current, neighbor] = 1
                adjacency_matrix[neighbor, current] = 1
            end

            # 左のノードとの接続
            if col > 1
                neighbor = (row - 1) * cols + col - 1
                adjacency_matrix[current, neighbor] = 1
                adjacency_matrix[neighbor, current] = 1
            end

            # 右のノードとの接続
            if col < cols
                neighbor = (row - 1) * cols + col + 1
                adjacency_matrix[current, neighbor] = 1
                adjacency_matrix[neighbor, current] = 1
            end
        end
    end

    return adjacency_matrix
end

function find_good_prop(sampler, limit=10)
    delta_prop_scale_low, delta_prop_scale_high = 0, 1.0
    tau2_prop_scale_low, tau2_prop_scale_high = 0, 0.25
    rhoS_prop_scale_low, rhoS_prop_scale_high = 0, 0.5
    delta_prop_scale = (delta_prop_scale_low + delta_prop_scale_high) / 2
    tau2_prop_scale = (tau2_prop_scale_low + tau2_prop_scale_high) / 2
    rhoS_prop_scale = (rhoS_prop_scale_low + rhoS_prop_scale_high) / 2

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

        results = sampling(
            sampler,
            10000,
            burn_in=10000,
            thinning=1,
            delta_prop_scale=delta_prop_scale,
            tau2_prop_scale=tau2_prop_scale,
            rhoS_prop_scale=rhoS_prop_scale
        )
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
    simulator,
    setting,
    folder
)
    println("start ZeroDeltaPostSampler")
    mkpath(folder)

    sampler = ZeroDeltaPostSampler(
        simulator.y[1:setting["T"], :],
        simulator.W,
        simulator.feature[1:setting["T"], :, :]
    )
    results = sampling(
        sampler,
        setting["num_sample"],
        burn_in=setting["burn_in"],
        thinning=setting["ZeroDelta"]["thinning"],
        rhoS_prop_scale=setting["ZeroDelta"]["rhoS_prop_scale"]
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
    combined_plot = plot(plots..., layout = (3, 3), size = (1000, 600))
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
    combined_plot = plot(plots..., layout = (3, 2), size = (1000, 600))
    savefig(combined_plot, joinpath(folder, "histogram.png"))

    # log
    open(joinpath(folder, "log.txt"), "w") do file
        write(file, "number of unique rhoS: $(length(unique(results["rhoS"])))\n")
    end

    println("end ZeroDeltaPostSampler")
end

function test_fixeddelta(
    simulator,
    setting,
    folder
)
    println("start FixedDeltaPostSampler")
    sampler_name = "FixedDelta"
    mkpath(folder)
    sampler = FixedDeltaPostSampler(
        simulator.y[1:setting["T"], :],
        simulator.W,
        simulator.feature[1:setting["T"], :, :]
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
        rhoS_prop_scale=rhoS_prop_scale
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
    combined_plot = plot(plots..., layout = (3, 3), size = (1000, 600))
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
    combined_plot = plot(plots..., layout = (3, 3), size = (1000, 600))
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
    simulator,
    setting,
    folder
)
    println("start TemporalDeltaPostSampler")
    sampler_name = "TemporalDelta"
    mkpath(folder)
    sampler = TemporalDeltaPostSampler(
        simulator.y[1:setting["T"], :],
        simulator.W,
        simulator.feature[1:setting["T"], :, :]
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
        rhoS_prop_scale=rhoS_prop_scale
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
    combined_plot = plot(plots..., layout = (3, 3), size = (1000, 600))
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
    combined_plot = plot(plots..., layout = (3, 3), size = (1000, 600))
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
    simulator,
    setting,
    folder
)
    println("start SpatialDeltaPostSampler")
    sampler_name = "SpatialDelta"
    mkpath(folder)
    sampler = SpatialDeltaPostSampler(
        simulator.y[1:setting["T"], :],
        simulator.W,
        simulator.feature[1:setting["T"], :, :]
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
        rhoS_prop_scale=rhoS_prop_scale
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
    combined_plot = plot(plots..., layout = (3, 3), size = (1000, 600))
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
    combined_plot = plot(plots..., layout = (3, 3), size = (1000, 600))
    savefig(combined_plot, joinpath(folder, "histogram.png"))

    # plot for delta
    mkpath(joinpath(folder, "plot_of_delta"))
    for i in 1:(trunc(Int, simulator.K/12)+1)
        plots = []
        for j in 1:min(12, simulator.K - 12*(i-1))
            p = plot(lagged_results["delta"][:, 12*(i-1)+j], title="delta_$(12*(i-1)+j)", label=nothing)
            push!(plots, p)
        end
        combined_plot = plot(plots..., layout = (4, 3), size = (1000, 800))
        savefig(combined_plot, joinpath(folder, "plot_of_delta/plot_of_delta_$i.png"))

        plots = []
        for j in 1:min(12, simulator.K - 12*(i-1))
            p = histogram(lagged_results["delta"][:, 12*(i-1)+j], title="delta_$(12*(i-1)+j)", label=nothing)
            push!(plots, p)
        end
        combined_plot = plot(plots..., layout = (4, 3), size = (1000, 800))
        savefig(combined_plot, joinpath(folder, "plot_of_delta/histogram_of_delta_$i.png"))
    end

    # log
    open(joinpath(folder, "log.txt"), "w") do file
        for i in 1:simulator.K
            write(file, "number of unique delta_$i: $(length(unique(results["delta"][:, i])))\n")
        end
        write(file, "number of unique tau2: $(length(unique(results["tau2"])))\n")
        write(file, "number of unique rhoS: $(length(unique(results["rhoS"])))\n")
    end
    println("end SpatialDeltaPostSampler")
end