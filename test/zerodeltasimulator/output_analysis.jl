using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Random, JLD2, YAML, Plots, Printf, Statistics, LinearAlgebra, Distributions, ProgressMeter, CSV, DataFrames, MvNormalCDF
using EFsCsn
include(joinpath(@__DIR__, "..", "functions_for_output_analysis.jl"))

function load_yaml(file_path::String)
    open(file_path, "r") do file
        YAML.load(file)
    end
end

# thetaの理論的Skewnessを(T x K)行列として計算する
# Skewness(z_i) = b*(2b^2-1) * sum_j(gamma_j * delta_j * Sigma^{1/2}_{i,j})^3 / Sigma_{i,i}^{3/2}
# ただし Sigma = kron(invD, Omega) (AR+CAR共分散), Sigma^{1/2} = kron(invD_c, Omega_s)
# invD_c: cholesky(invD).L, Omega_s: sqrt(Omega)
function compute_skewness_matrix(post_sampler, W, T, K, tau2, rhoT, rhoS, delta_params)
    b = sqrt(2 / pi)

    # 空間共分散 Omega = tau2 * inv(Q), Omega_s = sqrt(Omega)
    Q = Symmetric(rhoS * (Diagonal(sum(W, dims=2)[:]) - W) + (1 - rhoS) * I(K))
    Omega = tau2 * inv(Q)
    Omega_s = sqrt(Symmetric(Omega))

    # 時間精度行列 D, invD, invD_c (Choleskyの下三角因子)
    D = Symmetric(create_D(T, rhoT))
    invD = inv(D)
    invD_c = cholesky(Symmetric(invD)).L

    # (T x K) の gamma, delta 配列を構築
    # 位置 j = (t'-1)*K + k' が時刻t'・地点k'に対応 (空間優先の順序)
    if post_sampler == "zerodeltapostsampler"
        # delta = 0 なのでSkewnessは自明に0
        return zeros(T, K)
    elseif post_sampler == "fixeddeltapostsampler"
        delta_s = delta_params  # スカラー
        gamma_s = 1.0 / sqrt(1 - b^2 * delta_s^2)
        gamma_arr = fill(gamma_s, T, K)
        delta_arr = fill(delta_s, T, K)
    elseif post_sampler == "temporaldeltapostsampler"
        delta_t = delta_params  # 長さTのベクトル
        gamma_t = 1.0 ./ sqrt.(1 .- b^2 .* delta_t .^ 2)
        gamma_arr = repeat(reshape(gamma_t, T, 1), 1, K)
        delta_arr = repeat(reshape(delta_t, T, 1), 1, K)
    elseif post_sampler == "spatialdeltapostsampler"
        delta_k = delta_params  # 長さKのベクトル
        gamma_k = 1.0 ./ sqrt.(1 .- b^2 .* delta_k .^ 2)
        gamma_arr = repeat(reshape(gamma_k, 1, K), T, 1)
        delta_arr = repeat(reshape(delta_k, 1, K), T, 1)
    end

    # num_mat[t, k] = sum_{t',k'} (gamma[t',k'] * delta[t',k'] * invD_c[t,t'] * Omega_s[k,k'])^3
    #               = (invD_c.^3 * (A.^3 * Omega_s.^3))[t, k]
    # ただし A = gamma_arr .* delta_arr (T x K)
    A = gamma_arr .* delta_arr              # T x K
    OmegaS3 = Omega_s .^ 3                 # K x K (要素ごとの3乗)
    invDc3 = Matrix(invD_c) .^ 3           # T x T (要素ごとの3乗)
    num_mat = invDc3 * ((A .^ 3) * OmegaS3)  # T x K

    # 分母: (invD[t,t] * Omega[k,k])^(3/2)
    invD_diag = diag(invD)   # T-ベクトル
    Omega_diag = diag(Omega)  # K-ベクトル
    sigma_ii_mat = invD_diag * Omega_diag'  # T x K (外積)

    skewness_mat = b * (2 * b^2 - 1) .* num_mat ./ (sigma_ii_mat .^ 1.5)
    return skewness_mat
end

function rmse(
    post_sampler,
    dict_true,
    samples,
    setting,
    W
)
    N = setting["num_sample"]
    T = setting["T"]
    K = size(samples["theta"], 3)

    rmse_list = [sqrt(sum(sum([(samples["theta"][:, t, k] .- dict_true["theta"][t, k]).^2 for t in 1:T for k in 1:K])) / (N * T * K))]
    if post_sampler == "zerodeltapostsampler"
        append!(rmse_list, [sqrt(sum([(abs(randn()) - 0.0)^2 for t in 1:T for k in 1:K])) / (T * K)])
    else
        append!(rmse_list, [sqrt(sum(sum([(samples["alpha"][:, t, k] .- 0.0).^2 for t in 1:T for k in 1:K])) / (N * T * K))])
    end
    append!(rmse_list, [sqrt(sum((samples["beta"][:, i] .- dict_true["beta"][i]).^2) / N) for i in 1:size(samples["beta"], 2)])
    append!(rmse_list, [sqrt(sum((sqrt.(samples["sigma2"]) .- sqrt(dict_true["sigma2"])).^2) / N)])
    append!(rmse_list, [sqrt(sum((samples["rhoT"] .- dict_true["rhoT"]).^2) / N)])
    if post_sampler == "zerodeltapostsampler"
        mse = 0
        delta_true = 0.0
        lambda_true = delta_true ./ sqrt.(1 .- delta_true.^2)
        mse += sum((0.0 .- lambda_true).^2)
        append!(rmse_list, [sqrt(mse / K)])
    elseif post_sampler == "fixeddeltapostsampler"
        mse = 0
        for n in 1:N
            delta = samples["delta"][n]
            lambda = delta ./ sqrt.(1 .- delta.^2)
            delta_true = 0.0
            lambda_true = delta_true ./ sqrt.(1 .- delta_true.^2)
            mse += sum((lambda .- lambda_true).^2)
        end
        append!(rmse_list, [sqrt(mse / N / T)])
    elseif post_sampler == "temporaldeltapostsampler"
        mse = 0
        for n in 1:N
            delta = samples["delta"][n, :]
            lambda = delta ./ sqrt.(1 .- delta.^2)
            delta_true = 0.0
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
                delta_true = 0.0
                lambda_true = delta_true ./ sqrt.(1 .- delta_true.^2)
                mse += sum((lambda .- lambda_true).^2)
            end
        end
        append!(rmse_list, [sqrt(mse / N / T / K)])
    end
    append!(rmse_list, [sqrt(sum((sqrt.(samples["tau2"]) .- dict_true["tau2"]).^2) / N)])
    append!(rmse_list, [sqrt(sum((samples["rhoS"] .- dict_true["rhoS"]).^2) / N)])

    # Skewness RMSE
    # 真のデータ生成モデルはzerodelta (delta=0) なので真のSkewnessは全成分で0
    mse_skew = 0.0
    for n in 1:N
        if post_sampler == "zerodeltapostsampler"
            delta_params = 0.0
        elseif post_sampler == "fixeddeltapostsampler"
            delta_params = samples["delta"][n]
        elseif post_sampler == "temporaldeltapostsampler"
            delta_params = samples["delta"][n, :]
        elseif post_sampler == "spatialdeltapostsampler"
            delta_params = samples["delta"][n, :]
        end
        skew_mat = compute_skewness_matrix(
            post_sampler, W, T, K,
            samples["tau2"][n], samples["rhoT"][n], samples["rhoS"][n],
            delta_params
        )
        mse_skew += sum(skew_mat .^ 2)
    end
    append!(rmse_list, [sqrt(mse_skew / N / T / K)])

    return rmse_list
end

# functions_for_output_analysis.jlの同名関数を上書き: Skewness列を追加
function output_analysis_for_each_simulator(folder_parent)
    folder = joinpath(folder_parent, "output")
    setting = load_yaml(joinpath(folder_parent, "setting.yaml"))
    mkpath(joinpath(folder_parent, "output_analysis"))

    items = readdir(folder)
    directories = filter(item -> isdir(joinpath(folder, item)), items)
    directories = sort(directories, by=s -> parse(Int, s))
    num_dir = length(directories)

    for post_sampler in ["zerodeltapostsampler", "fixeddeltapostsampler", "temporaldeltapostsampler", "spatialdeltapostsampler"]
        println("start analysis of $post_sampler")

        rmse_list = zeros(num_dir, 8 + setting["feature_dim"])  # +1 for skewness
        lmpl_list = zeros(num_dir)
        flmpl_list = zeros(num_dir)
        fes_list = zeros(num_dir)
        frmse_list = zeros(num_dir)

        @showprogress for (i, directory_path) in enumerate(directories)
            directory = joinpath(folder, directory_path)
            W = Matrix(DataFrame(CSV.File(joinpath(directory, "observations/W.csv"), header=false)))
            K = size(W, 1)
            T = setting["T"]
            T_future = setting["T_future"]
            dim = setting["feature_dim"]
            y_all = Matrix(DataFrame(CSV.File(joinpath(directory, "observations/y.csv"), header=false)))
            y = y_all[1:T, :]
            y_future = y_all[T+1:T+T_future, :]
            feature_all = permutedims(reshape(Matrix(DataFrame(CSV.File(joinpath(directory, "observations/feature.csv"), header=false))), K, T+T_future, dim), [2, 1, 3])
            feature = feature_all[1:T, :, :]
            feature_future = feature_all[T+1:T+T_future, :, :]

            dict_true = JLD2.load(joinpath(directory, "true_parameters.jld2"))["dict_true"]

            samples = JLD2.load(joinpath(directory, joinpath(post_sampler, "samples.jld2")))["lagged_results"]

            rmse_list[i, :] = rmse(
                post_sampler,
                dict_true,
                samples,
                setting,
                W
            )
            lmpl_list[i] = lmpl(
                y,
                feature,
                samples,
                setting
            )
            flmpl_list[i] = flmpl(
                post_sampler,
                y_future,
                W,
                feature_future,
                samples,
                setting
            )
            fes, frmse = fes_and_frmse(
                post_sampler,
                y_future,
                W,
                feature_future,
                samples,
                setting
            )
            fes_list[i] = fes
            frmse_list[i] = frmse
        end

        col_name = ["theta", "alpha"]
        append!(col_name, ["beta_$i" for i in 1:setting["feature_dim"]])
        append!(col_name, ["sigma", "rhoT", "lambda", "tau", "rhoS", "skewness"])
        df = DataFrame(rmse_list, :auto)
        rename!(df, names(df) .=> col_name)
        CSV.write(joinpath(joinpath(folder_parent, "output_analysis"), "rmse_$post_sampler.csv"), df)

        df = DataFrame(hcat(lmpl_list, flmpl_list, fes_list, frmse_list), :auto)
        rename!(df, names(df) .=> ["lmpl", "flmpl", "fes", "frmse"])
        CSV.write(joinpath(joinpath(folder_parent, "output_analysis"), "accuracy_$post_sampler.csv"), df)
    end
end

function output_analysis()
    folder_parent = @__DIR__
    output_analysis_for_each_simulator(folder_parent)
end

if abspath(PROGRAM_FILE) == @__FILE__
    output_analysis()
end
