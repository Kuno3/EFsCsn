function logsumexp(values::Array{Float64})
    # 最大値を見つける
    max_val = maximum(values)

    # 安定した方法でlog-sum-expを計算
    sum_exp = sum(exp.(values .- max_val))
    return log(sum_exp) + max_val
end

function lmpl(
    y,
    feature,
    samples,
    setting
)
    N = setting["num_sample"]
    T = setting["T"]
    K = size(samples["theta"], 3)
    each_lmpl_list = zeros(N)
    for j in 1:N
        sigma2 = samples["sigma2"][j]
        beta = samples["beta"][j, :]
        theta = samples["theta"][j, :, :]
        each_lmpl = 0
        for t in 1:T
            each_lmpl += - K / 2 * log(2 * pi * sigma2)
            each_lmpl += - sum((y[t, :] - feature[t, :, :] * beta - theta[t, :]).^2) / (2 * sigma2)
        end
        each_lmpl_list[j] = each_lmpl
    end
    return - logsumexp(-each_lmpl_list) + log(N)
end

function create_D(N, a)
    # N x N zero matrix
    matrix = zeros(Float64, N, N)
    
    # Set diagonal elements and adjacent elements
    for i in 1:N
        matrix[i, i] = (i < N) ? (1 + a^2) : 1  # Diagonal element
        if i > 1
            matrix[i, i - 1] = -a  # Left adjacent element
        end
        if i < N
            matrix[i, i + 1] = -a  # Right adjacent element
        end
    end
    
    return matrix
end

function ll_zerodelta(
    y,
    W,
    feature,
    theta_init,
    beta,
    sigma2,
    rhoT,
    tau2,
    rhoS
)
    T, K, dim = size(feature)
    y_flatten = y'[:]
    feature_reshaped = reshape(permutedims(feature, [2, 1, 3]), T * K, dim)

    Q = Symmetric(rhoS * (Diagonal(sum(W, dims=2)[:]) - W) + (1-rhoS) * I(K))
    invQ = inv(Q)
    D = Symmetric(create_D(T, rhoT))
    invD = inv(D)

    ll = 0

    cov_y = tau2 * kron(invD, invQ) + sigma2 * I(T * K)
    mu_y = feature_reshaped * beta + repeat(rhoT * theta_init, T)
    ll -= 0.5 * T * K * log(2*pi)
    ll -= 0.5 * logdet(cov_y)
    ll -= 0.5 * (y_flatten - mu_y)' * (cov_y \ (y_flatten - mu_y))
    return ll
end

function ll_fixeddelta(
    y,
    W,
    feature,
    theta_init,
    beta,
    sigma2,
    rhoT,
    delta,
    tau2,
    rhoS
)
    T, K, dim = size(feature)
    y_flatten = y'[:]
    feature_reshaped = reshape(permutedims(feature, [2, 1, 3]), T * K, dim)

    b = sqrt(2 / pi)
    gamma = 1 / sqrt(1-b^2*delta^2)

    Q = Symmetric(rhoS * (Diagonal(sum(W, dims=2)[:]) - W) + (1-rhoS) * I(K))
    Omega = tau2 * inv(Q)
    Omega_s = sqrt(Omega)
    D = Symmetric(create_D(T, rhoT))
    invD = inv(D)
    invD_c = cholesky(invD).L

    ll = 0

    cov_y = gamma^2 * kron(invD, Omega) + sigma2 * I
    mu_y = feature_reshaped * beta + repeat(rhoT*theta_init, T) - b * gamma * delta * kron(invD_c, Omega_s) * ones(T*K)
    ll -= 0.5 * T * K * log(2*pi)
    ll -= 0.5 * logdet(cov_y)
    ll -= 0.5 * (y_flatten - mu_y)' * (cov_y \ (y_flatten - mu_y))

    cov_y_and_alpha = gamma * delta * (kron(invD_c, Omega_s))'
    conditional_mean_alpha = cov_y_and_alpha * (cov_y \ (y_flatten - mu_y))
    conditional_cov_alpha = I - cov_y_and_alpha * (cov_y \ cov_y_and_alpha')

    ll += mvnormcdf(
        conditional_mean_alpha,
        conditional_cov_alpha,
        zeros(T * K),
        Inf * ones(T * K)
    )[1]

    ll += T * K * log(2)
    return ll
end

function ll_temporaldelta(
    y,
    W,
    feature,
    theta_init,
    beta,
    sigma2,
    rhoT,
    delta,
    tau2,
    rhoS
)
    T, K, dim = size(feature)
    y_flatten = y'[:]
    feature_reshaped = reshape(permutedims(feature, [2, 1, 3]), T * K, dim)

    b = sqrt(2 / pi)
    Delta = kron(Diagonal(delta), I(K))
    Gamma = kron(Diagonal(1 ./ sqrt.(1 .- b^2*delta.^2)), I(K))

    Q = Symmetric(rhoS * (Diagonal(sum(W, dims=2)[:]) - W) + (1-rhoS) * I(K))
    Omega = tau2 * inv(Q)
    Omega_s = sqrt(Omega)
    D = Symmetric(create_D(T, rhoT))
    invD = inv(D)
    invD_c = cholesky(invD).L

    ll = 0

    cov_y = kron(invD_c, Omega_s) * Gamma * Gamma * kron(invD_c, Omega_s)' + sigma2 * I
    mu_y = feature_reshaped * beta + repeat(rhoT*theta_init, T) - b * kron(invD_c, Omega_s) * Gamma * Delta * ones(T*K)
    ll -= 0.5 * T * K * log(2*pi)
    ll -= 0.5 * logdet(cov_y)
    ll -= 0.5 * (y_flatten - mu_y)' * (cov_y \ (y_flatten - mu_y))

    cov_y_and_alpha = Delta * Gamma * (kron(invD_c, Omega_s))'
    conditional_mean_alpha = cov_y_and_alpha * (cov_y \ (y_flatten - mu_y))
    conditional_cov_alpha = I - cov_y_and_alpha * (cov_y \ cov_y_and_alpha')

    ll += mvnormcdf(
        conditional_mean_alpha,
        conditional_cov_alpha,
        zeros(T * K),
        Inf * ones(T * K)
    )[1]

    ll += T * K * log(2)
    return ll
end

function ll_spatialdelta(
    y,
    W,
    feature,
    theta_init,
    beta,
    sigma2,
    rhoT,
    delta,
    tau2,
    rhoS
)
    T, K, dim = size(feature)
    y_flatten = y'[:]
    feature_reshaped = reshape(permutedims(feature, [2, 1, 3]), T * K, dim)

    b = sqrt(2 / pi)
    Delta = kron(I(T), Diagonal(delta))
    Gamma = kron(I(T), Diagonal(1 ./ sqrt.(1 .- b^2*delta.^2)))

    Q = Symmetric(rhoS * (Diagonal(sum(W, dims=2)[:]) - W) + (1-rhoS) * I(K))
    Omega = tau2 * inv(Q)
    Omega_s = sqrt(Omega)
    D = Symmetric(create_D(T, rhoT))
    invD = inv(D)
    invD_c = cholesky(invD).L

    ll = 0

    cov_y = kron(invD_c, Omega_s) * Gamma * Gamma * kron(invD_c, Omega_s)' + sigma2 * I
    mu_y = feature_reshaped * beta + repeat(rhoT*theta_init, T) - b * kron(invD_c, Omega_s) * Gamma * Delta * ones(T*K)
    ll -= 0.5 * T * K * log(2*pi)
    ll -= 0.5 * logdet(cov_y)
    ll -= 0.5 * (y_flatten - mu_y)' * (cov_y \ (y_flatten - mu_y))

    cov_y_and_alpha = Delta * Gamma * (kron(invD_c, Omega_s))'
    conditional_mean_alpha = cov_y_and_alpha * (cov_y \ (y_flatten - mu_y))
    conditional_cov_alpha = I - cov_y_and_alpha * (cov_y \ cov_y_and_alpha')

    ll += mvnormcdf(
        conditional_mean_alpha,
        conditional_cov_alpha,
        zeros(T * K),
        Inf * ones(T * K)
    )[1]

    ll += T * K * log(2)
    return ll
end

function flmpl(
    post_sampler,
    y_future,
    W,
    feature_future,
    samples,
    setting
)
    N = setting["num_sample"]
    T = setting["T"]
    T_future = setting["T_future"]
    each_flmpl_list = zeros(N)
    if post_sampler == "zerodeltapostsampler"
        for i in 1:N
            each_flmpl_list[i] = ll_zerodelta(
                y_future,
                W,
                feature_future,
                samples["theta"][i, T, :],
                samples["beta"][i, :],
                samples["sigma2"][i],
                samples["rhoT"][i],
                samples["tau2"][i],
                samples["rhoS"][i]
            )
        end
    elseif post_sampler == "fixeddeltapostsampler"
        for i in 1:N
            each_flmpl_list[i] = ll_fixeddelta(
                y_future,
                W,
                feature_future,
                samples["theta"][i, T, :],
                samples["beta"][i, :],
                samples["sigma2"][i],
                samples["rhoT"][i],
                samples["delta"][i],
                samples["tau2"][i],
                samples["rhoS"][i]
            )
        end
    elseif post_sampler == "temporaldeltapostsampler"
        for i in 1:N
            lambda = rand(Normal(samples["mu_delta"][i], sqrt(samples["nu2_delta"][i])), T_future)
            delta = lambda ./ sqrt.(1.0 .+ lambda.^2)
            each_flmpl_list[i] = ll_temporaldelta(
                y_future,
                W,
                feature_future,
                samples["theta"][i, T, :],
                samples["beta"][i, :],
                samples["sigma2"][i],
                samples["rhoT"][i],
                delta,
                samples["tau2"][i],
                samples["rhoS"][i]
            )
        end
    elseif post_sampler == "spatialdeltapostsampler"
        for i in 1:N
            each_flmpl_list[i] = ll_spatialdelta(
                y_future,
                W,
                feature_future,
                samples["theta"][i, T, :],
                samples["beta"][i, :],
                samples["sigma2"][i],
                samples["rhoT"][i],
                samples["delta"][i, :],
                samples["tau2"][i],
                samples["rhoS"][i]
            )
        end
    end
    return logsumexp(each_flmpl_list) - log(N)
end

function predict(
    post_sampler,
    W,
    feature_future,
    samples,
    setting
)
    N = setting["num_sample"]
    T = setting["T"]
    T_future = setting["T_future"]
    K = size(samples["theta"], 3)
    y_pred_list = zeros(N, T_future, K)
    if post_sampler == "zerodeltapostsampler"
        for i in 1:N
            simulator = ZeroDeltaSimulator(
                T_future,
                W,
                feature_future,
                beta=samples["beta"][i, :],
                sigma2=samples["sigma2"][i],
                rhoT=samples["rhoT"][i],
                tau2=samples["tau2"][i],
                rhoS=samples["rhoS"][i],
                seed=rand(1:100000000),
                theta_init=samples["theta"][i, T, :],
            )
            simulate(simulator)
            y_pred_list[i, :, :] = simulator.y
        end
    elseif post_sampler == "fixeddeltapostsampler"
        for i in 1:N
            simulator = FixedDeltaSimulator(
                T_future,
                W,
                feature_future,
                beta=samples["beta"][i, :],
                sigma2=samples["sigma2"][i],
                rhoT=samples["rhoT"][i],
                delta=samples["delta"][i],
                tau2=samples["tau2"][i],
                rhoS=samples["rhoS"][i],
                seed=rand(1:100000000),
                theta_init=samples["theta"][i, T, :]
            )
            simulate(simulator)
            y_pred_list[i, :, :] = simulator.y
        end
    elseif post_sampler == "temporaldeltapostsampler"
        for i in 1:N
            lambda = rand(Normal(samples["mu_delta"][i], sqrt(samples["nu2_delta"][i])), T_future)
            simulator = TemporalDeltaSimulator(
                T_future,
                W,
                feature_future,
                beta=samples["beta"][i, :],
                sigma2=samples["sigma2"][i],
                rhoT=samples["rhoT"][i],
                delta=lambda ./ sqrt.(1.0 .+ lambda.^2),
                tau2=samples["tau2"][i],
                rhoS=samples["rhoS"][i],
                seed=rand(1:100000000),
                theta_init=samples["theta"][i, T, :]
            )
            simulate(simulator)
            y_pred_list[i, :, :] = simulator.y
        end
    elseif post_sampler == "spatialdeltapostsampler"
        for i in 1:N
            simulator = SpatialDeltaSimulator(
                T_future,
                W,
                feature_future,
                beta=samples["beta"][i, :],
                sigma2=samples["sigma2"][i],
                rhoT=samples["rhoT"][i],
                delta=samples["delta"][i, :],
                tau2=samples["tau2"][i],
                rhoS=samples["rhoS"][i],
                seed=rand(1:100000000),
                theta_init=samples["theta"][i, T, :]
            )
            simulate(simulator)
            y_pred_list[i, :, :] = simulator.y
        end
    end
    return y_pred_list
end

function energy_score(samples::Matrix, obs::Vector)
    N = size(samples, 1)
    sum1 = sum(norm(samples[i, :] - obs) for i in 1:N) / N
    sum2 = sum(norm(samples[i, :] - samples[j, :]) for i in 1:N, j in 1:N) / (2 * N^2)
    crps = sum1 - sum2
    return crps
end

function fes_and_frmse(
    post_sampler,
    y_future,
    W,
    feature_future,
    samples,
    setting
)
    N = setting["num_sample"]
    T = setting["T"]
    T_future = setting["T_future"]
    K = size(samples["theta"], 3)

    y_pred_list = predict(
        post_sampler,
        W,
        feature_future,
        samples,
        setting
    )

    fes = energy_score(reshape(permutedims(y_pred_list, [1, 3, 2]), N, T_future * K), y_future'[:])
    fmse = 0
    for t in 1:T_future
        for k in 1:K
            fmse += sum((y_future[t, k] .- y_pred_list[:, t, k]) .^ 2) / T_future / K / N
        end
    end
    frmse = sqrt(fmse)

    return fes, frmse
end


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

        rmse_list = zeros(num_dir, 7+setting["feature_dim"])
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
                setting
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
        append!(col_name, ["sigma", "rhoT", "lambda", "tau", "rhoS"])
        df = DataFrame(rmse_list, :auto)
        rename!(df, names(df) .=> col_name)
        CSV.write(joinpath(joinpath(folder_parent, "output_analysis"), "rmse_$post_sampler.csv"), df)
        
        df = DataFrame(hcat(lmpl_list, flmpl_list, fes_list, frmse_list), :auto)
        rename!(df, names(df) .=> ["lmpl", "flmpl", "fes", "frmse"])
        CSV.write(joinpath(joinpath(folder_parent, "output_analysis"), "accuracy_$post_sampler.csv"), df)
    end
end