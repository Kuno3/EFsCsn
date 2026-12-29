using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))
using JLD2, CSV, DataFrames, Statistics, YAML, Printf

function load_yaml(file_path::String)
    open(file_path, "r") do file
        YAML.load(file)
    end
end

# ---------------------------------------------------------------
# Returns (coverage_vec, width_vec) for all parameters in one dir
# ---------------------------------------------------------------
function coverage_and_width(simulator_type, post_sampler, dict_true, samples, setting)
    N = setting["num_sample"]
    T = setting["T"]
    K = size(samples["theta"], 3)
    q = (0.05, 0.95)
    ci(v)          = (quantile(v, q[1]), quantile(v, q[2]))
    in_ci(lo,hi,x) = Float64(lo <= x <= hi)
    width(lo, hi)  = hi - lo

    # ---- theta ----
    cov_theta = 0.0; wid_theta = 0.0
    for t in 1:T, k in 1:K
        lo, hi = ci(samples["theta"][:, t, k])
        cov_theta += in_ci(lo, hi, dict_true["theta"][t, k])
        wid_theta += width(lo, hi)
    end
    cov_theta /= T*K;  wid_theta /= T*K

    # ---- alpha ----
    if post_sampler == "zerodeltapostsampler"
        cov_alpha = 0.0;  wid_alpha = 0.0
    else
        true_alpha_tk(t,k) = haskey(dict_true,"alpha") ? dict_true["alpha"][t,k] : 0.0
        cov_alpha = 0.0;  wid_alpha = 0.0
        for t in 1:T, k in 1:K
            lo, hi = ci(samples["alpha"][:, t, k])
            cov_alpha += in_ci(lo, hi, true_alpha_tk(t, k))
            wid_alpha += width(lo, hi)
        end
        cov_alpha /= T*K;  wid_alpha /= T*K
    end

    # ---- beta_i ----
    dim = size(samples["beta"], 2)
    cov_beta = Float64[]; wid_beta = Float64[]
    for i in 1:dim
        lo, hi = ci(samples["beta"][:, i])
        push!(cov_beta, in_ci(lo, hi, dict_true["beta"][i]))
        push!(wid_beta, width(lo, hi))
    end

    # ---- sigma = sqrt(sigma2) ----
    s_sigma = sqrt.(samples["sigma2"])
    lo, hi  = ci(s_sigma)
    cov_sigma = in_ci(lo, hi, sqrt(dict_true["sigma2"]))
    wid_sigma = width(lo, hi)

    # ---- rhoT ----
    lo, hi   = ci(samples["rhoT"])
    cov_rhoT = in_ci(lo, hi, dict_true["rhoT"])
    wid_rhoT = width(lo, hi)

    # ---- lambda ----
    if simulator_type == "zerodelta" || !haskey(dict_true, "delta")
        lambda_true_type = "scalar";  lambda_true = 0.0
    elseif simulator_type == "fixeddelta"
        d = dict_true["delta"]
        lambda_true_type = "scalar";  lambda_true = d / sqrt(1 - d^2)
    elseif simulator_type == "temporaldelta"
        d = dict_true["delta"][1:T]
        lambda_true_type = "Tvec";    lambda_true = d ./ sqrt.(1 .- d.^2)
    elseif simulator_type == "spatialdelta"
        d = dict_true["delta"]
        lambda_true_type = "Kvec";    lambda_true = d ./ sqrt.(1 .- d.^2)
    end

    function lambda_ci_stats(lam_s_cols, true_vals, true_type, dims)
        # lam_s_cols: N × D matrix; true_vals: scalar or vector; dims: (D,) or (D1,D2)
        c = 0.0;  w = 0.0;  n = 0
        if true_type == "scalar"
            for j in 1:size(lam_s_cols,2)
                lo, hi = ci(lam_s_cols[:, j])
                c += in_ci(lo, hi, true_vals);  w += width(lo, hi);  n += 1
            end
        elseif length(dims) == 1
            # element-wise
            for j in 1:size(lam_s_cols,2)
                lo, hi = ci(lam_s_cols[:, j])
                c += in_ci(lo, hi, true_vals[j]);  w += width(lo, hi);  n += 1
            end
        elseif length(dims) == 2
            # cross (T×K or K×T)
            for j in 1:size(lam_s_cols,2), tv in true_vals
                lo, hi = ci(lam_s_cols[:, j])
                c += in_ci(lo, hi, tv);  w += width(lo, hi);  n += 1
            end
        end
        return c/n, w/n
    end

    if post_sampler == "zerodeltapostsampler"
        if lambda_true_type == "scalar"
            cov_lambda = in_ci(0.0,0.0,lambda_true);  wid_lambda = 0.0
        else
            cov_lambda = mean(in_ci(0.0,0.0,lv) for lv in lambda_true);  wid_lambda = 0.0
        end
    elseif post_sampler == "fixeddeltapostsampler"
        lam_s = reshape(samples["delta"] ./ sqrt.(1 .- samples["delta"].^2), N, 1)
        lo, hi = ci(lam_s[:,1])
        if lambda_true_type == "scalar"
            cov_lambda = in_ci(lo,hi,lambda_true);  wid_lambda = width(lo,hi)
        else
            cov_lambda = mean(in_ci(lo,hi,lv) for lv in lambda_true)
            wid_lambda = width(lo,hi)
        end
    elseif post_sampler == "temporaldeltapostsampler"
        lam_s = samples["delta"] ./ sqrt.(1 .- samples["delta"].^2)  # N×T
        if lambda_true_type == "scalar"
            cov_lambda, wid_lambda = lambda_ci_stats(lam_s, lambda_true, "scalar", (T,))
        elseif lambda_true_type == "Tvec"
            cov_lambda, wid_lambda = lambda_ci_stats(lam_s, lambda_true, "vec", (T,))
        elseif lambda_true_type == "Kvec"
            cov_lambda, wid_lambda = lambda_ci_stats(lam_s, lambda_true, "cross", (T,K))
        end
    elseif post_sampler == "spatialdeltapostsampler"
        lam_s = samples["delta"] ./ sqrt.(1 .- samples["delta"].^2)  # N×K
        if lambda_true_type == "scalar"
            cov_lambda, wid_lambda = lambda_ci_stats(lam_s, lambda_true, "scalar", (K,))
        elseif lambda_true_type == "Tvec"
            cov_lambda, wid_lambda = lambda_ci_stats(lam_s, lambda_true, "cross", (K,T))
        elseif lambda_true_type == "Kvec"
            cov_lambda, wid_lambda = lambda_ci_stats(lam_s, lambda_true, "vec", (K,))
        end
    end

    # ---- tau = sqrt(tau2) ----
    s_tau = sqrt.(samples["tau2"])
    lo, hi  = ci(s_tau)
    cov_tau = in_ci(lo, hi, sqrt(dict_true["tau2"]))
    wid_tau = width(lo, hi)

    # ---- rhoS ----
    lo, hi   = ci(samples["rhoS"])
    cov_rhoS = in_ci(lo, hi, dict_true["rhoS"])
    wid_rhoS = width(lo, hi)

    cov_vec = vcat([cov_theta, cov_alpha], cov_beta, [cov_sigma, cov_rhoT, cov_lambda, cov_tau, cov_rhoS])
    wid_vec = vcat([wid_theta, wid_alpha], wid_beta, [wid_sigma, wid_rhoT, wid_lambda, wid_tau, wid_rhoS])
    return cov_vec, wid_vec
end

# ---------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------
simulators = [
    ("zerodelta",     joinpath(@__DIR__, "..", "zerodeltasimulator")),
    ("fixeddelta",    joinpath(@__DIR__, "..", "fixeddeltasimulator")),
    ("temporaldelta", joinpath(@__DIR__, "..", "temporaldeltasimulator")),
    ("spatialdelta",  joinpath(@__DIR__, "..", "spatialdeltasimulator")),
]
post_samplers = ["zerodeltapostsampler","fixeddeltapostsampler",
                 "temporaldeltapostsampler","spatialdeltapostsampler"]

for (simulator_type, folder_parent) in simulators
    println("\n========== Simulator: $simulator_type ==========")
    folder  = joinpath(folder_parent, "output")
    setting = load_yaml(joinpath(folder_parent, "setting.yaml"))

    items       = readdir(folder)
    directories = sort(filter(i -> isdir(joinpath(folder, i)), items), by=s -> parse(Int, s))
    num_dir     = length(directories)

    col_name = ["theta","alpha"]
    append!(col_name, ["beta_$i" for i in 1:setting["feature_dim"]])
    append!(col_name, ["sigma","rhoT","lambda","tau","rhoS"])

    for post_sampler in post_samplers
        println("  $post_sampler")
        cov_mat = zeros(num_dir, length(col_name))
        wid_mat = zeros(num_dir, length(col_name))

        for (i, dir_name) in enumerate(directories)
            directory = joinpath(folder, dir_name)
            dict_true = JLD2.load(joinpath(directory, "true_parameters.jld2"))["dict_true"]
            samples   = JLD2.load(joinpath(directory, post_sampler, "samples.jld2"))["lagged_results"]
            cv, wd = coverage_and_width(simulator_type, post_sampler, dict_true, samples, setting)
            cov_mat[i, :] = cv
            wid_mat[i, :] = wd
        end

        # Save CSVs
        df_cov = DataFrame(cov_mat, :auto); rename!(df_cov, names(df_cov) .=> col_name)
        df_wid = DataFrame(wid_mat, :auto); rename!(df_wid, names(df_wid) .=> col_name)
        CSV.write(joinpath(folder_parent, "output_analysis", "coverage_$(post_sampler).csv"), df_cov)
        CSV.write(joinpath(folder_parent, "output_analysis", "ciwidth_$(post_sampler).csv"),  df_wid)
    end
end

# ---------------------------------------------------------------
# Summary table: mean coverage and mean CI width
# ---------------------------------------------------------------
for (label, file_prefix) in [("MEAN 90% COVERAGE", "coverage"), ("MEAN CI WIDTH", "ciwidth")]
    println("\n\n============================================================")
    println("$label TABLE")
    println("============================================================")
    for (simulator_type, folder_parent) in simulators
        println("\n--- Simulator: $simulator_type ---")
        header_printed = false
        for post_sampler in post_samplers
            csv_path = joinpath(folder_parent, "output_analysis", "$(file_prefix)_$(post_sampler).csv")
            df   = CSV.read(csv_path, DataFrame)
            vals = [mean(df[!, col]) for col in names(df)]
            if !header_printed
                println(join(["post_sampler"; names(df)], ","))
                header_printed = true
            end
            println(join([post_sampler; [@sprintf("%.3f", v) for v in vals]], ","))
        end
    end
end

println("\nDone!")
