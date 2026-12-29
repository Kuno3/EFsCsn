using Pkg
Pkg.activate(".")
using JLD2, CSV, DataFrames, Statistics, YAML, Printf

function load_yaml(file_path::String)
    open(file_path, "r") do file
        YAML.load(file)
    end
end

# ---------------------------------------------------------------
# 90% credible interval coverage for one directory
# ---------------------------------------------------------------
function coverage_dir(simulator_type, post_sampler, dict_true, samples, setting)
    N  = setting["num_sample"]
    T  = setting["T"]
    K  = size(samples["theta"], 3)
    q  = (0.05, 0.95)
    ci(v) = (quantile(v, q[1]), quantile(v, q[2]))
    in_ci(lo, hi, x) = Float64(lo <= x <= hi)

    # ---- theta (mean over T×K) ----
    cov_theta = mean(
        let (lo, hi) = ci(samples["theta"][:, t, k])
            in_ci(lo, hi, dict_true["theta"][t, k])
        end
        for t in 1:T, k in 1:K
    )

    # ---- alpha (mean over T×K) ----
    if post_sampler == "zerodeltapostsampler"
        # no alpha samples; treated as 0
        cov_alpha = 0.0
    elseif !haskey(dict_true, "alpha")
        # zerodelta simulator: true model has no alpha (delta=0 → alpha=0)
        cov_alpha = mean(
            let (lo, hi) = ci(samples["alpha"][:, t, k])
                in_ci(lo, hi, 0.0)
            end
            for t in 1:T, k in 1:K
        )
    else
        cov_alpha = mean(
            let (lo, hi) = ci(samples["alpha"][:, t, k])
                in_ci(lo, hi, dict_true["alpha"][t, k])
            end
            for t in 1:T, k in 1:K
        )
    end

    # ---- beta_i ----
    dim = size(samples["beta"], 2)
    cov_beta = [
        let (lo, hi) = ci(samples["beta"][:, i])
            in_ci(lo, hi, dict_true["beta"][i])
        end
        for i in 1:dim
    ]

    # ---- sigma = sqrt(sigma2) ----
    s_sigma = sqrt.(samples["sigma2"])
    lo, hi  = ci(s_sigma)
    cov_sigma = in_ci(lo, hi, sqrt(dict_true["sigma2"]))

    # ---- rhoT ----
    lo, hi   = ci(samples["rhoT"])
    cov_rhoT = in_ci(lo, hi, dict_true["rhoT"])

    # ---- lambda ----
    # True lambda structure depends on simulator type
    if simulator_type == "zerodelta" || !haskey(dict_true, "delta")
        lambda_true_type = "scalar"; lambda_true = 0.0
    elseif simulator_type == "fixeddelta"
        d = dict_true["delta"]
        lambda_true_type = "scalar"; lambda_true = d / sqrt(1 - d^2)
    elseif simulator_type == "temporaldelta"
        d = dict_true["delta"][1:T]
        lambda_true_type = "Tvec"; lambda_true = d ./ sqrt.(1 .- d.^2)
    elseif simulator_type == "spatialdelta"
        d = dict_true["delta"]
        lambda_true_type = "Kvec"; lambda_true = d ./ sqrt.(1 .- d.^2)
    end

    if post_sampler == "zerodeltapostsampler"
        # posterior lambda = 0 (degenerate)
        if lambda_true_type == "scalar"
            cov_lambda = in_ci(0.0, 0.0, lambda_true)  # 1 only if true=0
        else
            cov_lambda = mean(in_ci(0.0, 0.0, lv) for lv in lambda_true)
        end

    elseif post_sampler == "fixeddeltapostsampler"
        lam_s = samples["delta"] ./ sqrt.(1 .- samples["delta"].^2)  # length N
        lo, hi = ci(lam_s)
        if lambda_true_type == "scalar"
            cov_lambda = in_ci(lo, hi, lambda_true)
        else
            cov_lambda = mean(in_ci(lo, hi, lv) for lv in lambda_true)
        end

    elseif post_sampler == "temporaldeltapostsampler"
        # samples["delta"]: N×T
        lam_s = samples["delta"] ./ sqrt.(1 .- samples["delta"].^2)  # N×T
        if lambda_true_type == "scalar"
            # compare each column t to the scalar true
            cov_lambda = mean(
                let (lo, hi) = ci(lam_s[:, t])
                    in_ci(lo, hi, lambda_true)
                end
                for t in 1:T
            )
        elseif lambda_true_type == "Tvec"
            # element-wise
            cov_lambda = mean(
                let (lo, hi) = ci(lam_s[:, t])
                    in_ci(lo, hi, lambda_true[t])
                end
                for t in 1:T
            )
        elseif lambda_true_type == "Kvec"
            # T posterior dims vs K true dims → average over T×K (follows RMSE pattern)
            cov_lambda = mean(
                let (lo, hi) = ci(lam_s[:, t])
                    in_ci(lo, hi, lambda_true[k])
                end
                for t in 1:T, k in 1:K
            )
        end

    elseif post_sampler == "spatialdeltapostsampler"
        # samples["delta"]: N×K
        lam_s = samples["delta"] ./ sqrt.(1 .- samples["delta"].^2)  # N×K
        if lambda_true_type == "scalar"
            cov_lambda = mean(
                let (lo, hi) = ci(lam_s[:, k])
                    in_ci(lo, hi, lambda_true)
                end
                for k in 1:K
            )
        elseif lambda_true_type == "Tvec"
            # K posterior dims vs T true dims → average over T×K
            cov_lambda = mean(
                let (lo, hi) = ci(lam_s[:, k])
                    in_ci(lo, hi, lambda_true[t])
                end
                for t in 1:T, k in 1:K
            )
        elseif lambda_true_type == "Kvec"
            cov_lambda = mean(
                let (lo, hi) = ci(lam_s[:, k])
                    in_ci(lo, hi, lambda_true[k])
                end
                for k in 1:K
            )
        end
    end

    # ---- tau = sqrt(tau2) ----
    s_tau = sqrt.(samples["tau2"])
    lo, hi = ci(s_tau)
    cov_tau = in_ci(lo, hi, sqrt(dict_true["tau2"]))

    # ---- rhoS ----
    lo, hi   = ci(samples["rhoS"])
    cov_rhoS = in_ci(lo, hi, dict_true["rhoS"])

    return vcat([cov_theta, cov_alpha], cov_beta, [cov_sigma, cov_rhoT, cov_lambda, cov_tau, cov_rhoS])
end

# ---------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------
simulators = [
    ("zerodelta",     "/workspaces/EFsCsn/test/zerodeltasimulator"),
    ("fixeddelta",    "/workspaces/EFsCsn/test/fixeddeltasimulator"),
    ("temporaldelta", "/workspaces/EFsCsn/test/temporaldeltasimulator"),
    ("spatialdelta",  "/workspaces/EFsCsn/test/spatialdeltasimulator"),
]
post_samplers = ["zerodeltapostsampler", "fixeddeltapostsampler",
                 "temporaldeltapostsampler", "spatialdeltapostsampler"]

for (simulator_type, folder_parent) in simulators
    println("\n========== Simulator: $simulator_type ==========")
    folder  = joinpath(folder_parent, "output")
    setting = load_yaml(joinpath(folder_parent, "setting.yaml"))

    items       = readdir(folder)
    directories = sort(filter(i -> isdir(joinpath(folder, i)), items), by=s -> parse(Int, s))
    num_dir     = length(directories)

    col_name = ["theta", "alpha"]
    append!(col_name, ["beta_$i" for i in 1:setting["feature_dim"]])
    append!(col_name, ["sigma", "rhoT", "lambda", "tau", "rhoS"])

    for post_sampler in post_samplers
        println("  $post_sampler")
        cov_mat = zeros(num_dir, length(col_name))

        for (i, dir_name) in enumerate(directories)
            directory = joinpath(folder, dir_name)
            dict_true = JLD2.load(joinpath(directory, "true_parameters.jld2"))["dict_true"]
            samples   = JLD2.load(joinpath(directory, post_sampler, "samples.jld2"))["lagged_results"]
            cov_mat[i, :] = coverage_dir(simulator_type, post_sampler, dict_true, samples, setting)
        end

        df = DataFrame(cov_mat, :auto)
        rename!(df, names(df) .=> col_name)
        out_path = joinpath(folder_parent, "output_analysis", "coverage_$(post_sampler).csv")
        CSV.write(out_path, df)

        means = mean(cov_mat, dims=1)[:]
        println("    mean coverage: " * join([@sprintf("%.3f", v) for v in means], "  "))
    end
end

# ---------------------------------------------------------------
# Print summary table (mean coverage per simulator × post_sampler)
# ---------------------------------------------------------------
println("\n\n============================================================")
println("MEAN 90% COVERAGE TABLE")
println("============================================================")

for (simulator_type, folder_parent) in simulators
    println("\n--- Simulator: $simulator_type ---")
    header_printed = false
    for post_sampler in post_samplers
        csv_path = joinpath(folder_parent, "output_analysis", "coverage_$(post_sampler).csv")
        df = CSV.read(csv_path, DataFrame)
        means = [mean(df[!, col]) for col in names(df)]
        if !header_printed
            println(join(["post_sampler"; names(df)], ","))
            header_printed = true
        end
        row = [post_sampler; [@sprintf("%.3f", v) for v in means]]
        println(join(row, ","))
    end
end

println("\nDone!")
