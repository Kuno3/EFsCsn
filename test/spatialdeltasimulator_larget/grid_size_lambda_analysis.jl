using Pkg
Pkg.activate(".")

using JLD2
using CSV
using DataFrames
using Plots
using Statistics

function parse_grid_cells(case_name::AbstractString)
    # expected like "10times5"
    parts = split(case_name, "times")
    if length(parts) != 2
        error("Unexpected case name format: $case_name")
    end
    a = parse(Int, parts[1])
    b = parse(Int, parts[2])
    return a * b
end

function grid_cells_from_case_name_or_data(case_name::AbstractString, dict_true)::Int
    if occursin("times", case_name)
        return parse_grid_cells(case_name)
    end
    # fallback: treat as K (number of spatial locations)
    return length(dict_true["delta"])
end

function load_lambda_true_and_postmean(case_dir::AbstractString)
    dict_true = JLD2.load(joinpath(case_dir, "true_parameters.jld2"))["dict_true"]
    samples = JLD2.load(joinpath(case_dir, "spatialdeltapostsampler", "samples.jld2"))["lagged_results"]

    delta_true = dict_true["delta"]                 # length K
    delta_samples = samples["delta"]               # N x K
    N, K = size(delta_samples)

    lambda_true = delta_true ./ sqrt.(1 .- delta_true .^ 2)
    lambda_samples = delta_samples ./ sqrt.(1 .- delta_samples .^ 2)
    lambda_post_mean = vec(mean(lambda_samples, dims=1)) # length K

    return (dict_true=dict_true, N=N, K=K, lambda_true=lambda_true, lambda_post_mean=lambda_post_mean)
end

function load_lambda_true_and_samples(case_dir::AbstractString)
    dict_true = JLD2.load(joinpath(case_dir, "true_parameters.jld2"))["dict_true"]
    samples = JLD2.load(joinpath(case_dir, "spatialdeltapostsampler", "samples.jld2"))["lagged_results"]

    delta_true = dict_true["delta"]                 # length K
    delta_samples = samples["delta"]               # N x K

    lambda_true = delta_true ./ sqrt.(1 .- delta_true .^ 2)                 # length K
    lambda_samples = delta_samples ./ sqrt.(1 .- delta_samples .^ 2)        # N x K

    return (dict_true=dict_true, lambda_true=lambda_true, lambda_samples=lambda_samples)
end

function parse_t(case_name::AbstractString)
    m = match(r"^t(\d+)$", case_name)
    m === nothing && return nothing
    return parse(Int, m.captures[1])
end

"""
横軸に t、縦軸に λ の各次元(k)の RMSE をとった箱ひげ図を保存する。

RMSE_k は「サンプルごとのSE → サンプル平均 → 平方根」:
    RMSE_k = sqrt(mean_n ( (lambda_{n,k} - lambda_true_k)^2 ))
"""
function save_lambda_rmse_boxplot_by_t(folder_output::AbstractString, folder_out_analysis::AbstractString)
    cases = filter(name -> isdir(joinpath(folder_output, name)), readdir(folder_output))
    t_cases = [(c, parse_t(c)) for c in cases]
    t_cases = filter(x -> x[2] !== nothing, t_cases)
    isempty(t_cases) && return nothing

    t_cases = sort(t_cases, by=x -> x[2])

    # remove previous outputs (if present)
    for f in ("lambda_rmse_by_t_box.png", "lambda_rmse_by_t_box_summary.csv")
        p = joinpath(folder_out_analysis, f)
        isfile(p) && rm(p)
    end
    for f in readdir(folder_out_analysis)
        startswith(f, "lambda_rmse_per_dim_t") && endswith(f, ".csv") && rm(joinpath(folder_out_analysis, f))
    end

    # build plot manually (avoid StatsPlots dependency)
    # Use equal-spacing categorical x positions (1,2,...) and label with t.
    ts = [x[2] for x in t_cases]
    xpos = collect(1:length(ts))

    p = plot(
        xlabel="T (Time Length)",
        ylabel="RMSE of λ (per dimension)",
        legend=false,
        grid=true,
        size=(900, 420),
        left_margin=8Plots.mm,
        bottom_margin=8Plots.mm,
        tickfontsize=10,
        guidefontsize=12,
        framestyle=:box,
    )

    w = 0.28
    summary_rows = NamedTuple[]

    for (i, (case_name, tval)) in enumerate(t_cases)
        case_dir = joinpath(folder_output, case_name)
        r = load_lambda_true_and_samples(case_dir)

        λtrue = r.lambda_true
        λsamp = r.lambda_samples

        # per-dimension RMSE across samples (requested definition)
        rmse_k = sqrt.(vec(mean((λsamp .- reshape(λtrue, 1, :)).^2, dims=1)))

        q25 = quantile(rmse_k, 0.25)
        q50 = quantile(rmse_k, 0.50)
        q75 = quantile(rmse_k, 0.75)
        iqr = q75 - q25
        whisker_low = max(minimum(rmse_k), q25 - 1.5 * iqr)
        whisker_high = min(maximum(rmse_k), q75 + 1.5 * iqr)

        push!(summary_rows, (
            case=case_name,
            t=tval,
            grid_cells=grid_cells_from_case_name_or_data(case_name, r.dict_true),
            K=length(rmse_k),
            rmse_q25=q25,
            rmse_q50=q50,
            rmse_q75=q75,
            whisker_low=whisker_low,
            whisker_high=whisker_high,
        ))

        x = xpos[i]

        # box
        box = Shape([x - w, x + w, x + w, x - w], [q25, q25, q75, q75])
        plot!(p, box, color=RGBA(0.85, 0.85, 0.85, 0.9), linecolor=:black, linewidth=1.5)
        # median
        plot!(p, [x - w, x + w], [q50, q50], color=:black, linewidth=2.5)
        # whiskers
        plot!(p, [x, x], [whisker_low, q25], color=:black, linewidth=1.5)
        plot!(p, [x, x], [q75, whisker_high], color=:black, linewidth=1.5)
        plot!(p, [x - w/2, x + w/2], [whisker_low, whisker_low], color=:black, linewidth=1.5)
        plot!(p, [x - w/2, x + w/2], [whisker_high, whisker_high], color=:black, linewidth=1.5)

        outliers = rmse_k[(rmse_k .< whisker_low) .| (rmse_k .> whisker_high)]
        if !isempty(outliers)
            scatter!(p, fill(x, length(outliers)), outliers; markersize=3, color=:black)
        end

        CSV.write(
            joinpath(folder_out_analysis, "lambda_rmse_per_dim_t$(tval).csv"),
            DataFrame(rmse_k=rmse_k),
        )
    end

    plot!(p; xticks=(xpos, string.(ts)))
    xlims!(p, 0.5, length(xpos) + 0.5)

    savefig(p, joinpath(folder_out_analysis, "lambda_rmse_by_t_box.png"))
    CSV.write(joinpath(folder_out_analysis, "lambda_rmse_by_t_box_summary.csv"), DataFrame(summary_rows))

    return nothing
end

"""
横軸に t（時間長）、縦軸に λ 全体の RMSE (全サンプル・全次元平均) をとった折れ線グラフを保存する。

RMSE = sqrt( mean_{n,k} ( lambda_{n,k} - lambda_true_k )^2 )
"""
function save_lambda_overall_rmse_plot(folder_output::AbstractString, folder_out_analysis::AbstractString)
    cases = filter(name -> isdir(joinpath(folder_output, name)), readdir(folder_output))
    t_cases = [(c, parse_t(c)) for c in cases]
    t_cases = filter(x -> x[2] !== nothing, t_cases)
    isempty(t_cases) && return nothing
    t_cases = sort(t_cases, by=x -> x[2])

    ts = [x[2] for x in t_cases]
    rmse_list = Float64[]

    for (case_name, _) in t_cases
        r = load_lambda_true_and_samples(joinpath(folder_output, case_name))
        residuals = r.lambda_samples .- reshape(r.lambda_true, 1, :)  # N x K
        rmse = sqrt(mean(residuals .^ 2))
        push!(rmse_list, rmse)
    end

    ymax = maximum(rmse_list) * 1.15

    p = plot(
        ts,
        rmse_list,
        xlabel="T (Time Length)",
        ylabel="RMSE of λ",
        legend=false,
        grid=true,
        color=RGB(0.3, 0.3, 0.3),
        marker=:circle,
        markersize=6,
        linewidth=2,
        size=(700, 420),
        left_margin=8Plots.mm,
        bottom_margin=8Plots.mm,
        tickfontsize=10,
        guidefontsize=12,
        framestyle=:box,
        xticks=ts,
        ylims=(0, ymax),
    )

    savefig(p, joinpath(folder_out_analysis, "lambda_overall_rmse_by_t.png"))
    CSV.write(
        joinpath(folder_out_analysis, "lambda_overall_rmse_by_t.csv"),
        DataFrame(case=[x[1] for x in t_cases], t=ts, lambda_overall_rmse=rmse_list),
    )
    return nothing
end

function main()
    folder_parent = "/workspaces/EFsCsn/test/spatialdeltasimulator_larget"
    folder_output = joinpath(folder_parent, "output")
    folder_out_analysis = joinpath(folder_parent, "output_analysis")
    mkpath(folder_out_analysis)

    if !isdir(folder_output)
        error("`$folder_output` が見つかりません。先に `test/spatialdeltasimulator_larget/test.jl` を実行して output を生成してください。")
    end

    # clear old outputs (if any)
    for f in readdir(folder_out_analysis)
        if startswith(f, "lambda_true_vs_postmean_") && (endswith(f, ".png") || endswith(f, ".csv"))
            rm(joinpath(folder_out_analysis, f))
        end
    end

    # cases can be like "1", "2", ... or "5times5", "10times5", ...
    cases = filter(name -> isdir(joinpath(folder_output, name)), readdir(folder_output))
    isempty(cases) && error("`$folder_output` にケースディレクトリが見つかりません。")

    rmse_rows = NamedTuple[]
    for c in sort(cases)
        case_dir = joinpath(folder_output, c)
        r = load_lambda_true_and_postmean(case_dir)
        grid_cells = grid_cells_from_case_name_or_data(c, r.dict_true)

        x = r.lambda_true
        y = r.lambda_post_mean
        rmse = sqrt(mean((y .- x) .^ 2))
        push!(rmse_rows, (case=c, grid_cells=grid_cells, N=r.N, K=r.K, lambda_rmse_postmean=rmse))

        minv = min(minimum(x), minimum(y))
        maxv = max(maximum(x), maximum(y))

        p = scatter(
            x,
            y,
            xlabel="True λ",
            ylabel="Posterior mean of λ",
            legend=false,
            grid=true,
            markersize=5,
        )
        plot!(p, [minv, maxv], [minv, maxv]; color=:gray, ls=:dash, lw=2)

        # include case name to avoid overwriting when multiple cases share the same grid size
        savefig(p, joinpath(folder_out_analysis, "lambda_true_vs_postmean_$(c)_$(grid_cells)cells.png"))
        CSV.write(
            joinpath(folder_out_analysis, "lambda_true_vs_postmean_$(c)_$(grid_cells)cells.csv"),
            DataFrame(lambda_true=x, lambda_post_mean=y),
        )
    end

    rmse_df = DataFrame(rmse_rows)
    sort!(rmse_df, [:grid_cells, :case])
    CSV.write(joinpath(folder_out_analysis, "lambda_true_vs_postmean_rmse_summary.csv"), rmse_df)

    save_lambda_rmse_boxplot_by_t(folder_output, folder_out_analysis)
    save_lambda_overall_rmse_plot(folder_output, folder_out_analysis)
end

main()

