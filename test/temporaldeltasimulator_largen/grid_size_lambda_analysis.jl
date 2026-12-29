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

function list_grid_cases(folder_output::AbstractString)
    # pick directories like "*times*"
    cases = filter(name -> isdir(joinpath(folder_output, name)) && occursin("times", name), readdir(folder_output))
    isempty(cases) && error("`$folder_output` に *times* ケースディレクトリが見つかりません。")
    sort(cases, by=parse_grid_cells)
end

function load_lambda_true_and_postmean(case_dir::AbstractString)
    dict_true = JLD2.load(joinpath(case_dir, "true_parameters.jld2"))["dict_true"]
    samples = JLD2.load(joinpath(case_dir, "temporaldeltapostsampler", "samples.jld2"))["lagged_results"]

    delta_samples = samples["delta"] # N x T
    N, T = size(delta_samples)

    delta_true_all = dict_true["delta"]
    delta_true = delta_true_all[1:T]

    lambda_true = delta_true ./ sqrt.(1 .- delta_true .^ 2)
    lambda_samples = delta_samples ./ sqrt.(1 .- delta_samples .^ 2) # N x T
    lambda_post_mean = vec(mean(lambda_samples, dims=1)) # length T

    return (N=N, T=T, lambda_true=lambda_true, lambda_post_mean=lambda_post_mean)
end

function load_lambda_true_and_samples(case_dir::AbstractString)
    dict_true = JLD2.load(joinpath(case_dir, "true_parameters.jld2"))["dict_true"]
    samples = JLD2.load(joinpath(case_dir, "temporaldeltapostsampler", "samples.jld2"))["lagged_results"]

    delta_samples = samples["delta"] # N x T
    N, T = size(delta_samples)

    delta_true_all = dict_true["delta"]
    delta_true = delta_true_all[1:T]

    lambda_true = delta_true ./ sqrt.(1 .- delta_true .^ 2)                 # length T
    lambda_samples = delta_samples ./ sqrt.(1 .- delta_samples .^ 2)        # N x T

    return (N=N, T=T, lambda_true=lambda_true, lambda_samples=lambda_samples)
end

"""
横軸にグリッドセル数、縦軸に λ の各次元(t)の RMSE をとった箱ひげ図を保存する。

RMSE_t は「サンプルごとのSE → サンプル平均 → 平方根」:
    RMSE_t = sqrt(mean_n ( (lambda_{n,t} - lambda_true_t)^2 ))
"""
function save_lambda_rmse_boxplot_by_grid_size(folder_output::AbstractString, folder_out_analysis::AbstractString, cases::Vector{String})
    # equal-spaced categorical x positions (1,2,...) and label with grid size
    grid_cells_list = [parse_grid_cells(c) for c in cases]
    xpos = collect(1:length(cases))

    # remove previous outputs (if present)
    for f in ("lambda_rmse_by_grid_box.png", "lambda_rmse_by_grid_box_summary.csv")
        p = joinpath(folder_out_analysis, f)
        isfile(p) && rm(p)
    end
    for f in readdir(folder_out_analysis)
        startswith(f, "lambda_rmse_per_dim_") && endswith(f, ".csv") && rm(joinpath(folder_out_analysis, f))
    end

    p = plot(
        xlabel="K (Number of cells)",
        ylabel="RMSE of λ (per time index)",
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

    for (i, c) in enumerate(cases)
        grid_cells = grid_cells_list[i]
        r = load_lambda_true_and_samples(joinpath(folder_output, c))

        λtrue = r.lambda_true
        λsamp = r.lambda_samples

        # per-time RMSE across samples (requested definition)
        rmse_t = sqrt.(vec(mean((λsamp .- reshape(λtrue, 1, :)).^2, dims=1)))

        q25 = quantile(rmse_t, 0.25)
        q50 = quantile(rmse_t, 0.50)
        q75 = quantile(rmse_t, 0.75)
        iqr = q75 - q25
        whisker_low = max(minimum(rmse_t), q25 - 1.5 * iqr)
        whisker_high = min(maximum(rmse_t), q75 + 1.5 * iqr)

        push!(summary_rows, (
            case=c,
            grid_cells=grid_cells,
            N=r.N,
            T=r.T,
            rmse_q25=q25,
            rmse_q50=q50,
            rmse_q75=q75,
            whisker_low=whisker_low,
            whisker_high=whisker_high,
        ))

        x = xpos[i]
        box = Shape([x - w, x + w, x + w, x - w], [q25, q25, q75, q75])
        plot!(p, box, color=RGBA(0.85, 0.85, 0.85, 0.9), linecolor=:black, linewidth=1.5)
        plot!(p, [x - w, x + w], [q50, q50], color=:black, linewidth=2.5)
        plot!(p, [x, x], [whisker_low, q25], color=:black, linewidth=1.5)
        plot!(p, [x, x], [q75, whisker_high], color=:black, linewidth=1.5)
        plot!(p, [x - w/2, x + w/2], [whisker_low, whisker_low], color=:black, linewidth=1.5)
        plot!(p, [x - w/2, x + w/2], [whisker_high, whisker_high], color=:black, linewidth=1.5)

        outliers = rmse_t[(rmse_t .< whisker_low) .| (rmse_t .> whisker_high)]
        if !isempty(outliers)
            scatter!(p, fill(x, length(outliers)), outliers; markersize=3, color=:black)
        end

        CSV.write(
            joinpath(folder_out_analysis, "lambda_rmse_per_dim_$(grid_cells)cells.csv"),
            DataFrame(rmse_t=rmse_t),
        )
    end

    plot!(p; xticks=(xpos, string.(grid_cells_list)))
    xlims!(p, 0.5, length(xpos) + 0.5)
    ylims!(p, 0, Inf)

    savefig(p, joinpath(folder_out_analysis, "lambda_rmse_by_grid_box.png"))
    CSV.write(joinpath(folder_out_analysis, "lambda_rmse_by_grid_box_summary.csv"), DataFrame(summary_rows))
    return nothing
end

"""
横軸にグリッドセル数、縦軸に λ 全体の RMSE (全サンプル・全時点平均) をとった折れ線グラフを保存する。

RMSE = sqrt( mean_{n,t} ( lambda_{n,t} - lambda_true_t )^2 )
"""
function save_lambda_overall_rmse_plot(folder_output::AbstractString, folder_out_analysis::AbstractString, cases::Vector{String})
    grid_cells_list = [parse_grid_cells(c) for c in cases]
    rmse_list = Float64[]

    for c in cases
        r = load_lambda_true_and_samples(joinpath(folder_output, c))
        residuals = r.lambda_samples .- reshape(r.lambda_true, 1, :)  # N x T
        rmse = sqrt(mean(residuals .^ 2))
        push!(rmse_list, rmse)
    end

    ymax = maximum(rmse_list) * 1.15

    p = plot(
        grid_cells_list,
        rmse_list,
        xlabel="K (Number of cells)",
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
        xticks=grid_cells_list,
        ylims=(0, ymax),
    )

    savefig(p, joinpath(folder_out_analysis, "lambda_overall_rmse_by_grid.png"))
    CSV.write(
        joinpath(folder_out_analysis, "lambda_overall_rmse_by_grid.csv"),
        DataFrame(case=cases, grid_cells=grid_cells_list, lambda_overall_rmse=rmse_list),
    )
    return nothing
end

function main()
    folder_parent = "/workspaces/EFsCsn/test/temporaldeltasimulator_largen"
    folder_output = joinpath(folder_parent, "output")
    folder_out_analysis = joinpath(folder_parent, "output_analysis")
    mkpath(folder_out_analysis)

    # clear old outputs from the previous RMSE-based version (if they exist)
    for f in ("grid_size_lambda_rmse.csv", "grid_size_vs_lambda_rmse.png")
        p = joinpath(folder_out_analysis, f)
        isfile(p) && rm(p)
    end

    cases = list_grid_cases(folder_output)
    rmse_rows = NamedTuple[]
    for c in cases
        grid_cells = parse_grid_cells(c)
        r = load_lambda_true_and_postmean(joinpath(folder_output, c))

        x = r.lambda_true
        y = r.lambda_post_mean

        rmse = sqrt(mean((y .- x) .^ 2))
        push!(rmse_rows, (case=c, grid_cells=grid_cells, N=r.N, T=r.T, lambda_rmse_postmean=rmse))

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

        savefig(p, joinpath(folder_out_analysis, "lambda_true_vs_postmean_$(grid_cells)cells.png"))
        CSV.write(
            joinpath(folder_out_analysis, "lambda_true_vs_postmean_$(grid_cells)cells.csv"),
            DataFrame(lambda_true=x, lambda_post_mean=y),
        )
    end

    rmse_df = DataFrame(rmse_rows)
    sort!(rmse_df, :grid_cells)
    CSV.write(joinpath(folder_out_analysis, "lambda_true_vs_postmean_rmse_summary.csv"), rmse_df)

    save_lambda_rmse_boxplot_by_grid_size(folder_output, folder_out_analysis, cases)
    save_lambda_overall_rmse_plot(folder_output, folder_out_analysis, cases)
end

main()

