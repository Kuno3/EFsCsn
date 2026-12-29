using Pkg; Pkg.activate(".")
ENV["GKSwstype"] = "100"   # ヘッドレス環境でGRのGUI Windowを無効化
using Random, Statistics, JLD2, YAML, CSV, DataFrames, Printf, Plots, LaTeXStrings
gr()
using EFsCsn

const LATENT_KEYS_C = Set(["theta", "alpha"])
const CHAIN_COLORS   = [:steelblue, :crimson, :forestgreen, :darkorange]
const BETA_LABELS    = [
    L"\beta_{\mathrm{intercept}}",
    L"\beta_{\mathrm{KP}}",
    L"\beta_{\mathrm{KH}}",
    L"\beta_{\mathrm{KW}}",
    L"\beta_{\mathrm{KO}}",
    L"\beta_{\mathrm{L}}",
    L"\beta_{\mathrm{Unemp}}",
]

# ===========================================================
# データ読み込み
# ===========================================================
function load_produc()
    folder = "/workspaces/EFsCsn/test/produc"
    W = Matrix(DataFrame(CSV.File(joinpath(folder, "data/W.csv"), header=false)))
    K, T = size(W, 1), YAML.load_file(joinpath(folder, "setting.yaml"))["T"]
    T_future = YAML.load_file(joinpath(folder, "setting.yaml"))["T_future"]
    dim = YAML.load_file(joinpath(folder, "setting.yaml"))["feature_dim"]
    y = Matrix(DataFrame(CSV.File(joinpath(folder, "data/y.csv"), header=false)))[1:T, :]
    feature = permutedims(
        reshape(Matrix(DataFrame(CSV.File(
            joinpath(folder, "data/feature.csv"), header=false))), K, T+T_future, dim),
        [2, 1, 3])[1:T, :, :]
    return y, W, feature, K, T
end

# ===========================================================
# 提案分布チューニング
# ===========================================================
function tune_rhoS(sampler; n=2000, limit=12)
    lo, hi, sc = 0.0, 0.5, 0.1; i = 0; ar = 0.0
    while (ar < 0.4 || ar > 0.6) && i < limit
        res = sampling(sampler, n; burn_in=1000, thinning=1, rhoS_prop_scale=sc)
        ar = length(unique(res["rhoS"])) / n
        ar < 0.4 ? (hi = sc) : (lo = sc)
        sc = (lo + hi) / 2; i += 1
    end
    println("  rhoS_scale=$(round(sc,digits=4)), accept=$(round(ar,digits=3))")
    return sc
end

function tune_delta_tau_rhoS(sampler; n=2000, limit=12)
    δlo, δhi = 0.0, 1.0
    τlo, τhi = 0.0, 0.05
    ρlo, ρhi = 0.0, 0.5
    δs = (δlo+δhi)/2; τs = (τlo+τhi)/2; ρs = (ρlo+ρhi)/2
    aδ = aτ = aρ = 0.0; i = 0
    while any(x -> x < 0.4 || x > 0.6, [aδ, aτ, aρ]) && i < limit
        res = sampling(sampler, n; burn_in=1000, thinning=1,
            delta_prop_scale=δs, tau2_prop_scale=τs, rhoS_prop_scale=ρs)
        ndc = ndims(res["delta"]) == 1 ? 1 : size(res["delta"], 2)
        aδ = length(unique(res["delta"])) / (n * ndc)
        aτ = length(unique(res["tau2"])) / n
        aρ = length(unique(res["rhoS"])) / n
        aδ < 0.4 ? (δhi = δs) : (δlo = δs)
        aτ < 0.4 ? (τhi = τs) : (τlo = τs)
        aρ < 0.4 ? (ρhi = ρs) : (ρlo = ρs)
        δs=(δlo+δhi)/2; τs=(τlo+τhi)/2; ρs=(ρlo+ρhi)/2; i+=1
    end
    println("  δ=$(round(δs,digits=4)) τ=$(round(τs,digits=4)) ρ=$(round(ρs,digits=4))")
    println("  accept_δ=$(round(aδ,digits=3)) accept_τ=$(round(aτ,digits=3)) accept_ρ=$(round(aρ,digits=3))")
    return δs, τs, ρs
end

# ===========================================================
# ランダム初期値
# ===========================================================
rand_init_zd()  = (rhoS_init=rand(), rhoT_init=rand(),
                   sigma2_init=exp(randn()), tau2_init=exp(randn()))
rand_init_fd()  = (rhoS_init=rand(), rhoT_init=rand(),
                   sigma2_init=exp(randn()), tau2_init=exp(randn()),
                   delta_init=tanh(randn()))
rand_init_td(T) = (rhoS_init=rand(), rhoT_init=rand(),
                   sigma2_init=exp(randn()), tau2_init=exp(randn()),
                   delta_init=tanh.(randn(T)))
rand_init_sd(K) = (rhoS_init=rand(), rhoT_init=rand(),
                   sigma2_init=exp(randn()), tau2_init=exp(randn()),
                   delta_init=tanh.(randn(K)))

# ===========================================================
# R-hat (全 key に対して計算, lp も含む)
# ===========================================================
function rhat_all(chains::Vector{<:Dict}, n::Int)
    M = length(chains)
    N = min(n, length(chains[1]["lp"]))
    out = Dict{String,Float64}()
    for (key, _) in chains[1]
        key in LATENT_KEYS_C && continue
        arrs = map(chains) do ch
            a = ch[key]
            a2 = ndims(a) == 1 ? reshape(a[1:N], :, 1) :
                 ndims(a) == 2 ? a[1:N, :] :
                 reshape(a[1:N,:,:], N, :)
            a2
        end
        rh = 1.0
        for d in 1:size(arrs[1], 2)
            cols = [a[:,d] for a in arrs]
            W_val = mean(var.(cols))
            W_val < 1e-10 && continue
            cm = mean.(cols)
            B  = N/(M-1) * sum((m - mean(cm))^2 for m in cm)
            rh = max(rh, sqrt(((N-1)/N * W_val + B/N) / W_val))
        end
        out[key] = rh
    end
    return out
end

# ===========================================================
# ACF (1 チェーン分, lag 0..max_lag)
# ===========================================================
function acf_vec(x::AbstractVector{<:Real}, max_lag::Int)
    n = length(x); μ = mean(x); σ² = var(x)
    σ² < 1e-10 && return zeros(max_lag + 1)
    [sum((x[1:n-k] .- μ) .* (x[k+1:n] .- μ)) / ((n - k) * σ²) for k in 0:max_lag]
end

# 多次元 array の場合: 各列の平均 ACF
function acf_mean(arr::AbstractArray, max_lag::Int)
    if ndims(arr) == 1
        return acf_vec(arr, max_lag)
    else
        cols = [arr[:, d] for d in 1:size(arr, 2)]
        return mean(acf_vec(c, max_lag) for c in cols)
    end
end

# ===========================================================
# プロット用: scalar keys を整形 (beta は個別展開)
# ===========================================================
function scalar_plot_keys(chain1::Dict)
    keys_out = String[]
    for k in sort(collect(keys(chain1)))
        k in LATENT_KEYS_C && continue
        k == "lp" && continue
        a = chain1[k]
        if ndims(a) == 1
            push!(keys_out, k)
        elseif ndims(a) == 2 && size(a, 2) <= 10
            for d in 1:size(a, 2)
                push!(keys_out, "$(k)[$d]")
            end
        end
    end
    push!(keys_out, "lp")
    return keys_out
end

# key 名から実際のデータを取得
function get_series(chain::Dict, key::String)
    m = match(r"^(.+)\[(\d+)\]$", key)
    if m !== nothing
        return chain[m.captures[1]][:, parse(Int, m.captures[2])]
    else
        return chain[key]
    end
end

# ===========================================================
# 単一チェーン診断 (既存 samples.jld2 用)
# ===========================================================

# Split-R-hat: 単一チェーンを前半・後半に分割して R-hat 計算
function split_rhat(x::AbstractVector)
    N = length(x); half = N ÷ 2
    c1 = x[1:half]; c2 = x[half+1:2*half]; n = half
    W = (var(c1) + var(c2)) / 2
    W < 1e-10 && return 1.0
    cm = [mean(c1), mean(c2)]
    B  = n * sum((m - mean(cm))^2 for m in cm)   # M=2, 1/(M-1)*n*...
    var_hat = (n-1)/n * W + B/n
    return sqrt(var_hat / W)
end

# Geyer 初期単調列法による ESS (単一チェーン)
function ess_geyer(x::AbstractVector)
    N = length(x); σ² = var(x)
    σ² < 1e-10 && return Float64(N)
    t_max = min(N-1, 500)
    rho = [1.0 - sum((x[n]-x[n-t])^2 for n in t+1:N) /
               ((N-t) * 2σ²) for t in 1:t_max]
    s = 0.0; prev = Inf
    for k in 1:(t_max÷2)
        i1, i2 = 2k-1, 2k
        i2 > t_max && break
        pair = min(rho[i1]+rho[i2], prev)
        pair ≤ 0 && break
        s += pair; prev = pair
    end
    return N / (1.0 + 2.0 * s)
end

# 既存 samples.jld2 の診断 (ACF / ESS / split-R-hat)
function analyze_existing_samples(outdir)
    mkpath(outdir)
    produc_out = "/workspaces/EFsCsn/test/produc/output"
    samplers = [
        ("ZeroDelta",     "zerodeltapostsampler"),
        ("FixedDelta",    "fixeddeltapostsampler"),
        ("TemporalDelta", "temporaldeltapostsampler"),
        ("SpatialDelta",  "spatialdeltapostsampler"),
    ]

    rows = NamedTuple[]
    all_acf1  = Dict{String, Dict{String,Float64}}()
    all_ess   = Dict{String, Dict{String,Float64}}()
    all_rhat  = Dict{String, Dict{String,Float64}}()

    for (label, folder) in samplers
        path = joinpath(produc_out, folder, "samples.jld2")
        isfile(path) || (println("  $label: not found, skip"); continue)
        smp = JLD2.load(path)["lagged_results"]
        N   = size(smp["lp"], 1)
        println("\n=== $label  (N=$N thinned samples) ===")
        @printf("  %-15s  %8s  %10s  %12s\n", "parameter", "ACF(1)", "ESS", "split-R-hat")
        println("  " * "-"^50)

        all_acf1[label] = Dict{String,Float64}()
        all_ess[label]  = Dict{String,Float64}()
        all_rhat[label] = Dict{String,Float64}()

        for key in sort(collect(keys(smp)))
            key in LATENT_KEYS_C && continue
            arr = smp[key]
            arr2d = ndims(arr) == 1 ? reshape(arr, :, 1) :
                    ndims(arr) == 2 ? arr :
                    reshape(arr, size(arr, 1), :)
            D = size(arr2d, 2)

            a1s = [acf_vec(arr2d[:, d], 1)[2] for d in 1:D]
            es  = [ess_geyer(arr2d[:, d])      for d in 1:D]
            rs  = [split_rhat(arr2d[:, d])     for d in 1:D]

            acf1 = mean(a1s); ess = minimum(es); rh = maximum(rs)
            flag = rh > 1.1 ? " ←!" : ""
            dim_str = D > 1 ? "  (D=$D, mean/min/max)" : ""
            @printf("  %-15s  %8.4f  %10.1f  %12.4f%s%s\n",
                    key, acf1, ess, rh, flag, dim_str)

            all_acf1[label][key] = acf1
            all_ess[label][key]  = ess
            all_rhat[label][key] = rh
            push!(rows, (sampler=label, parameter=key, D=D,
                         acf1=round(acf1,digits=4), ess=round(ess,digits=1),
                         split_rhat=round(rh,digits=4)))
        end
    end

    # CSV 保存
    CSV.write(joinpath(outdir, "existing_samples_diagnostics.csv"), DataFrame(rows))
    println("\n  CSV saved.")

    # ---------- トレースプロット: beta (既存 samples.jld2 から) ----------
    println("\n  Plotting trace plots (beta) from existing samples ...")
    for (label, folder) in samplers
        path = joinpath(produc_out, folder, "samples.jld2")
        isfile(path) || continue
        beta = JLD2.load(path)["lagged_results"]["beta"]
        N    = size(beta, 1)
        plts = map(1:size(beta, 2)) do d
            lbl = d <= length(BETA_LABELS) ? BETA_LABELS[d] : L"\beta[%$d]"
            p = plot(; title=lbl, ylabel="", titlefontsize=11,
                     tickfontsize=7, legend=false, bottom_margin=1Plots.mm)
            plot!(p, beta[:, d]; color=:steelblue, linewidth=0.7, alpha=0.85)
            p
        end
        fname = joinpath(outdir, "$(lowercase(label))_trace_beta.png")
        savefig(plot(plts...; layout=(2, 4), size=(1600, 550), margin=3Plots.mm), fname)
        println("  Saved $(basename(fname))")
    end

    # ---------- ACF プロット: beta (各サンプラー別) ----------
    println("\n  Plotting ACF for beta ...")
    max_lag = 30
    for (label, folder) in samplers
        path = joinpath(produc_out, folder, "samples.jld2")
        isfile(path) || continue
        beta = JLD2.load(path)["lagged_results"]["beta"]
        N    = size(beta, 1)
        ml   = min(max_lag, N-2)
        plts = map(1:size(beta,2)) do d
            lbl = d <= length(BETA_LABELS) ? BETA_LABELS[d] : "β[$d]"
            p = plot(; title=lbl, xlabel="lag", ylabel="ACF",
                     ylims=(-0.25, 1.05), titlefontsize=10, tickfontsize=7,
                     legend=false)
            hline!(p, [0.0, 0.1, -0.1];
                   color=[:black, :gray, :gray],
                   linestyle=[:solid, :dash, :dash], linewidth=[0.8, 0.5, 0.5])
            bar!(p, 0:ml, acf_vec(beta[:, d], ml);
                 color=:steelblue, alpha=0.75, linewidth=0)
            p
        end
        fname = joinpath(outdir, "$(lowercase(label))_acf_beta.png")
        savefig(plot(plts...; layout=(2, 4), size=(1600, 550), margin=3Plots.mm), fname)
        println("  Saved $(basename(fname))")
    end

    # ---------- ESS / R-hat 比較プロット ----------
    println("  Plotting ESS & R-hat comparison ...")
    sampler_labels = [l for (l, _) in samplers if haskey(all_ess, l)]
    common_keys = sort(collect(
        reduce(intersect, [Set(keys(all_ess[l])) for l in sampler_labels])))
    x_pos = 1:length(common_keys)
    markers = [:circle, :diamond, :utriangle, :square]

    # ESS 比較: scatter + line per sampler
    p_ess = plot(; title="ESS — existing samples", ylabel="ESS",
                 xticks=(x_pos, common_keys), xrotation=35,
                 titlefontsize=10, tickfontsize=8,
                 size=(950, 450), margin=6Plots.mm, legend=:topright)
    for (i, l) in enumerate(sampler_labels)
        vals = [get(all_ess[l], k, NaN) for k in common_keys]
        plot!(p_ess, x_pos, vals; label=l, marker=markers[i],
              markersize=6, linewidth=1.5, color=CHAIN_COLORS[i])
    end
    savefig(p_ess, joinpath(outdir, "existing_ess_comparison.png"))
    println("  Saved existing_ess_comparison.png")

    # R-hat 比較: scatter + line per sampler
    p_rh = plot(; title="Split-R-hat — existing samples", ylabel="split-R-hat",
                xticks=(x_pos, common_keys), xrotation=35,
                titlefontsize=10, tickfontsize=8,
                size=(950, 450), margin=6Plots.mm, legend=:topright)
    for (i, l) in enumerate(sampler_labels)
        vals = [get(all_rhat[l], k, NaN) for k in common_keys]
        plot!(p_rh, x_pos, vals; label=l, marker=markers[i],
              markersize=6, linewidth=1.5, color=CHAIN_COLORS[i])
    end
    hline!(p_rh, [1.1]; color=:black, linestyle=:dash, linewidth=2, label="1.1")
    savefig(p_rh, joinpath(outdir, "existing_rhat_comparison.png"))
    println("  Saved existing_rhat_comparison.png")
end

# ===========================================================
# Beta 収束診断 → LaTeX 表
# ===========================================================
function make_beta_convergence_tex(outdir)
    mkpath(outdir)
    produc_out = "/workspaces/EFsCsn/test/produc/output"
    samplers = [
        ("Normal",   "zerodeltapostsampler"),
        ("FS-CSN",   "fixeddeltapostsampler"),
        ("TL",       "temporaldeltapostsampler"),
        ("SL",       "spatialdeltapostsampler"),
    ]
    # intercept (d=1) を除く
    beta_labels_tex = [
        raw"\beta_{\mathrm{KP}}",
        raw"\beta_{\mathrm{KH}}",
        raw"\beta_{\mathrm{KW}}",
        raw"\beta_{\mathrm{KO}}",
        raw"\beta_{\mathrm{L}}",
        raw"\beta_{\mathrm{Unemp}}",
    ]
    beta_range = 2:7

    default_nt = (acf1=NaN, ess=NaN, rhat=NaN)
    results = Dict{Tuple{String,Int}, NamedTuple{(:acf1,:ess,:rhat),Tuple{Float64,Float64,Float64}}}()

    for (label, folder) in samplers
        path = joinpath(produc_out, folder, "samples.jld2")
        if !isfile(path)
            println("  $label: samples.jld2 not found, skip"); continue
        end
        beta = JLD2.load(path)["lagged_results"]["beta"]
        D = size(beta, 2)
        for d in 1:D
            x = beta[:, d]
            results[(label, d)] = (
                acf1 = acf_vec(x, 1)[2],
                ess  = ess_geyer(x),
                rhat = split_rhat(x),
            )
        end
        println("  $label: beta dim=$D, N=$(size(beta,1))")
    end

    fmt3(v) = isnan(v) ? "--" : Printf.format(Printf.Format("%.3f"), v)
    fmt0(v) = isnan(v) ? "--" : Printf.format(Printf.Format("%.0f"),  v)
    fmt4(v) = isnan(v) ? "--" : Printf.format(Printf.Format("%.4f"), v)

    n_beta = length(beta_range)
    beta_header = join(["\$$(lbl)\$" for lbl in beta_labels_tex], " & ")

    io = IOBuffer()
    println(io, raw"\begin{table}[htbp]")
    println(io, raw"\centering")
    println(io, "\\caption{Lag-1 autocorrelation, ESS, and \$\\hat{R}\$ for \$\\boldsymbol{\\beta}\$ (intercept excluded)}")
    println(io, "\\label{tab:beta_diagnostics_transposed}")
    println(io, raw"\small")
    println(io, "\\begin{tabular}{l|l|$(repeat("r", n_beta))}")
    println(io, "\\hline\\hline")
    println(io, "Model & Statistic & $(beta_header) \\\\")
    println(io, raw"\hline")

    for (si, (label, _)) in enumerate(samplers)
        acf_vals  = join([fmt3(get(results, (label, d), default_nt).acf1) for d in beta_range], " & ")
        ess_vals  = join([fmt0( get(results, (label, d), default_nt).ess)  for d in beta_range], " & ")
        rhat_vals = join([fmt4(get(results, (label, d), default_nt).rhat) for d in beta_range], " & ")
        sep = si == length(samplers) ? "\\hline\\hline" : "\\hline"

        println(io, "\\multirow{3}{*}{$(label)}")
        println(io, "& ACF(1)    & $(acf_vals) \\\\")
        println(io, "& ESS       & $(ess_vals) \\\\")
        println(io, "& \$\\hat{R}\$ & $(rhat_vals) \\\\")
        println(io, sep)
    end

    println(io, raw"\end{tabular}")
    println(io, raw"\end{table}")

    tex = String(take!(io))
    outpath = joinpath(outdir, "beta_convergence.tex")
    write(outpath, tex)
    println("\n  Saved $outpath")
    println("\n" * "="^65)
    println(tex)
end

# ===========================================================
# 収束チェック本体
# ===========================================================
function run_convergence_check(sampler, kw, rand_init_fn, label, outdir;
    N_raw    = 3000,
    n_chains = 4,
    rhat_steps = 100,   # R-hat を計算する step 間隔
    acf_max_lag = 200,
)
    mkpath(outdir)
    println("\n" * "="^55)
    println("  $label  ($n_chains chains × $N_raw raw iterations)")
    println("="^55)

    # ---------- チェーン実行 ----------
    chains = map(1:n_chains) do i
        init_kw = rand_init_fn()
        println("  chain $i / $n_chains ...")
        full = sampling(sampler, N_raw; burn_in=0, thinning=1, kw..., init_kw...)
        Dict(k => v for (k, v) in full if k ∉ LATENT_KEYS_C)
    end
    println("  Sampling done.")

    pkeys = scalar_plot_keys(chains[1])

    # ---------- 1. トレースプロット (beta のみ) ----------
    println("  Plotting trace plots (beta only) ...")
    beta_dim = size(chains[1]["beta"], 2)
    beta_plts = map(1:beta_dim) do d
        lbl = d <= length(BETA_LABELS) ? BETA_LABELS[d] : L"\beta[%$d]"
        p = plot(; title=lbl, ylabel="", titlefontsize=11,
                 tickfontsize=7, legend=false, leftmargin=3Plots.mm,
                 bottom_margin=1Plots.mm)
        for (ci, ch) in enumerate(chains)
            plot!(p, ch["beta"][:, d];
                  color=CHAIN_COLORS[ci], alpha=0.75, linewidth=0.6)
        end
        p
    end
    savefig(plot(beta_plts...; layout=(2, 4), size=(1600, 550), margin=3Plots.mm),
            joinpath(outdir, "trace.png"))
    println("  Saved trace.png")

    # ---------- 2. R-hat 推移 ----------
    println("  Computing R-hat evolution ...")
    steps = rhat_steps:rhat_steps:N_raw
    rhat_evo = Dict(k => Float64[] for k in pkeys if k != "lp")
    for n in steps
        rd = rhat_all(chains, n)
        for k in keys(rhat_evo)
            base_key = match(r"^(.+)\[(\d+)\]$", k) !== nothing ?
                       match(r"^(.+)\[(\d+)\]$", k).captures[1] : k
            push!(rhat_evo[k], get(rd, base_key, get(rd, k, 1.0)))
        end
    end
    p_rhat = plot(; title="R-hat evolution — $label",
                  xlabel="iteration", ylabel="R-hat",
                  legend=:topright, titlefontsize=10, size=(900, 450),
                  ylims=(0.95, max(1.5, maximum(maximum.(values(rhat_evo))) + 0.05)))
    for k in sort(collect(keys(rhat_evo)))
        v = rhat_evo[k]
        length(v) == 0 && continue
        plot!(p_rhat, collect(steps)[1:length(v)], v; label=k, linewidth=1.2)
    end
    hline!(p_rhat, [1.1]; color=:black, linestyle=:dash, linewidth=2, label="1.1")
    savefig(p_rhat, joinpath(outdir, "rhat_evolution.png"))
    println("  Saved rhat_evolution.png")

    # ---------- 3. ACF プロット ----------
    println("  Computing ACF ...")
    plts_acf = map(pkeys) do k
        p = plot(; title="ACF: $k", xlabel="lag", ylabel="",
                 ylims=(-0.3, 1.05), titlefontsize=8, tickfontsize=6,
                 legend=false, leftmargin=2Plots.mm)
        hline!(p, [0.0, 0.1, -0.1]; color=[:black, :gray, :gray],
               linestyle=[:solid, :dash, :dash], linewidth=[0.8, 0.6, 0.6])
        for (ci, ch) in enumerate(chains)
            vals = acf_mean(get_series(ch, k), acf_max_lag)
            plot!(p, 0:acf_max_lag, vals;
                  color=CHAIN_COLORS[ci], alpha=0.6, linewidth=1.0)
        end
        p
    end
    n_acf = length(plts_acf)
    ncols_acf = min(n_acf, 5)
    nrows_acf = cld(n_acf, ncols_acf)
    savefig(plot(plts_acf...; layout=(nrows_acf, ncols_acf),
                 size=(350*ncols_acf, 250*nrows_acf), margin=2Plots.mm),
            joinpath(outdir, "acf.png"))
    println("  Saved acf.png")

    # ---------- 4. 最終 R-hat バーチャート + ESS ----------
    println("  Computing final R-hat & ESS ...")
    final_rhat = rhat_all(chains, N_raw)

    # ESS (benchmark.jl と同じアルゴリズム)
    function ess_single(cols::Vector{Vector{Float64}})
        M = length(cols); N = length(cols[1])
        N < 4 && return Float64(M * N)
        cm = mean.(cols); gm = mean(cm)
        W_val = mean(var.(cols))
        W_val < 1e-10 && return Float64(M * N)
        B = N/(M-1) * sum((m - gm)^2 for m in cm)
        var_hat = (N-1)/N * W_val + B/N
        t_max = min(N-1, 500)
        rho = [1.0 - sum((cols[m][n]-cols[m][n-t])^2
                          for m in 1:M for n in t+1:N) /
                   (M*(N-t)*2*var_hat) for t in 1:t_max]
        s = 0.0; prev = Inf
        for k in 1:(t_max÷2)
            i1, i2 = 2k-1, 2k
            i2 > t_max && break
            pair = min(rho[i1]+rho[i2], prev)
            pair ≤ 0 && break
            s += pair; prev = pair
        end
        return M * N / (1.0 + 2.0 * s)
    end

    ess_dict = Dict{String, Float64}()
    for (key, _) in chains[1]
        key in LATENT_KEYS_C && continue
        a = chains[1][key]
        if ndims(a) == 1
            cols = [ch[key] for ch in chains]
            ess_dict[key] = ess_single(cols)
        elseif ndims(a) == 2
            min_ess = Inf
            for d in 1:size(a, 2)
                cols = [ch[key][:, d] for ch in chains]
                min_ess = min(min_ess, ess_single(cols))
            end
            ess_dict[key] = min_ess
        end
    end

    # バーチャート
    sorted_keys = sort(collect(keys(final_rhat)))
    rhat_vals   = [final_rhat[k] for k in sorted_keys]
    bar_colors  = [v > 1.1 ? :crimson : :steelblue for v in rhat_vals]

    p_sum = bar(sorted_keys, rhat_vals;
                title="Final R-hat — $label  (N=$N_raw raw)",
                ylabel="R-hat", xrotation=40, legend=false,
                color=bar_colors, titlefontsize=10, tickfontsize=8,
                size=(800, 420), margin=5Plots.mm)
    hline!(p_sum, [1.1]; color=:black, linestyle=:dash, linewidth=2)
    savefig(p_sum, joinpath(outdir, "rhat_bar.png"))
    println("  Saved rhat_bar.png")

    # テキスト表示
    println("\n  Results (N_raw = $N_raw per chain):")
    @printf("  %-15s  %8s  %10s\n", "parameter", "R-hat", "ESS")
    println("  " * "-"^37)
    for k in sorted_keys
        rh = final_rhat[k]
        es = get(ess_dict, k, NaN)
        flag = rh > 1.1 ? " ←!" : ""
        @printf("  %-15s  %8.4f  %10.1f%s\n", k, rh, es, flag)
    end
    return chains, final_rhat, ess_dict
end

# ===========================================================
# メイン
# ===========================================================
function main()
    Random.seed!(42)
    outbase = "/workspaces/EFsCsn/test/produc/output_multichain"
    y, W, feature, K, T = load_produc()
    N_raw = 10000

    sampler_entries = Tuple{String, Vector{<:Dict}}[]

    # --- ZeroDelta ---
    zd = ZeroDeltaPostSampler(y, W, feature)
    sc_zd = tune_rhoS(zd)
    zd_chains, _, _ = run_convergence_check(zd, (rhoS_prop_scale=sc_zd,), rand_init_zd,
        "ZeroDelta", joinpath(outbase, "zerodelta"); N_raw=N_raw)
    push!(sampler_entries, ("Normal", zd_chains))

    # --- FixedDelta ---
    fd = FixedDeltaPostSampler(y, W, feature)
    δs_fd, τs_fd, ρs_fd = tune_delta_tau_rhoS(fd)
    fd_chains, _, _ = run_convergence_check(fd,
        (delta_prop_scale=δs_fd, tau2_prop_scale=τs_fd, rhoS_prop_scale=ρs_fd),
        rand_init_fd, "FixedDelta", joinpath(outbase, "fixeddelta"); N_raw=N_raw)
    push!(sampler_entries, ("FS-CSN", fd_chains))

    # --- TemporalDelta ---
    td = TemporalDeltaPostSampler(y, W, feature)
    δs_td, τs_td, ρs_td = tune_delta_tau_rhoS(td)
    td_chains, _, _ = run_convergence_check(td,
        (delta_prop_scale=δs_td, tau2_prop_scale=τs_td, rhoS_prop_scale=ρs_td),
        () -> rand_init_td(T), "TemporalDelta", joinpath(outbase, "temporaldelta"); N_raw=N_raw)
    push!(sampler_entries, ("TL", td_chains))

    # --- SpatialDelta ---
    sd = SpatialDeltaPostSampler(y, W, feature)
    δs_sd, τs_sd, ρs_sd = tune_delta_tau_rhoS(sd)
    sd_chains, _, _ = run_convergence_check(sd,
        (delta_prop_scale=δs_sd, tau2_prop_scale=τs_sd, rhoS_prop_scale=ρs_sd),
        () -> rand_init_sd(K), "SpatialDelta", joinpath(outbase, "spatialdelta"); N_raw=N_raw)
    push!(sampler_entries, ("SL", sd_chains))

    # --- 4サンプラー統合トレースプロット (6行×4列: 行=beta次元(intercept除く), 列=サンプラー) ---
    println("\n  Plotting combined trace (6 beta × 4 samplers) ...")
    beta_all = 7
    beta_dims = 2:beta_all   # β_intercept (d=1) を除外
    n_beta_plot = length(beta_dims)
    n_samplers  = length(sampler_entries)

    # 各beta次元ごとに全サンプラー共通のylims計算
    ylims_per_d = Dict(d =>
        let vals = vcat([ch["beta"][:, d]
                         for (_, chains) in sampler_entries
                         for ch in chains]...)
            lo, hi = minimum(vals), maximum(vals)
            pad = 0.05 * (hi - lo + 1e-8)
            (lo - pad, hi + pad)
        end
        for d in beta_dims)

    combined_plts = Plots.Plot[]
    for (ri, d) in enumerate(beta_dims)
        for (si, (slabel, chains)) in enumerate(sampler_entries)
            row_title  = ri == 1 ? slabel : ""
            col_ylabel = si == 1 ? BETA_LABELS[d] : ""
            p = plot(; title=row_title, ylabel=col_ylabel,
                     ylims=ylims_per_d[d],
                     titlefontsize=10, labelfontsize=9,
                     yguidefontrotation=-90,
                     tickfontsize=5, legend=false,
                     yformatter=(si == 1 ? :auto : Returns("")),
                     left_margin=(si == 1 ? 9 : 1)*Plots.mm,
                     top_margin=(ri == 1 ? 4 : 0)*Plots.mm,
                     bottom_margin=0Plots.mm)
            for (ci, ch) in enumerate(chains)
                plot!(p, ch["beta"][:, d];
                      color=CHAIN_COLORS[ci], alpha=0.75, linewidth=1.0)
            end
            push!(combined_plts, p)
        end
    end
    savefig(plot(combined_plts...; layout=(n_beta_plot, n_samplers),
                 size=(n_samplers*350, n_beta_plot*160), margin=1Plots.mm),
            joinpath(outbase, "combined_trace_beta.png"))
    println("  Saved combined_trace_beta.png")

    println("\nDone. Results saved to $outbase/")

    # ---------- LaTeX 収束表 (beta, 既存 samples.jld2 から) ----------
    println("\n  Generating beta convergence LaTeX table ...")
    make_beta_convergence_tex(outbase)
end

main()
