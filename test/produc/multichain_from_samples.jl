using Pkg; Pkg.activate(".")
ENV["GKSwstype"] = "100"
using Random, Statistics, JLD2, YAML, CSV, DataFrames, Plots, LaTeXStrings
gr()
using EFsCsn

include("/workspaces/EFsCsn/test/functions_for_test.jl")

const CHAIN_COLORS = [:steelblue, :crimson, :forestgreen, :darkorange]
const BETA_LABELS = [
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
    setting = YAML.load_file(joinpath(folder, "setting.yaml"))
    W = Matrix(DataFrame(CSV.File(joinpath(folder, "data/W.csv"), header=false)))
    K = size(W, 1)
    T = setting["T"]
    T_future = setting["T_future"]
    dim = setting["feature_dim"]
    y = Matrix(DataFrame(CSV.File(joinpath(folder, "data/y.csv"), header=false)))[1:T, :]
    feature = permutedims(
        reshape(Matrix(DataFrame(CSV.File(
            joinpath(folder, "data/feature.csv"), header=false))), K, T+T_future, dim),
        [2, 1, 3])[1:T, :, :]
    return y, W, feature
end

# ===========================================================
# ZeroDelta 用 rhoS チューニング (init 値対応版)
# ===========================================================
function find_good_prop_zerodelta(sampler, init_kw; limit=10)
    lo, hi = 0.0, 0.5
    sc = (lo + hi) / 2
    ar = 0.0
    i = 0
    println("start tuning parameters of proposal distribution (ZeroDelta)")
    while (ar < 0.4 || ar > 0.6) && i < limit
        res = sampling(sampler, 10000; burn_in=1000, thinning=1, rhoS_prop_scale=sc, init_kw...)
        ar = length(unique(res["rhoS"])) / 10000
        ar < 0.4 ? (hi = sc) : (lo = sc)
        sc = (lo + hi) / 2
        println("  rhoS_scale=$(round(sc,digits=6)), accept=$(round(ar,digits=4))")
        i += 1
    end
    println("end tuning parameters of proposal distribution (ZeroDelta)")
    return sc
end

# ===========================================================
# delta/tau2/rhoS チューニング (init 値対応・探索範囲調整版)
# ===========================================================
function find_good_prop_with_init(sampler, init_kw;
    delta_hi  = 1.0,
    tau2_hi   = 0.25,
    rhoS_hi   = 0.5,
    limit     = 10,
)
    δlo, δhi = 0.0, delta_hi
    τlo, τhi = 0.0, tau2_hi
    ρlo, ρhi = 0.0, rhoS_hi
    δs = (δlo+δhi)/2; τs = (τlo+τhi)/2; ρs = (ρlo+ρhi)/2
    aδ = aτ = aρ = 0.0
    i = 0
    println("start tuning parameters of proposal distribution")
    println("  search range: delta=[0,$delta_hi], tau2=[0,$tau2_hi], rhoS=[0,$rhoS_hi]")
    while any(x -> x < 0.4 || x > 0.6, [aδ, aτ, aρ]) && i < limit
        res = sampling(sampler, 10000; burn_in=1000, thinning=1,
            delta_prop_scale=δs, tau2_prop_scale=τs, rhoS_prop_scale=ρs,
            init_kw...)
        ndc = ndims(res["delta"]) == 1 ? 1 : size(res["delta"], 2)
        aδ = length(unique(res["delta"])) / (10000 * ndc)
        aτ = length(unique(res["tau2"])) / 10000
        aρ = length(unique(res["rhoS"])) / 10000
        aδ < 0.4 ? (δhi = δs) : (δlo = δs)
        aτ < 0.4 ? (τhi = τs) : (τlo = τs)
        aρ < 0.4 ? (ρhi = ρs) : (ρlo = ρs)
        δs=(δlo+δhi)/2; τs=(τlo+τhi)/2; ρs=(ρlo+ρhi)/2; i+=1
        println("  [$(i)] delta=$(round(δs,digits=6)) tau2=$(round(τs,digits=8)) rhoS=$(round(ρs,digits=6))")
        println("    accept: delta=$(round(aδ,digits=4)) tau2=$(round(aτ,digits=4)) rhoS=$(round(aρ,digits=4))")
    end
    println("end tuning parameters of proposal distribution")
    return δs, τs, ρs
end

# ===========================================================
# トレースプロット
# ===========================================================
function make_trace_plot(chains, outpath)
    beta_dim = size(chains[1]["beta"], 2)

    beta_plts = map(1:beta_dim) do d
        lbl = d <= length(BETA_LABELS) ? BETA_LABELS[d] : L"\beta[%$d]"
        p = plot(; title=lbl, ylabel="", titlefontsize=10, tickfontsize=6,
                 legend=false, leftmargin=3Plots.mm, bottom_margin=1Plots.mm)
        for (ci, ch) in enumerate(chains)
            plot!(p, ch["beta"][:, d]; color=CHAIN_COLORS[ci], alpha=0.75, linewidth=0.5)
        end
        p
    end

    scalar_keys = ["sigma2", "rhoT", "tau2", "rhoS"]
    if haskey(chains[1], "delta")
        push!(scalar_keys, "delta_mean")
    end
    for k in ["mu_delta", "nu2_delta", "lp"]
        haskey(chains[1], k) && push!(scalar_keys, k)
    end

    scalar_plts = map(scalar_keys) do key
        p = plot(; title=key, ylabel="", titlefontsize=10, tickfontsize=6,
                 legend=false, leftmargin=3Plots.mm, bottom_margin=1Plots.mm)
        for (ci, ch) in enumerate(chains)
            vals = key == "delta_mean" ?
                (ndims(ch["delta"]) == 1 ? ch["delta"] : vec(mean(ch["delta"], dims=2))) :
                ch[key]
            plot!(p, vals; color=CHAIN_COLORS[ci], alpha=0.75, linewidth=0.5)
        end
        p
    end

    all_plts = vcat(beta_plts, scalar_plts)
    n = length(all_plts)
    ncols = min(n, 4)
    nrows = cld(n, ncols)
    savefig(
        plot(all_plts...; layout=(nrows, ncols),
             size=(ncols*380, nrows*230), margin=3Plots.mm),
        outpath
    )
    println("  Saved $(basename(outpath))")
end

# ===========================================================
# 4チェーン実行 (thinning=1, 同一初期値, 異なる乱数シード)
# ===========================================================
function run_4chains(sampler, init_kw, prop_kw, label, outdir;
    seeds    = [100, 200, 300, 400],
    N_sample = 100_000,
    burn_in  = 10_000,
)
    mkpath(outdir)
    println("\n" * "="^60)
    println("  $label — 4 chains × $N_sample samples (thinning=1, burn_in=$burn_in)")
    println("  Initial values: last sample of samples.jld2")
    println("="^60)

    chains = map(enumerate(seeds)) do (i, seed)
        Random.seed!(seed)
        println("  chain $i  (seed=$seed) ...")
        full = sampling(sampler, N_sample; burn_in=burn_in, thinning=1, prop_kw..., init_kw...)
        filter(kv -> kv.first ∉ ("theta", "alpha"), full)
    end
    println("  Sampling done.")

    make_trace_plot(chains, joinpath(outdir, "trace.png"))

    for (i, ch) in enumerate(chains)
        chain_data = ch
        @save joinpath(outdir, "chain_$(i).jld2") chain_data
    end
    println("  Chains saved to $(outdir)/chain_*.jld2")

    return chains
end

# ===========================================================
# メイン
# ===========================================================
function main()
    outbase    = "/workspaces/EFsCsn/test/produc/output_multichain_from_samples"
    produc_out = "/workspaces/EFsCsn/test/produc/output"
    mkpath(outbase)

    y, W, feature = load_produc()

    # ----------------------------------------
    # SpatialDelta (再チューニング・再サンプリングのみ)
    # ----------------------------------------
    println("\n--- SpatialDelta ---")
    ref = JLD2.load(joinpath(produc_out, "spatialdeltapostsampler/samples.jld2"))["lagged_results"]
    println("  keys: $(sort(collect(keys(ref))))")
    init_sd = (
        theta_init     = ref["theta"][end, :, :],
        alpha_init     = ref["alpha"][end, :, :],
        beta_init      = ref["beta"][end, :],
        sigma2_init    = ref["sigma2"][end],
        rhoT_init      = ref["rhoT"][end],
        delta_init     = ref["delta"][end, :],
        tau2_init      = ref["tau2"][end],
        rhoS_init      = ref["rhoS"][end],
        mu_delta_init  = ref["mu_delta"][end],
        nu2_delta_init = ref["nu2_delta"][end],
    )
    sd = SpatialDeltaPostSampler(y, W, feature)
    # SpatialDelta: delta≈±0.99 → lambda≈±22 なので lambda 空間での分散を大きく
    δs_sd, τs_sd, ρs_sd = find_good_prop_with_init(sd, init_sd;
        delta_hi=200.0, tau2_hi=1e-6, rhoS_hi=0.5)
    run_4chains(sd, init_sd,
        (delta_prop_scale=δs_sd, tau2_prop_scale=τs_sd, rhoS_prop_scale=ρs_sd),
        "SpatialDelta", joinpath(outbase, "spatialdelta"))

    println("\n" * "="^60)
    println("Done. Output: $outbase/spatialdelta/")
    println("  trace.png, chain_*.jld2")
    println("="^60)
end

main()
