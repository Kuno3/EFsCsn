using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using Random, Statistics, JLD2, YAML, CSV, DataFrames, Printf
using EFsCsn
include(joinpath(@__DIR__, "functions_for_test.jl"))

const LATENT_KEYS = Set(["theta", "alpha"])

# ======================================================
# 各サンプラー用ランダム初期値生成 (多重ディスパッチ)
# rhoS, rhoT ∈ (0,1): rand()
# sigma2, tau2 > 0  : exp(randn()) (対数正規)
# delta ∈ (-1,1)    : tanh(randn())
# ======================================================
function random_init_kw(sampler::ZeroDeltaPostSampler)
    return (rhoS_init=rand(), rhoT_init=rand(),
            sigma2_init=exp(randn()), tau2_init=exp(randn()))
end
function random_init_kw(sampler::FixedDeltaPostSampler)
    return (rhoS_init=rand(), rhoT_init=rand(),
            sigma2_init=exp(randn()), tau2_init=exp(randn()),
            delta_init=tanh(randn()))
end
function random_init_kw(sampler::TemporalDeltaPostSampler)
    return (rhoS_init=rand(), rhoT_init=rand(),
            sigma2_init=exp(randn()), tau2_init=exp(randn()),
            delta_init=tanh.(randn(sampler.T)))
end
function random_init_kw(sampler::SpatialDeltaPostSampler)
    return (rhoS_init=rand(), rhoT_init=rand(),
            sigma2_init=exp(randn()), tau2_init=exp(randn()),
            delta_init=tanh.(randn(sampler.K)))
end

# ======================================================
# R-hat 計算 (潜在変数除く, start_idx: 1-based)
# ======================================================
function compute_rhat(chains::Vector{<:Dict}, start_idx::Int, end_idx::Int=typemax(Int); thin::Int=1)
    M = length(chains)
    max_rhat = 1.0
    for (key, _) in chains[1]
        (key in LATENT_KEYS || key == "lp") && continue
        chain_arrs = map(chains) do ch
            arr = ch[key]
            ei  = min(end_idx, size(arr, 1))
            idx = start_idx:thin:ei          # thinning を適用
            ndims(arr) == 1 ? reshape(arr[idx], :, 1) :
            ndims(arr) == 2 ? arr[idx, :] :
                reshape(arr[idx, :, :], length(idx), :)
        end
        N = size(chain_arrs[1], 1)
        N < 4 && continue
        for d in 1:size(chain_arrs[1], 2)
            cols        = [a[:, d] for a in chain_arrs]
            chain_means = mean.(cols)
            W           = mean(var.(cols))
            W < 1e-10 && continue
            B       = N / (M-1) * sum((m - mean(chain_means))^2 for m in chain_means)
            var_hat = (N-1)/N * W + B/N
            max_rhat = max(max_rhat, sqrt(var_hat / W))
        end
    end
    return max_rhat
end

# ======================================================
# R-hat < threshold を満たす最小 burn-in を探索
# ======================================================
function find_sufficient_burnin(chains; step=100, rhat_threshold=1.1, check_window=1000, rhat_thin=5000)
    N_total = length(chains[1]["lp"])
    for b in 0:step:(N_total - step - 1)
        N_total - b < 2 * step && break
        # burn-in b の直後 check_window thinned サンプル (= check_window * rhat_thin raw サンプル)
        # を rhat_thin でthinningしてR-hat計算
        # → 自己相関の影響を軽減し, 局所的な収束をより正確に判定する
        end_idx = min(b + check_window * rhat_thin, N_total)
        rhat = compute_rhat(chains, b + 1, end_idx; thin=rhat_thin)
        if rhat < rhat_threshold
            return b, rhat
        end
    end
    return N_total, NaN
end

# ======================================================
# Multichain ESS (BDA3/Stan バリオグラム法 + Geyer 初期単調列法)
#
# 入力: chains — 各 Dict が N サンプル分のパラメータを持つ Vector
# 各パラメータ次元の ESS を計算し、全体の最小値を返す。
#
# アルゴリズム:
#   var_hat = (N-1)/N * W + B/N  (R-hat と同じ分散推定)
#   V_t = 1/(M*(N-t)) * Σ_m Σ_{n>t} (x_{n,m} - x_{n-t,m})^2
#   ρ_t = 1 - V_t / (2 * var_hat)
#   P_k = ρ_{2k-1} + ρ_{2k},  単調化: P_k ← min(P_k, P_{k-1})
#   ESS = M*N / (1 + 2*Σ_k P_k)  (P_k ≤ 0 で打ち切り)
# ======================================================
function compute_ess_multichain(chains::Vector{<:Dict}; start_idx::Int=1, thin::Int=1)
    M = length(chains)
    N_raw = length(chains[1]["lp"])
    idx = start_idx:thin:N_raw
    N = length(idx)
    N < 4 && return Float64(M * N)

    min_ess = Inf
    for (key, _) in chains[1]
        (key in LATENT_KEYS || key == "lp") && continue
        chain_arrs = map(chains) do ch
            arr = ch[key]
            ei = min(N_raw, size(arr, 1))
            local_idx = start_idx:thin:ei
            if ndims(arr) == 1
                reshape(arr[local_idx], :, 1)
            elseif ndims(arr) == 2
                arr[local_idx, :]
            else
                reshape(arr[local_idx, :, :], length(local_idx), :)
            end
        end
        for d in 1:size(chain_arrs[1], 2)
            cols        = [a[:, d] for a in chain_arrs]
            chain_means = mean.(cols)
            grand_mean  = mean(chain_means)
            W           = mean(var.(cols))
            W < 1e-10 && continue
            B       = N / (M-1) * sum((m - grand_mean)^2 for m in chain_means)
            var_hat = (N-1)/N * W + B/N

            t_max = min(N-1, 500)
            rho   = [1.0 - sum((col[n]-col[n-t])^2
                               for col in cols for n in t+1:N) /
                         (M * (N-t) * 2 * var_hat)
                     for t in 1:t_max]

            sum_rho   = 0.0
            prev_pair = Inf
            for k in 1:(t_max ÷ 2)
                i1, i2 = 2k-1, 2k
                i2 > t_max && break
                pair      = min(rho[i1] + rho[i2], prev_pair)
                pair ≤ 0  && break
                sum_rho  += pair
                prev_pair  = pair
            end
            min_ess = min(min_ess, M * N / (1.0 + 2.0 * sum_rho))
        end
    end
    return isinf(min_ess) ? Float64(M * N) : min_ess
end

# ======================================================
# データ生成
# ======================================================
function setup_data_zerodelta()
    setting = load_yaml(joinpath(@__DIR__, "spatialdeltasimulator", "setting.yaml"))
    W   = generate_grid_adjacency(setting["grid_dim"])
    T   = setting["T"]; T_future = setting["T_future"]; dim = setting["feature_dim"]
    Random.seed!(1)
    K       = size(W, 1)
    feature = randn(T+T_future, K, dim)
    feature[:, :, dim] = ones(T+T_future, K)
    simulator = ZeroDeltaSimulator(T+T_future, W, feature,
        beta=[1.0; 0.5], sigma2=0.01, rhoT=0.5, tau2=1.0, rhoS=0.5, seed=1)
    simulate(simulator)
    return simulator, setting, T, K
end

# ======================================================
# チューニング: ZeroDelta 専用
# ======================================================
function tune_zerodelta(sampler; n_tune=2000, limit=8)
    rhoS_low, rhoS_high, rhoS_scale, accept_rhoS, i = 0.0, 0.5, 0.1, 0.0, 0
    println("  Tuning rhoS_prop_scale...")
    while (accept_rhoS < 0.4 || accept_rhoS > 0.6) && i < limit
        res = sampling(sampler, n_tune; burn_in=0, thinning=1, rhoS_prop_scale=rhoS_scale)
        accept_rhoS = length(unique(res["rhoS"])) / n_tune
        accept_rhoS < 0.4 ? (rhoS_high = rhoS_scale) : (rhoS_low = rhoS_scale)
        rhoS_scale = (rhoS_low + rhoS_high) / 2; i += 1
    end
    println("  -> rhoS_scale=$(round(rhoS_scale,digits=4)), accept=$(round(accept_rhoS,digits=3))")
    return rhoS_scale
end

# ======================================================
# チューニング: delta / tau2 / rhoS を持つサンプラー共通
# ======================================================
function tune_delta_sampler(sampler; n_tune=2000, limit=8,
    δ_range=(0.0,1.0), τ_range=(0.0,0.25), ρ_range=(0.0,0.5))
    δ_low,δ_high = δ_range; τ_low,τ_high = τ_range; ρ_low,ρ_high = ρ_range
    δ_scale=(δ_low+δ_high)/2; τ_scale=(τ_low+τ_high)/2; ρ_scale=(ρ_low+ρ_high)/2
    accept_δ=accept_τ=accept_ρ=0.0; i=0
    println("  Tuning delta / tau2 / rhoS proposal scales...")
    while any(x->x<0.4||x>0.6, [accept_δ,accept_τ,accept_ρ]) && i<limit
        res = sampling(sampler, n_tune; burn_in=0, thinning=1,
            delta_prop_scale=δ_scale, tau2_prop_scale=τ_scale, rhoS_prop_scale=ρ_scale)
        n_dc = ndims(res["delta"])==1 ? 1 : size(res["delta"],2)
        accept_δ = length(unique(res["delta"]))/(n_tune*n_dc)
        accept_τ = length(unique(res["tau2"]))/n_tune
        accept_ρ = length(unique(res["rhoS"]))/n_tune
        accept_δ<0.4 ? (δ_high=δ_scale) : (δ_low=δ_scale)
        accept_τ<0.4 ? (τ_high=τ_scale) : (τ_low=τ_scale)
        accept_ρ<0.4 ? (ρ_high=ρ_scale) : (ρ_low=ρ_scale)
        δ_scale=(δ_low+δ_high)/2; τ_scale=(τ_low+τ_high)/2; ρ_scale=(ρ_low+ρ_high)/2; i+=1
    end
    println("  -> delta=$(round(δ_scale,digits=4)), tau2=$(round(τ_scale,digits=4)), rhoS=$(round(ρ_scale,digits=4))")
    println("  -> accept_δ=$(round(accept_δ,digits=3)), accept_τ=$(round(accept_τ,digits=3)), accept_ρ=$(round(accept_ρ,digits=3))")
    return δ_scale, τ_scale, ρ_scale
end

# ======================================================
# 1 サンプラーのベンチマーク
#
# 手順:
#   1. 計算時間計測 (warmup + N_timing iters)
#   2. burn-in 探索: 4 チェーン × N_burnin_search iters でR-hat < 1.1
#      を満たす最小 burn-in を特定 (各チェーンの初期値をランダム化)
#   3. ESS 計算: 各チェーンで burn-in 後に thinning=thin_interval で
#      N_ess_samples サンプルを収集 → BDA3/Geyer multichain ESS
# ======================================================
function run_sampler_rhat_benchmark(sampler, kw, label;
    N_warmup        = 30,
    N_timing        = 500,
    N_burnin_search = 500000,
    burnin_step     = 100,
    rhat_threshold  = 1.1,
    thin_interval   = 5000,
    randomize_init  = true
)
    println("\n--- $label ---")

    # --------------------------------------------------
    # 1. 計算時間計測
    # --------------------------------------------------
    sampling(sampler, N_warmup; burn_in=0, thinning=1, kw...)
    GC.gc(); t0 = time_ns()
    sampling(sampler, N_timing; burn_in=0, thinning=1, kw...)
    time_ms = (time_ns() - t0) / 1e6 / N_timing

    # --------------------------------------------------
    # 2. burn-in 探索 (4 チェーン × N_burnin_search iters)
    #    theta は不要なので即廃棄してメモリ節約
    # --------------------------------------------------
    # thinning=thin_interval で保存 → メモリ使用量を 1/thin_interval に削減
    n_burn_thin = N_burnin_search ÷ thin_interval
    println("  [Step 1] burn-in search: 4 chains × $N_burnin_search iters " *
            "(thinning=$thin_interval → $n_burn_thin stored samples/chain) ...")
    burnin_chains = map(1:4) do _
        init_kw = randomize_init ? random_init_kw(sampler) : NamedTuple()
        full = sampling(sampler, n_burn_thin; burn_in=0, thinning=thin_interval, kw..., init_kw...)
        lean = Dict(k => v for (k, v) in full if k ∉ LATENT_KEYS)
        GC.gc(); lean
    end

    # find_sufficient_burnin: thinned samples 上で step=1 (= thin_interval raw iters)
    burnin_thinned, rhat = find_sufficient_burnin(burnin_chains;
        step=1, rhat_threshold=rhat_threshold, rhat_thin=1)
    burnin = burnin_thinned * thin_interval  # raw iterations に変換

    if burnin_thinned >= n_burn_thin
        @printf("  %.3f ms/iter | burn-in > %d (収束未達)\n", time_ms, N_burnin_search)
        burnin_chains = nothing; GC.gc()
        return (sampler=label, time_ms=time_ms, burnin=N_burnin_search,
                rhat=NaN, n_ess_samples=0, thin_interval=thin_interval, ess=0.0)
    end
    @printf("  burn-in = %d | max R-hat = %.4f\n", burnin, rhat)

    # --------------------------------------------------
    # 3. ESS 計算: burn-in search チェーンの burn-in 後 thinned サンプルをそのまま使用
    # --------------------------------------------------
    n_thinned = n_burn_thin - burnin_thinned
    println("  [Step 2] ESS from burn-in chains: $n_thinned thinned samples/chain ...")
    ess = compute_ess_multichain(burnin_chains; start_idx=burnin_thinned + 1, thin=1)
    @printf("  ESS = %.1f  (4 chains × %d thinned samples)\n", ess, n_thinned)

    burnin_chains = nothing; GC.gc()
    return (sampler=label, time_ms=time_ms, burnin=burnin,
            rhat=rhat, n_ess_samples=n_thinned, thin_interval=thin_interval, ess=ess)
end

# ======================================================
# ZeroDeltaSimulator データ用: 全サンプラーをベンチマーク
# ======================================================
function benchmark_all_samplers_zerodelta(simulator, T;
    N_warmup        = 30,
    N_timing        = 500,
    N_burnin_search = 500000,
    thin_interval   = 5000
)
    y    = simulator.y[1:T, :]
    W    = simulator.W
    feat = simulator.feature[1:T, :, :]

    results = []

    sampler = ZeroDeltaPostSampler(y, W, feat)
    ρ0 = tune_zerodelta(sampler)
    push!(results, run_sampler_rhat_benchmark(sampler, (rhoS_prop_scale=ρ0,), "ZeroDelta";
        N_warmup, N_timing, N_burnin_search, thin_interval))

    sampler = FixedDeltaPostSampler(y, W, feat)
    δ, τ, ρ = tune_delta_sampler(sampler)
    push!(results, run_sampler_rhat_benchmark(sampler,
        (delta_prop_scale=δ, tau2_prop_scale=τ, rhoS_prop_scale=ρ), "FixedDelta";
        N_warmup, N_timing, N_burnin_search, thin_interval))

    sampler = TemporalDeltaPostSampler(y, W, feat)
    δ, τ, ρ = tune_delta_sampler(sampler)
    push!(results, run_sampler_rhat_benchmark(sampler,
        (delta_prop_scale=δ, tau2_prop_scale=τ, rhoS_prop_scale=ρ), "TemporalDelta";
        N_warmup, N_timing, N_burnin_search, thin_interval))

    sampler = SpatialDeltaPostSampler(y, W, feat)
    δ, τ, ρ = tune_delta_sampler(sampler)
    push!(results, run_sampler_rhat_benchmark(sampler,
        (delta_prop_scale=δ, tau2_prop_scale=τ, rhoS_prop_scale=ρ), "SpatialDelta";
        N_warmup, N_timing, N_burnin_search, thin_interval))

    return results
end

# ======================================================
# サマリ表示 + CSV 保存
# ======================================================
function print_summary_zerodelta(results, label, K, T;
    outdir = joinpath(@__DIR__, "results")
)
    thin = isempty(results) ? 0 : results[1].thin_interval
    n    = isempty(results) ? 0 : results[1].n_ess_samples
    println("\n" * "="^92)
    println("BENCHMARK SUMMARY [$label]  (K=$K, T=$T)")
    println("Convergence : 4 チェーン, max R-hat < 1.1 を満たす最小 burn-in (step=100)")
    println("ESS sampling: burn-in 後に thinning=$thin で $n サンプル/チェーン収集")
    println("ESS formula : BDA3/Stan バリオグラム法 + Geyer 初期単調列法")
    println("="^92)
    @printf("%-20s  %10s  %12s  %8s  %10s\n",
            "Sampler", "ms/iter", "burn-in", "R-hat", "ESS")
    println("-"^92)
    for r in results
        if isnan(r.rhat)
            @printf("%-20s  %10.3f  %12s  %8s  %10s\n",
                    r.sampler, r.time_ms, ">$(r.burnin)", "NaN", "0")
        else
            @printf("%-20s  %10.3f  %12d  %8.4f  %10.1f\n",
                    r.sampler, r.time_ms, r.burnin, r.rhat, r.ess)
        end
    end
    println("="^92)

    mkpath(outdir)
    df = DataFrame(
        sampler      = [r.sampler      for r in results],
        ms_per_iter  = [r.time_ms      for r in results],
        burnin       = [isnan(r.rhat) ? missing : r.burnin for r in results],
        rhat         = [r.rhat         for r in results],
        n_ess_samples= [r.n_ess_samples for r in results],
        thin_interval= [r.thin_interval for r in results],
        ess          = [r.ess          for r in results],
    )
    csvpath = joinpath(outdir, "benchmark_zerodelta.csv")
    CSV.write(csvpath, df)
    println("\n  → 結果を保存しました: $csvpath")
end

# ======================================================
# メイン
# ======================================================
function run_benchmark()
    println("\n" * "#"^60)
    println("# データ生成: ZeroDeltaSimulator (真の delta = 0)")
    println("# 収束判定: R-hat < 1.1")
    println("# ESS: burn-in search チェーンの burn-in 後サンプルを thinning=5000 で間引き (max 500000 iters)")
    println("#"^60)
    sim_zd, _, T, K = setup_data_zerodelta()
    results = benchmark_all_samplers_zerodelta(sim_zd, T)
    print_summary_zerodelta(results, "ZeroDeltaSimulator data", K, T)
end

run_benchmark()
