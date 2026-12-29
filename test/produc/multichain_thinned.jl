using Pkg; Pkg.activate(".")
ENV["GKSwstype"] = "100"
using Random, Statistics, JLD2, YAML, CSV, DataFrames, Printf
using EFsCsn

include("/workspaces/EFsCsn/test/functions_for_test.jl")

# ===========================================================
# Tuned proposal scales from raw 100k chains
# ===========================================================
const PROP_SCALES = Dict(
    "zerodelta"     => (rhoS_prop_scale=0.375,),
    "fixeddelta"    => (delta_prop_scale=0.0249, tau2_prop_scale=9e-8, rhoS_prop_scale=0.2117),
    "temporaldelta" => (delta_prop_scale=0.9995, tau2_prop_scale=1e-8, rhoS_prop_scale=0.0593),
    "spatialdelta"  => (delta_prop_scale=11.62,  tau2_prop_scale=1e-8, rhoS_prop_scale=0.0540),
)

# Thinning = 2 * IAT_worst_beta, targeting ESS >= 750 with N=1000
const THINNING = Dict(
    "zerodelta"     => 600,
    "fixeddelta"    => 800,
    "temporaldelta" => 1200,
    "spatialdelta"  => 3000,
)

const SAMPLER_CONFIG = [
    ("zerodelta",     "Normal"),
    ("fixeddelta",    "FS-CSN"),
    ("temporaldelta", "TL"),
    ("spatialdelta",  "SL"),
]

const N_CHAINS  = 4
const N_SAMPLE  = 1000
const BURN_IN   = 10_000
const SEEDS     = [100, 200, 300, 400]

# ===========================================================
# Data loading
# ===========================================================
function load_produc()
    folder = "/workspaces/EFsCsn/test/produc"
    setting = YAML.load_file(joinpath(folder, "setting.yaml"))
    W = Matrix(DataFrame(CSV.File(joinpath(folder, "data/W.csv"), header=false)))
    T = setting["T"]
    T_future = setting["T_future"]
    dim = setting["feature_dim"]
    y = Matrix(DataFrame(CSV.File(joinpath(folder, "data/y.csv"), header=false)))[1:T, :]
    feature = permutedims(
        reshape(Matrix(DataFrame(CSV.File(
            joinpath(folder, "data/feature.csv"), header=false))), size(W,1), T+T_future, dim),
        [2, 1, 3])[1:T, :, :]
    return y, W, feature
end

# ===========================================================
# Init values from samples.jld2
# ===========================================================
function load_init(sampler_key)
    base = "/workspaces/EFsCsn/test/produc/output"
    path = joinpath(base, "$(sampler_key)postsampler", "samples.jld2")
    ref  = JLD2.load(path)["lagged_results"]
    init = Dict{Symbol,Any}(
        :theta_init  => ref["theta"][end, :, :],
        :alpha_init  => ref["alpha"][end, :, :],
        :beta_init   => ref["beta"][end, :],
        :sigma2_init => ref["sigma2"][end],
        :rhoT_init   => ref["rhoT"][end],
        :tau2_init   => ref["tau2"][end],
        :rhoS_init   => ref["rhoS"][end],
    )
    if haskey(ref, "delta")
        init[:delta_init] = ref["delta"][end, :]   # may be scalar or vector
        # coerce scalar arrays
        if length(init[:delta_init]) == 1
            init[:delta_init] = init[:delta_init][1]
        end
    end
    if haskey(ref, "mu_delta")
        init[:mu_delta_init]  = ref["mu_delta"][end]
        init[:nu2_delta_init] = ref["nu2_delta"][end]
    end
    return NamedTuple(init)
end

# zerodelta has no alpha/delta
function load_init_zerodelta()
    base = "/workspaces/EFsCsn/test/produc/output"
    ref  = JLD2.load(joinpath(base, "zerodeltapostsampler", "samples.jld2"))["lagged_results"]
    return (
        theta_init  = ref["theta"][end, :, :],
        beta_init   = ref["beta"][end, :],
        sigma2_init = ref["sigma2"][end],
        rhoT_init   = ref["rhoT"][end],
        tau2_init   = ref["tau2"][end],
        rhoS_init   = ref["rhoS"][end],
    )
end

# ===========================================================
# ESS (Geyer initial monotone sequence)
# ===========================================================
function ess_geyer(x::AbstractVector)
    n = length(x)
    x = x .- mean(x)
    # full autocorrelation via FFT-based approach
    # Use simple lag-k estimator up to max_lag
    max_lag = min(n - 1, 2000)
    gamma0 = dot(x, x) / n
    gamma0 < 1e-15 && return float(n)

    # Compute gamma_k for k = 0,1,2,...
    gammas = Vector{Float64}(undef, max_lag + 1)
    gammas[1] = gamma0
    for k in 1:max_lag
        gammas[k+1] = dot(x[1:n-k], x[k+1:n]) / n
    end

    # Pair sums: Gamma_m = gamma_{2m} + gamma_{2m+1}
    # ESS = n / (-1 + 2*sum_m Gamma_m) where sum stops when Gamma_m <= 0
    ess_denom = -gamma0
    for m in 0:(div(max_lag, 2) - 1)
        pair = gammas[2m+1+1] + gammas[2m+2+1]
        pair <= 0 && break
        ess_denom += 2 * pair
    end
    ess_denom = max(ess_denom, gamma0 / n)
    return gamma0 * n / ess_denom
end

# ===========================================================
# R-hat (split-chain, Gelman-Rubin)
# ===========================================================
function rhat(chains_beta_d::Vector{<:AbstractVector})
    # Split each chain in half
    all_chains = vcat([
        [c[1:div(end,2)], c[div(end,2)+1:end]] for c in chains_beta_d
    ]...)
    m = length(all_chains)
    ns = [length(c) for c in all_chains]
    n  = minimum(ns)
    all_chains = [c[1:n] for c in all_chains]

    chain_means = [mean(c) for c in all_chains]
    grand_mean  = mean(chain_means)
    B = n * var(chain_means; corrected=true)
    W = mean([var(c; corrected=true) for c in all_chains])
    var_plus = (n-1)/n * W + B/n
    return sqrt(var_plus / W)
end

# ===========================================================
# Run 4 chains for one sampler
# ===========================================================
function run_sampler(key, label, sampler, init_kw, outdir)
    prop_kw = PROP_SCALES[key]
    thin    = THINNING[key]

    mkpath(outdir)
    println("\n" * "="^60)
    println("  $label — thinning=$thin, N=$N_SAMPLE, burn_in=$BURN_IN")
    println("="^60)

    chains = map(enumerate(SEEDS)) do (i, seed)
        Random.seed!(seed)
        println("  chain $i (seed=$seed) ...")
        full = sampling(sampler, N_SAMPLE;
            burn_in=BURN_IN, thinning=thin,
            pairs(prop_kw)..., pairs(init_kw)...)
        filter(kv -> kv.first ∉ ("theta", "alpha"), full)
    end
    println("  Done.")

    for (i, ch) in enumerate(chains)
        chain_data = ch
        @save joinpath(outdir, "chain_$(i).jld2") chain_data
    end
    println("  Saved chain_*.jld2 → $outdir")
    return chains
end

# ===========================================================
# Diagnostics table for beta
# ===========================================================
function print_beta_table(all_chains_per_sampler)
    println("\n" * "="^70)
    println("Beta convergence diagnostics")
    println("="^70)
    @printf("%-10s  %6s  %8s  %8s  %8s\n",
        "Model", "Beta", "ACF(1)", "ESS", "R-hat")
    println("-"^70)

    for (si, (key, label)) in enumerate(SAMPLER_CONFIG)
        chains = all_chains_per_sampler[si]
        n_beta = size(chains[1]["beta"], 2)

        worst_acf  = -Inf; worst_acf_d  = 0
        worst_ess  =  Inf; worst_ess_d  = 0

        rows = []
        for d in 1:n_beta
            chain_seqs = [ch["beta"][:, d] for ch in chains]
            # ACF(1): average over chains
            acf1 = mean([cor(s[1:end-1], s[2:end]) for s in chain_seqs])
            # ESS: mean over chains
            ess  = mean([ess_geyer(s) for s in chain_seqs])
            # R-hat
            rh   = rhat(chain_seqs)

            if acf1 > worst_acf; worst_acf = acf1; worst_acf_d = d; end
            if ess  < worst_ess; worst_ess = ess;  worst_ess_d = d; end

            push!(rows, (d, acf1, ess, rh))
        end

        for (d, acf1, ess, rh) in rows
            marker_acf = (d == worst_acf_d) ? "*" : " "
            marker_ess = (d == worst_ess_d) ? "*" : " "
            @printf("%-10s  %6s  %8.4f%s %8.1f%s %8.4f\n",
                (d==1 ? label : ""), "β[$d]",
                acf1, marker_acf,
                ess,  marker_ess,
                rh)
        end
        println("-"^70)
    end
    println("* = worst across beta dimensions for that model")
end

# ===========================================================
# Main
# ===========================================================
function main()
    outbase = "/workspaces/EFsCsn/test/produc/output_multichain_thinned2"
    mkpath(outbase)

    y, W, feature = load_produc()

    all_chains = []

    # --- ZeroDelta ---
    println("\n--- ZeroDelta (Normal) ---")
    init_zd = load_init_zerodelta()
    zd = ZeroDeltaPostSampler(y, W, feature)
    push!(all_chains, run_sampler("zerodelta", "Normal", zd, init_zd,
        joinpath(outbase, "zerodelta")))

    # --- FixedDelta ---
    println("\n--- FixedDelta (FS-CSN) ---")
    init_fd = load_init("fixeddelta")
    fd = FixedDeltaPostSampler(y, W, feature)
    push!(all_chains, run_sampler("fixeddelta", "FS-CSN", fd, init_fd,
        joinpath(outbase, "fixeddelta")))

    # --- TemporalDelta ---
    println("\n--- TemporalDelta (TL) ---")
    init_td = load_init("temporaldelta")
    td = TemporalDeltaPostSampler(y, W, feature)
    push!(all_chains, run_sampler("temporaldelta", "TL", td, init_td,
        joinpath(outbase, "temporaldelta")))

    # --- SpatialDelta ---
    println("\n--- SpatialDelta (SL) ---")
    init_sd = load_init("spatialdelta")
    sd = SpatialDeltaPostSampler(y, W, feature)
    push!(all_chains, run_sampler("spatialdelta", "SL", sd, init_sd,
        joinpath(outbase, "spatialdelta")))

    print_beta_table(all_chains)

    println("\nDone. Output: $outbase")
end

main()
