using Pkg; Pkg.activate(".")
ENV["GKSwstype"] = "100"
using Random, Statistics, LinearAlgebra, JLD2, YAML, CSV, DataFrames, Printf
using EFsCsn

include("/workspaces/EFsCsn/test/functions_for_test.jl")

const OUTBASE   = "/workspaces/EFsCsn/test/produc/output_multichain_thinned2"
const N_CHAINS  = 4
const N_SAMPLE  = 1000
const BURN_IN   = 10_000
const SEEDS     = [100, 200, 300, 400]
const THINNING_TL = 2000

function load_produc()
    folder = "/workspaces/EFsCsn/test/produc"
    setting = YAML.load_file(joinpath(folder, "setting.yaml"))
    W = Matrix(DataFrame(CSV.File(joinpath(folder, "data/W.csv"), header=false)))
    T = setting["T"]; T_future = setting["T_future"]; dim = setting["feature_dim"]
    y = Matrix(DataFrame(CSV.File(joinpath(folder, "data/y.csv"), header=false)))[1:T, :]
    feature = permutedims(
        reshape(Matrix(DataFrame(CSV.File(
            joinpath(folder, "data/feature.csv"), header=false))), size(W,1), T+T_future, dim),
        [2, 1, 3])[1:T, :, :]
    return y, W, feature
end

function load_init_td()
    ref = JLD2.load("/workspaces/EFsCsn/test/produc/output/temporaldeltapostsampler/samples.jld2")["lagged_results"]
    return (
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
end

function ess_geyer(x::AbstractVector)
    n = length(x)
    x = x .- mean(x)
    max_lag = min(n - 1, 500)
    gamma = [dot(x[1:n-k], x[k+1:n]) / n for k in 0:max_lag]
    gamma[1] < 1e-15 && return float(n)
    tau_g0 = -gamma[1]
    for m in 0:(div(max_lag, 2) - 1)
        Gm = gamma[2m+1] + gamma[2m+2]
        Gm <= 0 && break
        tau_g0 += 2 * Gm
    end
    tau_g0 = max(tau_g0, gamma[1])
    return gamma[1] * n / tau_g0
end

function rhat(chain_seqs::Vector{<:AbstractVector})
    all_chains = vcat([[c[1:div(end,2)], c[div(end,2)+1:end]] for c in chain_seqs]...)
    n = minimum(length.(all_chains))
    all_chains = [c[1:n] for c in all_chains]
    B = n * var(mean.(all_chains); corrected=true)
    W = mean(var.(all_chains; corrected=true))
    return sqrt(((n-1)/n * W + B/n) / W)
end

function main()
    outdir = joinpath(OUTBASE, "temporaldelta")
    y, W, feature = load_produc()
    init_kw = load_init_td()
    td = TemporalDeltaPostSampler(y, W, feature)

    println("="^60)
    println("  TL — thinning=$THINNING_TL, N=$N_SAMPLE, burn_in=$BURN_IN")
    println("="^60)

    chains = map(enumerate(SEEDS)) do (i, seed)
        Random.seed!(seed)
        println("  chain $i (seed=$seed) ...")
        full = sampling(td, N_SAMPLE;
            burn_in=BURN_IN, thinning=THINNING_TL,
            delta_prop_scale=0.9995, tau2_prop_scale=1e-8, rhoS_prop_scale=0.0593,
            pairs(init_kw)...)
        filter(kv -> kv.first ∉ ("theta", "alpha"), full)
    end
    println("  Done.")

    for (i, ch) in enumerate(chains)
        chain_data = ch
        @save joinpath(outdir, "chain_$(i).jld2") chain_data
    end
    println("  Saved chain_*.jld2 → $outdir")

    # Diagnostics
    n_beta = size(chains[1]["beta"], 2)
    println("\nTL beta diagnostics (thinning=$THINNING_TL):")
    println("-"^50)
    @printf("  %6s  %8s  %8s  %8s\n", "Beta", "ACF(1)", "ESS", "R-hat")
    for d in 1:n_beta
        seqs = [ch["beta"][:, d] for ch in chains]
        acf1 = mean([cor(s[1:end-1], s[2:end]) for s in seqs])
        ess  = mean([ess_geyer(s) for s in seqs])
        rh   = rhat(seqs)
        @printf("  %6s  %8.4f  %8.1f  %8.4f\n", "β[$d]", acf1, ess, rh)
    end
end

main()
