using Pkg; Pkg.activate(joinpath(@__DIR__, "..", ".."))
using JLD2, Statistics, LinearAlgebra, Printf

const OUTBASE = joinpath(@__DIR__, "output_multichain_thinned2")

const SAMPLER_CONFIG = [
    ("zerodelta",     "Normal"),
    ("fixeddelta",    "FS-CSN"),
    ("temporaldelta", "TL"),
    ("spatialdelta",  "SL"),
]

const N_CHAINS = 4

function load_chains(key)
    dir = joinpath(OUTBASE, key)
    map(1:N_CHAINS) do i
        JLD2.load(joinpath(dir, "chain_$(i).jld2"))["chain_data"]
    end
end

function ess_geyer(x::AbstractVector)
    n = length(x)
    x = x .- mean(x)

    max_lag = min(n - 1, 500)
    # gamma[k+1] = autocovariance at lag k
    gamma = [dot(x[1:n-k], x[k+1:n]) / n for k in 0:max_lag]
    gamma[1] < 1e-15 && return float(n)

    # Geyer initial monotone sequence:
    # tau * gamma0 = -gamma0 + 2 * sum_m Gamma_m,  Gamma_m = gamma_{2m} + gamma_{2m+1}
    tau_g0 = -gamma[1]
    for m in 0:(div(max_lag, 2) - 1)
        Gm = gamma[2m+1] + gamma[2m+2]   # gamma_{2m} + gamma_{2m+1}
        Gm <= 0 && break
        tau_g0 += 2 * Gm
    end
    tau_g0 = max(tau_g0, gamma[1])   # ensures ESS <= N
    return gamma[1] * n / tau_g0
end

function rhat(chain_seqs::Vector{<:AbstractVector})
    all_chains = vcat([
        [c[1:div(end,2)], c[div(end,2)+1:end]] for c in chain_seqs
    ]...)
    m = length(all_chains)
    n = minimum(length.(all_chains))
    all_chains = [c[1:n] for c in all_chains]

    chain_means = mean.(all_chains)
    grand_mean  = mean(chain_means)
    B = n * var(chain_means; corrected=true)
    W = mean(var.(all_chains; corrected=true))
    var_plus = (n-1)/n * W + B/n
    return sqrt(var_plus / W)
end

function print_beta_table()
    println("\n" * "="^70)
    println("Beta convergence diagnostics")
    println("="^70)
    @printf("%-10s  %6s  %8s  %8s  %8s\n", "Model", "Beta", "ACF(1)", "ESS", "R-hat")
    println("-"^70)

    for (key, label) in SAMPLER_CONFIG
        chains = load_chains(key)
        n_beta = size(chains[1]["beta"], 2)

        worst_acf_d = 0; worst_acf = -Inf
        worst_ess_d = 0; worst_ess =  Inf

        rows = Tuple{Int,Float64,Float64,Float64}[]
        for d in 1:n_beta
            seqs  = [ch["beta"][:, d] for ch in chains]
            acf1  = mean([cor(s[1:end-1], s[2:end]) for s in seqs])
            ess   = mean([ess_geyer(s) for s in seqs])
            rh    = rhat(seqs)
            push!(rows, (d, acf1, ess, rh))
            if acf1 > worst_acf; worst_acf = acf1; worst_acf_d = d; end
            if ess  < worst_ess; worst_ess = ess;  worst_ess_d = d; end
        end

        for (d, acf1, ess, rh) in rows
            marker = (d == worst_acf_d || d == worst_ess_d) ? "*" : " "
            @printf("%-10s  %6s  %8.4f  %8.1f  %8.4f%s\n",
                (d==1 ? label : ""), "β[$d]", acf1, ess, rh, marker)
        end
        println("-"^70)
    end
    println("* = worst ACF(1) or ESS dimension")
end

print_beta_table()
