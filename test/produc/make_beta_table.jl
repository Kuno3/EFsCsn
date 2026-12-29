using Pkg; Pkg.activate("/workspaces/EFsCsn")
using JLD2, Statistics, Printf

# ---- 関数 ----
function acf1(x)
    n = length(x); μ = mean(x); σ² = var(x)
    σ² < 1e-10 && return 0.0
    sum((x[1:n-1] .- μ) .* (x[2:n] .- μ)) / ((n-1) * σ²)
end

function ess_geyer(x)
    N = length(x); σ² = var(x)
    σ² < 1e-10 && return Float64(N)
    t_max = min(N-1, 500)
    rho = [1.0 - sum((x[n]-x[n-t])^2 for n in t+1:N) / ((N-t)*2σ²) for t in 1:t_max]
    s = 0.0; prev = Inf
    for k in 1:(t_max÷2)
        i1, i2 = 2k-1, 2k; i2 > t_max && break
        pair = min(rho[i1]+rho[i2], prev); pair ≤ 0 && break
        s += pair; prev = pair
    end
    N / (1.0 + 2s)
end

function split_rhat(x)
    N = length(x); half = N ÷ 2
    c1 = x[1:half]; c2 = x[half+1:2*half]; n = half
    W = (var(c1) + var(c2)) / 2
    W < 1e-10 && return 1.0
    cm = [mean(c1), mean(c2)]
    B = n * sum((m - mean(cm))^2 for m in cm)
    sqrt(((n-1)/n * W + B/n) / W)
end

# ---- データ ----
produc_out = "/workspaces/EFsCsn/test/produc/output"
samplers = [
    ("Normal",   "zerodeltapostsampler"),
    ("FS-CSN",   "fixeddeltapostsampler"),
    ("TL",       "temporaldeltapostsampler"),
    ("SL",       "spatialdeltapostsampler"),
]

PARAM_NAMES = ["\\beta_{\\mathrm{KP}}", "\\beta_{\\mathrm{KH}}",
               "\\beta_{\\mathrm{KW}}", "\\beta_{\\mathrm{KO}}",
               "\\beta_{\\mathrm{L}}",  "\\beta_{\\mathrm{Unemp}}"]
beta_dims = 2:7   # intercept除く

# 結果格納: [sampler][dim] = (acf1, ess, rhat)
results = Dict{String, Vector{Tuple{Float64,Float64,Float64}}}()
for (label, folder) in samplers
    path = joinpath(produc_out, folder, "samples.jld2")
    isfile(path) || error("Not found: $path")
    beta = JLD2.load(path)["lagged_results"]["beta"]
    results[label] = map(beta_dims) do d
        x = beta[:, d]
        (acf1(x), ess_geyer(x), split_rhat(x))
    end
end

# ---- LaTeX 出力 ----
println(raw"""
\begin{table}[htbp]
\centering
\caption{Lag-1 autocorrelation, ESS, and split-$\hat{R}$ for $\boldsymbol{\beta}$ (intercept excluded)}
\label{tab:beta_diagnostics}
\small
\begin{tabular}{l|rrr|rrr|rrr|rrr}
\hline\hline
 & \multicolumn{3}{c|}{Normal} & \multicolumn{3}{c|}{FS-CSN} & \multicolumn{3}{c|}{TL} & \multicolumn{3}{c}{SL} \\
Parameter & ACF(1) & ESS & $\hat{R}$ & ACF(1) & ESS & $\hat{R}$ & ACF(1) & ESS & $\hat{R}$ & ACF(1) & ESS & $\hat{R}$ \\
\hline""")

for (i, pname) in enumerate(PARAM_NAMES)
    row = "\$" * pname * "\$"
    for (label, _) in samplers
        a, e, r = results[label][i]
        row *= @sprintf(" & %.3f & %.0f & %.4f", a, e, r)
    end
    row *= " \\\\"
    println(row)
end

println(raw"""\hline\hline
\end{tabular}
\end{table}""")
