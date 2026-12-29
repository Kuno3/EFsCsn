using Pkg; Pkg.activate(joinpath(@__DIR__, "..", ".."))
ENV["GKSwstype"] = "100"
using JLD2, Plots, LaTeXStrings, Statistics
gr()

# ===========================================================
# 設定
# ===========================================================
const OUTBASE   = joinpath(@__DIR__, "output_multichain_from_samples")
const OUTFILE_PDF = joinpath(OUTBASE, "trace_beta_combined.pdf")
const OUTFILE_EPS = joinpath(OUTBASE, "trace_beta_combined.eps")
const OUTFILE_PNG = joinpath(OUTBASE, "trace_beta_combined.png")

const SAMPLERS  = [
    ("zerodelta",      "Normal"),
    ("fixeddelta",     "FS-CSN"),
    ("temporaldelta",  "TL"),
    ("spatialdelta",   "SL"),
]
const N_CHAINS  = 4
const BETA_LABELS = [
    L"\beta_{\mathrm{intercept}}",
    L"\beta_{\mathrm{KP}}",
    L"\beta_{\mathrm{KH}}",
    L"\beta_{\mathrm{KW}}",
    L"\beta_{\mathrm{KO}}",
    L"\beta_{\mathrm{L}}",
    L"\beta_{\mathrm{Unemp}}",
]
const CHAIN_COLORS = [:steelblue, :crimson, :forestgreen, :darkorange]

const PLOT_EVERY = 1   # 全サンプル描画

# ===========================================================
# チェーン読み込み
# ===========================================================
function load_chains(sampler_dir)
    map(1:N_CHAINS) do i
        JLD2.load(joinpath(OUTBASE, sampler_dir, "chain_$(i).jld2"))["chain_data"]
    end
end

# ===========================================================
# y軸範囲: 全モデル・全チェーン共通 (beta次元ごと)
# ===========================================================
function compute_ylims(all_chains, d)
    vals = vcat([ch["beta"][1:PLOT_EVERY:end, d] for chains in all_chains for ch in chains]...)
    lo, hi = minimum(vals), maximum(vals)
    pad = 0.08 * (hi - lo + 1e-8)
    return (lo - pad, hi + pad)
end

# ===========================================================
# メイン
# ===========================================================
function main()
    all_chains = [load_chains(dir) for (dir, _) in SAMPLERS]
    n_beta     = length(BETA_LABELS)
    n_models   = length(SAMPLERS)

    # β次元ごとに全モデル共通 ylims
    ylims_per_d = [compute_ylims(all_chains, d) for d in 1:n_beta]

    # x軸: 間引き後のインデックス
    x_idx = 1:PLOT_EVERY:100_000

    plts = Plots.Plot[]

    for d in 1:n_beta
        for (si, (_, label)) in enumerate(SAMPLERS)
            chains = all_chains[si]

            # 枠設定
            show_ylabel  = (si == 1)
            show_title   = (d  == 1)
            show_xticks  = (d  == n_beta)

            p = plot(;
                title         = show_title ? label : "",
                titlefontsize = 10,
                titlelocation = :center,
                ylabel        = show_ylabel ? BETA_LABELS[d] : "",
                ylabelfontsize = 10,
                yguidefontrotation = -90,
                ylims         = ylims_per_d[d],
                xlims         = (1, length(x_idx)),
                xticks        = show_xticks ? (1:25000:100001, ["0", "25k", "50k", "75k", "100k"]) : false,
                yticks        = show_ylabel,
                tickfontsize  = 7,
                legend        = false,
                grid          = false,
                framestyle    = :box,
                left_margin   = show_ylabel  ? 14Plots.mm : 0Plots.mm,
                right_margin  = (si == n_models) ? 2Plots.mm : 0Plots.mm,
                top_margin    = show_title   ? 5Plots.mm : 0Plots.mm,
                bottom_margin = show_xticks  ? 7Plots.mm : 0Plots.mm,
            )

            for (ci, ch) in enumerate(chains)
                plot!(p, x_idx, ch["beta"][x_idx, d];
                      color     = CHAIN_COLORS[ci],
                      alpha     = 0.7,
                      linewidth = 0.5)
            end

            push!(plts, p)
        end
    end

    fig = plot(plts...;
        layout = (n_beta, n_models),
        size   = (n_models * 220, n_beta * 110),
        dpi    = 300,
    )

    savefig(fig, OUTFILE_PNG)
    println("Saved: $OUTFILE_PNG")

    savefig(fig, OUTFILE_PDF)
    println("Saved: $OUTFILE_PDF")

    # PDF → EPS 変換 (Ghostscript)
    run(`pdf2ps $OUTFILE_PDF $OUTFILE_EPS`)
    println("Saved: $OUTFILE_EPS")
end

main()
