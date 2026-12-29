using Pkg; Pkg.activate(joinpath(@__DIR__, ".."))
using Distributions, LinearAlgebra, Statistics, Random, JLD2, CSV, DataFrames, YAML
using EFsCsn
include(joinpath(@__DIR__, "functions_for_test.jl"))
include(joinpath(@__DIR__, "..", "src", "utils.jl"))

Random.seed!(42)

# Phase 1: skewness computation
T=50; K=25; tau2=1.0; rhoT=0.5; rhoS=0.5
W = Float64.(generate_grid_adjacency(5))
Q = Symmetric(rhoS*(Diagonal(vec(sum(W,dims=2)))-W)+(1-rhoS)*I(K))
Omega = tau2*inv(Q); Omega_s = sqrt(Symmetric(Omega))
D = Symmetric(create_D(T,rhoT)); invD = inv(D)
invD_c = Matrix(cholesky(Symmetric(invD)).L)
b = sqrt(2/pi); sigma_ii = diag(invD)*diag(Omega)'
lv = rand(Normal(1.0,1.0),T)
dv = clamp.(lv ./ sqrt.(1 .+ lv.^2), -0.9999, 0.9999)
gv = 1 ./ sqrt.(1 .- b^2 .* dv.^2)
A2 = repeat(reshape(gv.*dv, T, 1), 1, K)
num3 = (invD_c.^3) * ((A2.^3)*(Omega_s.^3))
s = mean(b*(2b^2-1).*num3./sigma_ii.^1.5)
println("Phase1 skewness smoke test: $(round(s,digits=4)) [OK]")

# Phase 2: load sim data & construct sampler
obs = joinpath(@__DIR__, "temporaldeltasimulator", "output", "1", "observations")
W2 = Float64.(Matrix(DataFrame(CSV.File(joinpath(obs,"W.csv"), header=false))))
y2 = Float64.(Matrix(DataFrame(CSV.File(joinpath(obs,"y.csv"), header=false))))
ff = Matrix(DataFrame(CSV.File(joinpath(obs,"feature.csv"), header=false)))
T2=size(y2,1); K2=size(W2,1); dim2=size(ff,2)
feat2 = permutedims(reshape(ff, K2, T2, dim2), [2,1,3])
sampler = TemporalDeltaPostSampler(y2, W2, feat2)
println("Phase2 sampler construction: [OK]")

# Phase 3: load produc reference samples
ref = JLD2.load(joinpath(@__DIR__, "produc", "output", "temporaldeltapostsampler", "samples.jld2"))["lagged_results"]
println("Phase3 produc ref delta shape: $(size(ref["delta"])) [OK]")

# Check EFsCsn internal functions accessible
@assert isdefined(EFsCsn, :alpha_sampler!)
@assert isdefined(EFsCsn, :delta_sampler!)
println("EFsCsn internal functions: [OK]")
println("All smoke tests passed.")
