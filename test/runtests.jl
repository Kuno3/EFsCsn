# Fast package tests, run by Pkg.test(). The other scripts in this folder are the experiments of the paper.
using Test, EFsCsn, Distributions, LinearAlgebra, Random, Statistics

include("functions_for_moments.jl")

module ExperimentHelpers
    using JLD2
    include("functions_for_test.jl")
end

BLAS.set_num_threads(1)  # the matrices are tiny

const T, K, P = 10, 9, 2

function grid_adjacency(n)
    W = zeros(n^2, n^2)
    for r in 1:n, c in 1:n, (dr, dc) in ((0, 1), (1, 0))
        if r + dr <= n && c + dc <= n
            i, j = (r - 1) * n + c, (r + dr - 1) * n + c + dc
            W[i, j] = W[j, i] = 1
        end
    end
    return W
end

const W_CAR = grid_adjacency(3)
const W_SEM = W_CAR ./ sum(W_CAR, dims=2)
const FEATURE = randn(MersenneTwister(1), T, K, P)
const DELTAS = Dict("Zero" => nothing, "Fixed" => 0.7, "Temporal" => collect(range(0.1, 0.8, T)), "Spatial" => collect(range(-0.4, 0.8, K)))
const MODELS = [(name, spatial) for name in ("Zero", "Fixed", "Temporal", "Spatial") for spatial in ("", "Sem")]

model_type(name, spatial, kind) = getfield(EFsCsn, Symbol(name, "Delta", spatial, kind))
weights(spatial) = spatial == "" ? W_CAR : W_SEM

function make_simulator(name, spatial; kwargs...)
    delta = name == "Zero" ? (;) : (; delta=DELTAS[name])
    return model_type(name, spatial, "Simulator")(
        T, weights(spatial), FEATURE; beta=[1.0, 0.5], sigma2=0.01, rhoT=0.5, tau2=1.0, rhoS=0.5, delta..., kwargs...
    )
end

@testset "EFsCsn" begin
    @testset "$name$spatial: simulate and sample" for (name, spatial) in MODELS
        simulator = simulate(make_simulator(name, spatial))
        @test size(simulator.y) == (T, K)
        @test all(isfinite, simulator.y) && !all(iszero, simulator.y)
        @test simulate(make_simulator(name, spatial)).y == simulator.y

        run_chain(; kwargs...) = sampling(
            model_type(name, spatial, "PostSampler")(simulator.y, weights(spatial), FEATURE), 15; progress=false, kwargs...
        )
        samples = run_chain(burn_in=6, thinning=2)
        @test size(samples["theta"]) == (15, T, K)
        @test size(samples["beta"]) == (15, P)
        @test all(v -> all(isfinite, v), values(samples))
        @test all(>(0), samples["sigma2"]) && all(>(0), samples["tau2"])
        @test all(x -> 0 <= x <= 1, samples["rhoT"]) && all(x -> 0 <= x <= 1, samples["rhoS"])
        if name == "Zero"
            @test !haskey(samples, "delta")
        else
            @test size(samples["delta"]) == Dict("Fixed" => (15,), "Temporal" => (15, T), "Spatial" => (15, K))[name]
            @test all(x -> abs(x) < 1, samples["delta"])
            @test all(>=(0), samples["alpha"])
        end

        # same seed, same chain; burn-in is counted in unthinned sweeps
        @test run_chain(burn_in=6, thinning=2) == samples
        @test run_chain(thinning=1)["beta"][7:end, :] == run_chain(burn_in=6, thinning=1)["beta"][1:9, :]

        # starting values are copied
        theta_init = zeros(T, K)
        run_chain(; theta_init)
        @test all(iszero, theta_init)
    end

    # rhoT is Gibbs-sampled, so its draws must match the conditional density given by lp_theta
    @testset "$name$spatial: rhoT full conditional" for (name, spatial) in MODELS
        Random.seed!(3)
        theta = 0.4 * cumsum(randn(T, K), dims=1)
        alpha = abs.(randn(T, K))
        sampler = model_type(name, spatial, "PostSampler")(randn(T, K), weights(spatial), FEATURE)
        latent = name == "Zero" ? () : (alpha,)
        delta = name == "Zero" ? () : (DELTAS[name],)
        lp(r) = EFsCsn.lp_theta(sampler, theta, latent..., r, delta..., 1.0, 0.6)
        a = 2 * (lp(0.0) - 2 * lp(0.5) + lp(1.0))   # lp is quadratic in rhoT
        target = truncated(Normal(-(lp(1.0) - lp(0.0) - a) / (2a), 1 / sqrt(-2a)), 0, 1)
        draws = [EFsCsn.rhoT_sampler(sampler, theta, latent..., delta..., 1.0, 0.6) for _ in 1:5_000]
        @test abs(mean(draws) - mean(target)) < 5 * std(target) / sqrt(length(draws))
    end

    # tau2 is Gibbs-sampled only in the ZeroDelta models
    @testset "Zero$spatial: tau2 full conditional" for spatial in ("", "Sem")
        Random.seed!(4)
        theta = randn(T, K)
        W, rhoT, rhoS = weights(spatial), 0.4, 0.6
        sampler = model_type("Zero", spatial, "PostSampler")(randn(T, K), W, FEATURE)
        Q = spatial == "" ? rhoS * (Diagonal(vec(sum(W, dims=2))) - W) + (1 - rhoS) * I : (I - rhoS * W)' * (I - rhoS * W)
        v = vec(theta')
        target = InverseGamma(1 + T * K / 2, 0.01 + v' * kron(EFsCsn.create_D(T, rhoT), Q) * v / 2)
        draws = [EFsCsn.tau2_sampler(sampler, theta, rhoT, rhoS) for _ in 1:5_000]
        @test abs(mean(draws) - mean(target)) < 5 * std(target) / sqrt(length(draws))
    end

    @testset "theoretical moments" begin
        tau2, rhoT, rhoS, b = 1.3, 0.4, 0.6, sqrt(2 / pi)
        Omega = tau2 * inv(Symmetric(rhoS * (Diagonal(vec(sum(W_CAR, dims=2))) - W_CAR) + (1 - rhoS) * I))
        invD = inv(Symmetric(create_D(T, rhoT)))
        root = kron(cholesky(Symmetric(invD)).L, sqrt(Symmetric(Omega)))
        variance = diag(kron(invD, Omega))
        for (type, delta) in (("fixed", fill(0.7, T, K)), ("temporal", repeat(DELTAS["Temporal"], 1, K)), ("spatial", repeat(DELTAS["Spatial"]', T, 1)))
            a = vec((delta ./ sqrt.(1 .- b^2 .* delta .^ 2))')
            skew, kurt = compute_all_moments(type, W_CAR, T, K, tau2, rhoT, rhoS, DELTAS[uppercasefirst(type)])
            @test vec(skew') ≈ b * (2b^2 - 1) * (root .^ 3 * a .^ 3) ./ variance .^ 1.5
            @test vec(kurt') ≈ 2b^2 * (2 - 3b^2) * (root .^ 4 * a .^ 4) ./ variance .^ 2
        end
        @test all(iszero, compute_all_moments("zero", W_CAR, T, K, tau2, rhoT, rhoS, 0.0)[1])
    end

    @testset "autocorrelation thinning" begin
        draws = Dict{String, Array{Float64}}("a" => collect(1.0:10), "b" => repeat(1.0:10, 1, 2), "c" => repeat(1.0:10, 1, 2, 2))
        thinned = ExperimentHelpers.lagged_dict_arrays(draws, 3, 3)
        @test thinned["a"] == [1, 4, 7]
        @test thinned["b"][:, 1] == [1, 4, 7]
        @test thinned["c"][:, 1, 1] == [1, 4, 7]
    end

    @testset "input validation" begin
        y = randn(T, K)
        @test_throws ArgumentError FixedDeltaPostSampler(y, W_SEM, FEATURE)       # asymmetric W in a CAR model
        @test_throws ArgumentError FixedDeltaSemPostSampler(y, W_CAR, FEATURE)    # W not row-standardized
        @test_throws ArgumentError FixedDeltaPostSampler(y, W_CAR + I, FEATURE)
        @test_throws DimensionMismatch FixedDeltaPostSampler(y', W_CAR, FEATURE)
        @test_throws DimensionMismatch FixedDeltaPostSampler(y, W_CAR, FEATURE[1:end-1, :, :])
        @test_throws ArgumentError FixedDeltaPostSampler(fill(NaN, T, K), W_CAR, FEATURE)
        @test_throws ArgumentError make_simulator("Fixed", ""; delta=1.0)
        @test_throws DimensionMismatch make_simulator("Temporal", ""; delta=fill(0.1, T + 1))
        sampler = FixedDeltaPostSampler(y, W_CAR, FEATURE)
        @test_throws ArgumentError sampling(sampler, 0)
        @test_throws ArgumentError sampling(sampler, 5; thinning=0)
        @test_throws ArgumentError sampling(sampler, 5; rhoS_prop_scale=1)
        @test_throws ArgumentError sampling(sampler, 5; delta_prop_scale=0)
    end
end
