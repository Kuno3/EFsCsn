# Work in progress: not functional yet and not loaded by EFsCsn.jl.
using Random, Distributions, LinearAlgebra

struct FixedDeltaSkewTSimulator
    T::Int
    W::Array{Float64,2}
    K::Int
    feature::Array{Float64,3}
    dim::Int
    beta::Array{Float64,1}
    sigma2::Float64
    rhoT::Float64
    delta1::Float64
    delta2::Float64
    tau2::Float64
    rhoS::Float64
    theta_init::Array{Float64,1}
    theta::Array{Float64,2}
    y::Array{Float64,2}
    alpha1::Array{Float64,2}
    alpha2::Array{Float64,2}

    function FixedDeltaSkewTSimulator(
        T,
        W,
        feature;
        beta=nothing,
        sigma2=nothing,
        rhoT=nothing,
        delta1=nothing,
        delta2=nothing,
        tau2=nothing,
        rhoS=nothing,
        seed=1234,
        theta_init=nothing
    )
        Random.seed!(seed)
        K = size(W, 1)
        dim = size(feature, 3)
        beta = isnothing(beta) ? randn(dim) : beta
        sigma2 = isnothing(sigma2) ? rand(InverseGamma(1, 0.01)) : sigma2
        rhoT = isnothing(rhoT) ? rand() : rhoT
        delta1 = isnothing(delta1) ? randn(0, 1) : delta1
        delta2 = isnothing(delta2) ? 2 + rand(InverseGamma(1, 0.01)) : delta2
        tau2 = isnothing(tau2) ? rand(InverseGamma(1, 0.01)) : tau2
        rhoS = isnothing(rhoS) ? rand() : rhoS
        theta_init = isnothing(theta_init) ? zeros(K) : theta_init
        new(T, W, K, feature, dim, beta, sigma2, rhoT, delta1, delta2, tau2, rhoS, theta_init, zeros(T, K), zeros(T, K), zeros(T, K), zeros(T, K))
    end
end

function simulate(simulator::FixedDeltaSkewTSimulator)
    b = sqrt(2 / pi)
    Omega_s = sqrt(simulator.tau2) * inv(I - simulator.rhoS * simulator.W)
    gamma = 1 / sqrt(1 - b^2 * simulator.delta^2)

    simulator.alpha1[1, :] = abs.(rand(Normal(0, 1), simulator.K))
    simulator.alpha2[1, :] = rand(Gamma(delta2 / 2, 2.0 / delta2), simulator.K)
    coef = sqrt(pi * (delta2 - 2) / delta2 / (pi + (pi - 2) * delta2^2)) .* sqrt.(alpha2[1, :])
    simulator.theta[1, :] = simulator.rhoT * simulator.theta_init + Omega_s * (coef .* (
        delta1 .* (simulator.alpha1[1, :] .- sqrt(2 / pi)) .+ randn(simulator.K)
    ))
    simulator.y[1, :] = simulator.feature[1, :, :] * simulator.beta + simulator.theta[1, :] + sqrt(simulator.sigma2) * randn(simulator.K)

    for t in 2:simulator.T
        simulator.alpha1[t, :] = abs.(rand(Normal(0, 1), simulator.K))
        simulator.alpha2[t, :] = rand(Gamma(delta2 / 2, 2.0 / delta2), simulator.K)
        coef = sqrt(pi * (delta2 - 2) / delta2 / (pi + (pi - 2) * delta2^2)) .* sqrt.(alpha2[t, :])
        simulator.theta[t, :] = simulator.rhoT * simulator.theta_init + Omega_s * (coef .* (
            delta1 .* (simulator.alpha1[t, :] .- sqrt(2 / pi)) .+ randn(simulator.K)
        ))
        simulator.y[t, :] = simulator.feature[t, :, :] * simulator.beta + simulator.theta[t, :] + sqrt(simulator.sigma2) * randn(simulator.K)
    end
end