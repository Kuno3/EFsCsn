using LinearAlgebra, Distributions, Random, ProgressMeter
import ..EFsCsn

struct SpatialDeltaPostSampler
    y::Array{Float64,2}
    W::Array{Float64,2}
    feature::Array{Float64,3}
    nu2_beta::Float64
    a_sigma2::Float64
    b_sigma2::Float64
    a_tau2::Float64
    b_tau2::Float64
    T::Int
    K::Int
    dim::Int
    y_flatten::Array{Float64,1}
    feature_reshaped::Array{Float64,2}
    eigen_values_raw::Vector{Float64}
    eigen_vector::Matrix{Float64}

    function SpatialDeltaPostSampler(
        y,
        W,
        feature;
        nu2_beta=100.0,
        a_sigma2=1.0,
        b_sigma2=0.01,
        a_tau2=1.0,
        b_tau2=0.01,
        seed=1234
    )
        Random.seed!(seed)
        T = size(y, 1)
        K = size(W, 1)
        dim = size(feature, 3)
        y_flatten = y'[:]
        feature_reshaped = reshape(permutedims(feature, [2, 1, 3]), T * K, dim)
        eigen_decomp = eigen(Diagonal(sum(W, dims=2)[:]) - W)
        eigen_values_raw = eigen_decomp.values
        eigen_vector = eigen_decomp.vectors

        new(
            y,
            W,
            feature,
            nu2_beta,
            a_sigma2,
            b_sigma2,
            a_tau2,
            b_tau2,
            T,
            K,
            dim,
            y_flatten,
            feature_reshaped,
            eigen_values_raw,
            eigen_vector
        )
    end
end

function lp_theta(sampler::SpatialDeltaPostSampler, theta, alpha, rhoT, delta, tau2, rhoS)
    b = sqrt(2 / pi)
    gamma = 1 ./ sqrt.(1 .- b^2 * delta.^2)
    inv_Omega_s = (1 / sqrt(tau2)) * sampler.eigen_vector * Diagonal(sqrt.(rhoS * sampler.eigen_values_raw .+ (1-rhoS))) * sampler.eigen_vector'
    
    lp_theta = - sampler.T * (sampler.K * log(tau2) - sum(log.(rhoS * sampler.eigen_values_raw .+ (1-rhoS)))) / 2
    tilde_theta = inv_Omega_s * theta[1, :]
    lp_theta += sum(logpdf.(
        Normal.(
            gamma .* delta .* (alpha[1, :] - b * ones(sampler.K)),
            gamma .* sqrt.(1 - delta.^2)
        ),
        tilde_theta
    ))
    
    for t in 2:sampler.T
        tilde_theta = inv_Omega_s * (theta[t, :] - rhoT * theta[t-1, :])
        lp_theta += sum(logpdf.(
            Normal.(
                gamma .* delta .* (alpha[1, :] - b * ones(sampler.K)),
                gamma .* sqrt.(1 - delta.^2)
            ),
            tilde_theta
        ))
    end
    return lp_theta
end

function theta_sampler!(theta, sampler::SpatialDeltaPostSampler, alpha, beta, sigma2, rhoT, delta, tau2, rhoS)
    b = sqrt(2 / pi)
    Delta = Diagonal(delta)
    Gamma = Diagonal(1 ./ sqrt.(1 .- b^2 * delta.^2))
    Omega_s = sqrt(tau2) * sampler.eigen_vector * Diagonal(1.0 ./ sqrt.(rhoS * sampler.eigen_values_raw .+ (1-rhoS))) * sampler.eigen_vector'
    
    mean_theta_pred = zeros(sampler.T, sampler.K)
    mean_theta_filt = zeros(sampler.T, sampler.K)
    cov_theta_pred = Vector{Symmetric{Float64, Matrix{Float64}}}(undef, sampler.T)
    cov_theta_filt = Vector{Symmetric{Float64, Matrix{Float64}}}(undef, sampler.T)
    
    cov_theta_pred_1 = Symmetric(Omega_s * Gamma * (I - Delta * Delta) * Gamma * Omega_s)
    cov_theta_pred[1] = cov_theta_pred_1
    mean_theta_pred[1, :] = Omega_s * Gamma * Delta * (alpha[1, :] .- b)
    cov_theta_filt[1] = Symmetric(sigma2 * ((cov_theta_pred[1] + sigma2 * I) \ cov_theta_pred[1]))
    mean_theta_filt[1, :] = mean_theta_pred[1, :] + (1 / sigma2) * cov_theta_filt[1] * (sampler.y[1, :] - sampler.feature[1, :, :] * beta - mean_theta_pred[1, :])
    
    for t in 2:sampler.T
        cov_theta_pred[t] = Symmetric(rhoT^2 * cov_theta_filt[t - 1] +cov_theta_pred_1)
        mean_theta_pred[t, :] = rhoT * mean_theta_filt[t-1, :] + Omega_s * Gamma * Delta * (alpha[t, :] .- b)
        cov_theta_filt[t] = Symmetric(sigma2 * ((cov_theta_pred[t] + sigma2 * I) \ cov_theta_pred[t]))
        mean_theta_filt[t, :] = mean_theta_pred[t, :] + (1 / sigma2) * cov_theta_filt[t] * (sampler.y[t, :] - sampler.feature[t, :, :] * beta - mean_theta_pred[t, :])
    end
    
    theta[sampler.T, :] = rand(MvNormal(mean_theta_filt[sampler.T, :], cov_theta_filt[sampler.T]))
    for t in sampler.T-1:-1:1
        gain = rhoT * cov_theta_filt[t] / cov_theta_pred[t+1]
        mean_theta_ffbs = mean_theta_filt[t, :] + gain * (theta[t+1, :] - mean_theta_pred[t+1, :])
        cov_theta_ffbs = Symmetric(cov_theta_filt[t] - gain * cov_theta_pred[t+1] * gain')
        theta[t, :] = rand(MvNormal(mean_theta_ffbs, cov_theta_ffbs))
    end
end

function alpha_sampler!(alpha, sampler::SpatialDeltaPostSampler, theta, rhoT, delta, tau2, rhoS)
    b = sqrt(2 / pi)
    gamma = 1 ./ sqrt.(1 .- b^2 * delta.^2)
    inv_Omega_s = (1 / sqrt(tau2)) * sampler.eigen_vector * Diagonal(sqrt.(rhoS * sampler.eigen_values_raw .+ (1-rhoS))) * sampler.eigen_vector'

    tilde_theta = inv_Omega_s * theta[1, :]
    conditional_mu_alpha = delta ./ gamma .* tilde_theta .+ b * delta.^2
    alpha[1, :] = conditional_mu_alpha + rand.(Truncated.(Normal.(0, sqrt(1-delta.^2)), -conditional_mu_alpha, Inf))
    for t in 2:sampler.T
        tilde_theta = inv_Omega_s * (theta[t, :] - rhoT * theta[t-1, :])
        conditional_mu_alpha = delta ./ gamma .* tilde_theta .+ b * delta.^2
        alpha[t, :] = conditional_mu_alpha + rand.(Truncated.(Normal.(0, sqrt(1-delta.^2)), -conditional_mu_alpha, Inf))
    end
end

function beta_sampler(sampler::SpatialDeltaPostSampler, theta, sigma2)
    theta_flatten = theta'[:]
    cov_beta = inv(sampler.feature_reshaped' * sampler.feature_reshaped / sigma2 + I / sampler.nu2_beta)
    mu_beta = cov_beta * (sampler.feature_reshaped' * (sampler.y_flatten - theta_flatten)) / sigma2
    beta = rand(MvNormal(mu_beta, Symmetric(cov_beta)))
    return beta
end

function sigma2_sampler(sampler::SpatialDeltaPostSampler, theta, beta)
    theta_flatten = theta'[:]
    an = sampler.a_sigma2 + sampler.K * sampler.T / 2
    bn = sampler.b_sigma2 + sum((sampler.y_flatten - theta_flatten - sampler.feature_reshaped * beta).^2) / 2
    return rand(InverseGamma(an, bn))
end

function rhoT_sampler(sampler::SpatialDeltaPostSampler, theta, alpha, delta, tau2, rhoS)
    b = sqrt(2 / pi)
    gamma = 1 ./ sqrt.(1 .- b^2 * delta.^2)
    Delta = Diagonal(delta)
    Gamma = Diagonal(1 ./ sqrt.(1 .- b^2 * delta.^2))
    Omega_s = sqrt(tau2) * sampler.eigen_vector * Diagonal(1.0 ./ sqrt.(rhoS * sampler.eigen_values_raw .+ (1-rhoS))) * sampler.eigen_vector'
    inv_Omega_s = (1 / sqrt(tau2)) * sampler.eigen_vector * Diagonal(sqrt.(rhoS * sampler.eigen_values_raw .+ (1-rhoS))) * sampler.eigen_vector'

    prec_rhoT = 0
    mu_rhoT = 0
    for t in 2:sampler.T
        mu_theta = Omega_s * Gamma * Delta * (alpha[1, :] - b * ones(sampler.K))
        theta_scaled = Diagonal(gamma .* sqrt.(1 .- delta.^2)) \ inv_Omega_s * theta[t-1, :]
        prec_rhoT += theta_scaled' * theta_scaled
        mu_rhoT += (theta[t, :] - mu_theta)' * inv_Omega_s * (Diagonal(gamma .* sqrt.(1 .- delta.^2)) \ theta_scaled)
    end
    var_rhoT = 1 / prec_rhoT
    mu_rhoT /= prec_rhoT
    return rand(Truncated(Normal(mu_rhoT, sqrt(var_rhoT)), 0, 1))
end

function delta_sampler!(delta, sampler::SpatialDeltaPostSampler, theta, alpha, rhoT, tau2, rhoS, a_delta, b_delta, delta_prop_scale)
    b = sqrt(2 / pi)
    inv_Omega_s = (1 / sqrt(tau2)) * sampler.eigen_vector * Diagonal(sqrt.(rhoS * sampler.eigen_values_raw .+ (1-rhoS))) * sampler.eigen_vector'
    dst_prior = Beta(a_delta, b_delta)
    tilde_theta = zeros(sampler.T, sampler.K)
    tilde_theta[1, :] = inv_Omega_s * theta[1, :]
    for t in 2:sampler.T
        tilde_theta[t, :] = inv_Omega_s * (theta[t, :] - rhoT * theta[t-1, :])
    end

    for k in 1:sampler.K
        delta_curr = delta[k]
        gamma_curr = 1 / sqrt(1 - b^2 * delta_curr^2)
        dst_curr = Beta(delta_prop_scale * (0.5 * delta_curr + 0.5) + 1e-4, delta_prop_scale * (0.5 - 0.5 * delta_curr) + 1e-4)
        
        delta_prop = 2 * rand(dst_curr) - 1
        gamma_prop = 1 / sqrt(1 - b^2 * delta_prop^2)
        dst_prop = Beta(delta_prop_scale * (0.5 * delta_prop + 0.5) + 1e-4, delta_prop_scale * (0.5 - 0.5 * delta_prop) + 1e-4)
        
        lp_new = sum(logpdf.(
            Normal.(
                gamma_prop * delta_prop * (alpha[:, k] .- b),
                gamma_prop * sqrt(1-delta_prop^2)
            ),
            tilde_theta[:, k]
        ))
        lp_old = sum(logpdf.(
            Normal.(
                gamma_curr * delta_curr * (alpha[:, k] .- b),
                gamma_curr * sqrt(1-delta_curr^2)
            ),
            tilde_theta[:, k]
        ))

        log_accept_ratio = lp_new - lp_old
        log_accept_ratio += logpdf(dst_prior, 0.5 * delta_prop + 0.5) - logpdf(dst_prior, 0.5 * delta_curr + 0.5)
        log_accept_ratio -= logpdf(dst_curr, 0.5 * delta_prop + 0.5) - logpdf(dst_prop, 0.5 * delta_curr + 0.5)
        threshold = log(rand())
        delta[k] = log_accept_ratio > threshold ? delta_prop : delta_curr
    end
end

function tau2_sampler(sampler::SpatialDeltaPostSampler, theta, alpha, rhoT, delta, tau2, rhoS, tau2_prop_scale, lp_old::Union{Float64, Nothing}=nothing)
    dst_curr = Normal(log(tau2), sqrt(tau2_prop_scale))
    tau2_prop = exp(rand(dst_curr))
    dst_prop = Normal(log(tau2_prop), sqrt(tau2_prop_scale))
    dst_prior = InverseGamma(sampler.a_tau2, sampler.b_tau2)

    lp_new = lp_theta(sampler, theta, alpha, rhoT, delta, tau2_prop, rhoS)
    lp_old = isnothing(lp_old) ? lp_theta(sampler, theta, alpha, rhoT, delta, tau2, rhoS) : lp_old
    log_accept_ratio = lp_new - lp_old
    log_accept_ratio += logpdf(dst_prior, tau2_prop) - logpdf(dst_prior, tau2)
    log_accept_ratio -= logpdf(dst_curr, log(tau2_prop)) - logpdf(dst_prop, log(tau2))
    threshold = log(rand())
    return log_accept_ratio > threshold ? (tau2_prop, lp_new) : (tau2, lp_old)
end

function rhoS_sampler(sampler::SpatialDeltaPostSampler, theta, alpha, rhoT, delta, tau2, rhoS, rhoS_prop_scale, lp_old::Union{Float64, Nothing}=nothing)
    dst_curr = Beta(rhoS_prop_scale * rhoS + 1e-4, rhoS_prop_scale * (1 - rhoS) + 1e-4)
    rhoS_prop = rand(dst_curr)
    dst_prop = Beta(rhoS_prop_scale * rhoS_prop + 1e-4, rhoS_prop_scale * (1 - rhoS_prop) + 1e-4)

    lp_new = lp_theta(sampler, theta, alpha, rhoT, delta, tau2, rhoS_prop)
    lp_old = isnothing(lp_old) ? lp_theta(sampler, theta, alpha, rhoT, delta, tau2, rhoS) : lp_old
    log_accept_ratio = lp_new - lp_old
    log_accept_ratio -= logpdf(dst_curr, rhoS_prop) - logpdf(dst_prop, rhoS)
    threshold = log(rand())
    return log_accept_ratio > threshold ? (rhoS_prop, lp_new) : (rhoS, lp_old)
end

function a_delta_sampler(sampler::SpatialDeltaPostSampler, delta, a_delta, b_delta, a_delta_prop_scale)
    dst_curr = Normal(log(a_delta), sqrt(a_delta_prop_scale))
    a_delta_prop = exp(rand(dst_curr))
    dst_prop = Normal(log(a_delta_prop), sqrt(a_delta_prop_scale))
    dst_prior = InverseGamma(1, 0.01)

    lp_new = sum(logpdf.(Beta(a_delta_prop, b_delta), 0.5 * delta .+ 0.5))
    lp_old = sum(logpdf.(Beta(a_delta, b_delta), 0.5 * delta .+ 0.5))
    log_accept_ratio = lp_new - lp_old
    log_accept_ratio += logpdf(dst_prior, a_delta_prop) - logpdf(dst_prior, a_delta)
    log_accept_ratio -= logpdf(dst_curr, log(a_delta_prop)) - logpdf(dst_prop, log(a_delta))
    threshold = log(rand())
    return log_accept_ratio > threshold ? a_delta_prop : a_delta
end

function b_delta_sampler(sampler::SpatialDeltaPostSampler, delta, a_delta, b_delta, b_delta_prop_scale)
    dst_curr = Normal(log(b_delta), sqrt(b_delta_prop_scale))
    b_delta_prop = exp(rand(dst_curr))
    dst_prop = Normal(log(b_delta_prop), sqrt(b_delta_prop_scale))
    dst_prior = InverseGamma(1, 0.01)

    lp_new = sum(logpdf.(Beta(a_delta, b_delta_prop), 0.5 * delta .+ 0.5))
    lp_old = sum(logpdf.(Beta(a_delta, b_delta), 0.5 * delta .+ 0.5))
    log_accept_ratio = lp_new - lp_old
    log_accept_ratio += logpdf(dst_prior, b_delta_prop) - logpdf(dst_prior, b_delta)
    log_accept_ratio -= logpdf(dst_curr, log(b_delta_prop)) - logpdf(dst_prop, log(b_delta))
    threshold = log(rand())
    return log_accept_ratio > threshold ? b_delta_prop : b_delta
end

function log_posterior(sampler::SpatialDeltaPostSampler, theta, alpha, beta, sigma2, rhoT, delta, tau2, rhoS, a_delta, b_delta, lp_old::Union{Float64, Nothing}=nothing)
    theta_flatten = theta'[:]
    lp = isnothing(lp_old) ? lp_theta(sampler, theta, alpha, rhoT, delta, tau2, rhoS) : lp_old
    lp += sum(logpdf.(Normal.(zeros(sampler.T*sampler.K), 1), alpha[:]))
    lp += sum(logpdf.(Normal.(sampler.feature_reshaped * beta + theta_flatten, sqrt(sigma2)), sampler.y_flatten))
    lp += sum(logpdf.(Normal(0.0, sqrt(sampler.nu2_beta)), beta))
    lp += sum(logpdf.(Beta(a_delta, b_delta), 0.5 * delta .+ 0.5))
    lp += logpdf(InverseGamma(sampler.a_sigma2, sampler.b_sigma2), sigma2)
    lp += logpdf(InverseGamma(sampler.a_tau2, sampler.b_tau2), tau2)
    lp += logpdf(InverseGamma(1, 0.01), a_delta)
    lp += logpdf(InverseGamma(1, 0.01), b_delta)
    return lp
end

function sampling(
    sampler::SpatialDeltaPostSampler,
    num_sample::Int;
    burn_in::Int=0,
    thinning::Int=1,
    delta_prop_scale::Float64=0.1,
    tau2_prop_scale::Float64=0.1,
    rhoS_prop_scale::Float64=0.1,
    a_delta_prop_scale::Float64=0.1,
    b_delta_prop_scale::Float64=0.1,
    theta_init::Union{Matrix{Float64}, Nothing}=nothing,
    alpha_init::Union{Matrix{Float64}, Nothing}=nothing,
    beta_init::Union{Vector{Float64}, Nothing}=nothing,
    sigma2_init::Union{Float64, Nothing}=nothing,
    rhoT_init::Union{Float64, Nothing}=nothing,
    delta_init::Union{Vector{Float64}, Nothing}=nothing,
    tau2_init::Union{Float64, Nothing}=nothing,
    rhoS_init::Union{Float64, Nothing}=nothing,
    a_delta_init::Union{Float64, Nothing}=nothing,
    b_delta_init::Union{Float64, Nothing}=nothing
)
    delta_prop_scale = (1 - delta_prop_scale^2) / delta_prop_scale^2
    rhoS_prop_scale = (1 - rhoS_prop_scale^2) / rhoS_prop_scale^2
    
    theta = isnothing(theta_init) ? zeros(sampler.T, sampler.K) : theta_init
    alpha = isnothing(alpha_init) ? zeros(sampler.T, sampler.K) : alpha_init
    beta = isnothing(beta_init) ? zeros(sampler.dim) : beta_init
    sigma2 = isnothing(sigma2_init) ? 1.0 : sigma2_init
    rhoT = isnothing(rhoT_init) ? 0.5 : rhoT_init
    delta = isnothing(delta_init) ? zeros(sampler.K) : delta_init
    tau2 = isnothing(tau2_init) ? 1.0 : tau2_init
    rhoS = isnothing(rhoS_init) ? 0.5 : rhoS_init
    a_delta = isnothing(a_delta_init) ? 1.0 : a_delta_init
    b_delta = isnothing(b_delta_init) ? 1.0 : b_delta_init
    lp = -Inf

    alpha_samples = zeros(Float64, (num_sample, sampler.T, sampler.K))
    theta_samples = zeros(Float64, (num_sample, sampler.T, sampler.K))
    beta_samples = zeros(Float64, (num_sample, sampler.dim))
    sigma2_samples = zeros(Float64, num_sample)
    rhoT_samples = zeros(Float64, num_sample)
    delta_samples = zeros(Float64, (num_sample, sampler.K))
    tau2_samples = zeros(Float64, num_sample)
    rhoS_samples = zeros(Float64, num_sample)
    a_delta_samples = zeros(Float64, num_sample)
    b_delta_samples = zeros(Float64, num_sample)
    lp_list = zeros(Float64, num_sample)

    @showprogress for i in 1:(burn_in + num_sample)
        for _ in 1:thinning
            alpha_sampler!(alpha, sampler, theta, rhoT, delta, tau2, rhoS)
            theta_sampler!(theta, sampler, alpha, beta, sigma2, rhoT, delta, tau2, rhoS)
            beta = beta_sampler(sampler, theta, sigma2)
            sigma2 = sigma2_sampler(sampler, theta, beta)
            rhoT = rhoT_sampler(sampler, theta, alpha, delta, tau2, rhoS)
            delta_sampler!(delta, sampler, theta, alpha, rhoT, tau2, rhoS, a_delta, b_delta, delta_prop_scale)
            tau2, lp = tau2_sampler(sampler, theta, alpha, rhoT, delta, tau2, rhoS, tau2_prop_scale)
            rhoS, lp = rhoS_sampler(sampler, theta, alpha, rhoT, delta, tau2, rhoS, rhoS_prop_scale, lp)
            a_delta = a_delta_sampler(sampler, delta, a_delta, b_delta, a_delta_prop_scale)
            b_delta = b_delta_sampler(sampler, delta, a_delta, b_delta, b_delta_prop_scale)
        end

        if i > burn_in
            alpha_samples[i-burn_in, :, :] = alpha
            theta_samples[i-burn_in, :, :] = theta
            beta_samples[i-burn_in, :] = beta
            sigma2_samples[i-burn_in] = sigma2
            rhoT_samples[i-burn_in] = rhoT
            delta_samples[i-burn_in, :] = delta
            tau2_samples[i-burn_in] = tau2
            rhoS_samples[i-burn_in] = rhoS
            a_delta_samples[i-burn_in] = a_delta
            b_delta_samples[i-burn_in] = b_delta
            lp_list[i-burn_in] = log_posterior(sampler, theta, alpha, beta, sigma2, rhoT, delta, tau2, rhoS, a_delta, b_delta, lp)
        end
    end

    return Dict(
        "alpha" => alpha_samples,
        "theta" => theta_samples,
        "beta" => beta_samples,
        "sigma2" => sigma2_samples,
        "rhoT" => rhoT_samples,
        "delta" => delta_samples,
        "tau2" => tau2_samples,
        "rhoS" => rhoS_samples,
        "a_delta" => a_delta_samples,
        "b_delta" => b_delta_samples,
        "lp" => lp_list
    )
end