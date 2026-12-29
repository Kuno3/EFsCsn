"""
    ZeroDeltaSemPostSampler(y, W, feature; nu2_beta=100.0, a_sigma2=1.0, b_sigma2=0.01, a_tau2=1.0, b_tau2=0.01, seed=1234)

Posterior sampler for the model with no skewness and simultaneous (SEM) spatial errors.
Pass it to [`sampling`](@ref) to draw from the posterior.

# Arguments
- `y`: T×K matrix of responses, without missing values.
- `W`: K×K spatial weights with zero diagonal and spectral radius at most 1, normally row-standardized.
- `feature`: T×K×p covariate array. Add a column of ones for an intercept.
- `seed`: seeds the global random number generator. Use a different seed for each chain.

The priors are `beta ~ N(0, nu2_beta * I)`, `sigma2 ~ InverseGamma(a_sigma2, b_sigma2)`,
`tau2 ~ InverseGamma(a_tau2, b_tau2)`, and uniform on (0, 1) for `rhoT` and `rhoS`.
"""
struct ZeroDeltaSemPostSampler
    y::Array{Float64, 2}
    W::Array{Float64, 2}
    feature::Array{Float64, 3}
    nu2_beta::Float64
    a_sigma2::Float64
    b_sigma2::Float64
    a_tau2::Float64
    b_tau2::Float64
    T::Int
    K::Int
    dim::Int
    y_flatten::Array{Float64, 1}
    feature_reshaped::Array{Float64, 2}

    function ZeroDeltaSemPostSampler(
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
        check_sampler_inputs(y, W, feature, :sem)
        Random.seed!(seed)
        T = size(y, 1)
        K = size(W, 1)
        dim = size(feature, 3)
        y_flatten = y'[:]
        feature_reshaped = reshape(permutedims(feature, [2, 1, 3]), T * K, dim)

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
            feature_reshaped
        )
    end
end

function lp_theta(sampler::ZeroDeltaSemPostSampler, theta, rhoT, tau2, rhoS)
    inv_Omega_s = 1 / sqrt(tau2) * (I - rhoS * sampler.W)
    
    lp_theta = - sampler.T * (sampler.K * log(tau2) - 2 * logdet(I - rhoS * sampler.W)[1]) / 2
    tilde_theta = inv_Omega_s * theta[1, :]
    lp_theta += sum(logpdf.(
        Normal.(
            0,
            1
        ),
        tilde_theta
    ))
    
    for t in 2:sampler.T
        tilde_theta = inv_Omega_s * (theta[t, :] - rhoT * theta[t-1, :])
        lp_theta += sum(logpdf.(
            Normal.(
                0,
                1
            ),
            tilde_theta
        ))
    end
    return lp_theta
end

function theta_sampler!(theta, sampler::ZeroDeltaSemPostSampler, beta, sigma2, rhoT, tau2, rhoS)
    Omega_s = sqrt(tau2) * inv(I - rhoS * sampler.W)
    Omega = Symmetric(Omega_s * Omega_s')
    
    mean_theta_pred = zeros(sampler.T, sampler.K)
    mean_theta_filt = zeros(sampler.T, sampler.K)
    cov_theta_pred = Vector{Symmetric{Float64, Matrix{Float64}}}(undef, sampler.T)
    cov_theta_filt = Vector{Symmetric{Float64, Matrix{Float64}}}(undef, sampler.T)
    
    cov_theta_pred[1] = Omega
    mean_theta_pred[1, :] = zeros(sampler.K)
    cov_theta_filt[1] = Symmetric(sigma2 * ((cov_theta_pred[1] + sigma2 * I) \ cov_theta_pred[1]))
    mean_theta_filt[1, :] = mean_theta_pred[1, :] + (1 / sigma2) * cov_theta_filt[1] * (sampler.y[1, :] - sampler.feature[1, :, :] * beta - mean_theta_pred[1, :])
    
    for t in 2:sampler.T
        cov_theta_pred[t] = Symmetric(rhoT^2 * cov_theta_filt[t-1] + Omega)
        mean_theta_pred[t, :] = rhoT * mean_theta_filt[t-1, :]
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

function beta_sampler(sampler::ZeroDeltaSemPostSampler, theta, sigma2)
    theta_flatten = theta'[:]
    cov_beta = inv(sampler.feature_reshaped' * sampler.feature_reshaped / sigma2 + I / sampler.nu2_beta)
    mu_beta = cov_beta * (sampler.feature_reshaped' * (sampler.y_flatten - theta_flatten)) / sigma2
    beta = rand(MvNormal(mu_beta, Symmetric(cov_beta)))
    return beta
end

function sigma2_sampler(sampler::ZeroDeltaSemPostSampler, theta, beta)
    theta_flatten = theta'[:]
    an = sampler.a_sigma2 + sampler.K * sampler.T / 2
    bn = sampler.b_sigma2 + sum((sampler.y_flatten - theta_flatten - sampler.feature_reshaped * beta).^2) / 2
    return rand(InverseGamma(an, bn))
end

function tau2_sampler(sampler::ZeroDeltaSemPostSampler, theta, rhoT, rhoS)
    # theta_flatten' * kron(D, Q) * theta_flatten with Q = B'B, without building the TK×TK matrix
    Z = theta * (I - rhoS * sampler.W)'  # T×K
    quad = dot(Z, create_D(sampler.T, rhoT) * Z)
    an = sampler.a_tau2 + sampler.K * sampler.T / 2
    bn = sampler.b_tau2 + quad / 2
    return rand(InverseGamma(an, bn))
end

function rhoS_sampler(sampler::ZeroDeltaSemPostSampler, theta, rhoT, tau2, rhoS, rhoS_prop_scale, lp_old::Union{Float64, Nothing}=nothing)
    dst_curr = Beta(rhoS_prop_scale * rhoS + 1e-4, rhoS_prop_scale * (1 - rhoS) + 1e-4)
    rhoS_prop = rand(dst_curr)
    dst_prop = Beta(rhoS_prop_scale * rhoS_prop + 1e-4, rhoS_prop_scale * (1 - rhoS_prop) + 1e-4)

    lp_new = lp_theta(sampler, theta, rhoT, tau2, rhoS_prop)
    lp_old = isnothing(lp_old) ? lp_theta(sampler, theta, rhoT, tau2, rhoS) : lp_old
    log_accept_ratio = lp_new - lp_old
    log_accept_ratio -= logpdf(dst_curr, rhoS_prop) - logpdf(dst_prop, rhoS)
    threshold = log(rand())
    return log_accept_ratio > threshold ? (rhoS_prop, lp_new) : (rhoS, lp_old)
end

function rhoT_sampler(sampler::ZeroDeltaSemPostSampler, theta, tau2, rhoS)
    inv_Omega_s = 1 / sqrt(tau2) * (I - rhoS * sampler.W)

    prec_rhoT = 0
    mu_rhoT = 0
    for t in 2:sampler.T
        theta_scaled = inv_Omega_s * theta[t-1, :]
        prec_rhoT += theta_scaled' * theta_scaled
        mu_rhoT += theta[t, :]' * inv_Omega_s' * theta_scaled
    end
    var_rhoT = 1 / prec_rhoT
    mu_rhoT /= prec_rhoT
    return rand(Truncated(Normal(mu_rhoT, sqrt(var_rhoT)), 0, 1))
end

function log_posterior(sampler::ZeroDeltaSemPostSampler, theta, beta, sigma2, rhoT, tau2, rhoS, lp_old::Union{Float64, Nothing}=nothing)
    theta_flatten = theta'[:]
    lp = isnothing(lp_old) ? lp_theta(sampler, theta, rhoT, tau2, rhoS) : lp_old
    lp += sum(logpdf.(Normal.(sampler.feature_reshaped * beta + theta_flatten, sqrt(sigma2)), sampler.y_flatten))
    lp += sum(logpdf.(Normal(0.0, sqrt(sampler.nu2_beta)), beta))
    lp += logpdf(InverseGamma(sampler.a_sigma2, sampler.b_sigma2), sigma2)
    lp += logpdf(InverseGamma(sampler.a_tau2, sampler.b_tau2), tau2)
    return lp
end

function sampling(
    sampler::ZeroDeltaSemPostSampler,
    num_sample::Int;
    burn_in::Int=0,
    thinning::Int=1,
    rhoS_prop_scale::Real=0.1,
    theta_init::Union{AbstractMatrix{<:Real}, Nothing}=nothing,
    beta_init::Union{AbstractVector{<:Real}, Nothing}=nothing,
    sigma2_init::Union{Real, Nothing}=nothing,
    rhoT_init::Union{Real, Nothing}=nothing,
    tau2_init::Union{Real, Nothing}=nothing,
    rhoS_init::Union{Real, Nothing}=nothing,
    progress::Bool=true
)
    check_mcmc_settings(num_sample, burn_in, thinning, rhoS_prop_scale)
    # concentration of the Beta proposal
    rhoS_prop_scale = (1 - rhoS_prop_scale^2) / rhoS_prop_scale^2
    
    # Initialize variables
    theta = isnothing(theta_init) ? zeros(sampler.T, sampler.K) : Matrix{Float64}(theta_init)
    beta = isnothing(beta_init) ? zeros(sampler.dim) : Vector{Float64}(beta_init)
    sigma2 = isnothing(sigma2_init) ? 1.0 : Float64(sigma2_init)
    rhoT = isnothing(rhoT_init) ? 0.5 : Float64(rhoT_init)
    tau2 = isnothing(tau2_init) ? 1.0 : Float64(tau2_init)
    rhoS = isnothing(rhoS_init) ? 0.5 : Float64(rhoS_init)
    lp = -Inf

    # Arrays to store samples
    theta_samples = zeros(Float64, (num_sample, sampler.T, sampler.K))
    beta_samples = zeros(Float64, (num_sample, sampler.dim))
    sigma2_samples = zeros(Float64, num_sample)
    rhoT_samples = zeros(Float64, num_sample)
    tau2_samples = zeros(Float64, num_sample)
    rhoS_samples = zeros(Float64, num_sample)
    lp_list = zeros(Float64, num_sample)

    for _ in 1:burn_in
        theta_sampler!(theta, sampler, beta, sigma2, rhoT, tau2, rhoS)
        beta = beta_sampler(sampler, theta, sigma2)
        sigma2 = sigma2_sampler(sampler, theta, beta)
        tau2 = tau2_sampler(sampler, theta, rhoT, rhoS)
        rhoT = rhoT_sampler(sampler, theta, tau2, rhoS)
        rhoS, lp = rhoS_sampler(sampler, theta, rhoT, tau2, rhoS, rhoS_prop_scale)
    end

    @showprogress enabled=progress for i in 1:num_sample
        for _ in 1:thinning
            theta_sampler!(theta, sampler, beta, sigma2, rhoT, tau2, rhoS)
            beta = beta_sampler(sampler, theta, sigma2)
            sigma2 = sigma2_sampler(sampler, theta, beta)
            tau2 = tau2_sampler(sampler, theta, rhoT, rhoS)
            rhoT = rhoT_sampler(sampler, theta, tau2, rhoS)
            rhoS, lp = rhoS_sampler(sampler, theta, rhoT, tau2, rhoS, rhoS_prop_scale)
        end
        theta_samples[i, :, :] = theta
        beta_samples[i, :] = beta
        sigma2_samples[i] = sigma2
        rhoT_samples[i] = rhoT
        tau2_samples[i] = tau2
        rhoS_samples[i] = rhoS
        lp_list[i] = log_posterior(sampler, theta, beta, sigma2, rhoT, tau2, rhoS, lp)
    end

    return Dict(
        "theta" => theta_samples,
        "beta" => beta_samples,
        "sigma2" => sigma2_samples,
        "rhoT" => rhoT_samples,
        "tau2" => tau2_samples,
        "rhoS" => rhoS_samples,
        "lp" => lp_list
    )
end
