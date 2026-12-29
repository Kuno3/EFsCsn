using LinearAlgebra, Distributions

# Log-normal distribution parameterized by its own mean and variance.
function LogNormal_adjusted(mean::Real, variance::Real)::LogNormal
    mean > 0 || throw(ArgumentError("mean must be positive"))
    variance > 0 || throw(ArgumentError("variance must be positive"))
    sigma2 = log(1 + variance / mean^2)
    mu = log(mean) - 0.5 * sigma2
    return LogNormal(mu, sqrt(sigma2))
end

# N×N precision matrix of an AR(1) process with coefficient a, started from zero.
function create_D(N, a)
    matrix = zeros(Float64, N, N)
    for i in 1:N
        matrix[i, i] = (i < N) ? (1 + a^2) : 1
        if i > 1
            matrix[i, i - 1] = -a
        end
        if i < N
            matrix[i, i + 1] = -a
        end
    end
    return matrix
end

# --- Input validation ---

function check_weight_matrix(W, spatial::Symbol)
    size(W, 1) == size(W, 2) || throw(DimensionMismatch("W must be square, got size $(size(W))"))
    all(isfinite, W) || throw(ArgumentError("W must not contain NaN or Inf"))
    all(iszero, diag(W)) || throw(ArgumentError("the diagonal of W must be zero"))
    all(>=(0), W) || throw(ArgumentError("W must be non-negative"))
    if spatial == :car
        # The CAR precision matrix rhoS * (D_W - W) + (1 - rhoS) * I is only defined for symmetric W.
        issymmetric(W) || throw(ArgumentError(
            "the CAR models need a symmetric W (e.g. a 0/1 adjacency matrix). " *
            "For a row-standardized W, use the corresponding *Sem* model."
        ))
    elseif maximum(abs, eigvals(Matrix{Float64}(W))) > 1 + 1e-8
        throw(ArgumentError(
            "the SEM models need a W with spectral radius at most 1, so that I - rhoS * W is " *
            "invertible for every rhoS in [0, 1). Row-standardize W first: W ./ sum(W, dims=2)."
        ))
    end
end

function check_feature(feature, T, K)
    ndims(feature) == 3 || throw(DimensionMismatch("feature must be a T×K×p array"))
    size(feature)[1:2] == (T, K) || throw(DimensionMismatch(
        "feature must have size ($T, $K, p), got $(size(feature))"
    ))
    all(isfinite, feature) || throw(ArgumentError("feature must not contain NaN or Inf"))
end

function check_sampler_inputs(y, W, feature, spatial::Symbol)
    check_weight_matrix(W, spatial)
    size(y, 2) == size(W, 1) || throw(DimensionMismatch(
        "y must be T×K with K = $(size(W, 1)) columns, got size $(size(y))"
    ))
    size(y, 1) >= 2 || throw(ArgumentError("at least two time points are required"))
    all(isfinite, y) || throw(ArgumentError("y must not contain NaN or Inf"))
    check_feature(feature, size(y, 1), size(y, 2))
end

function check_simulator_inputs(T, W, feature, spatial::Symbol; beta, theta_init, delta=nothing, delta_length=nothing)
    check_weight_matrix(W, spatial)
    check_feature(feature, T, size(W, 1))
    isnothing(beta) || length(beta) == size(feature, 3) ||
        throw(DimensionMismatch("beta must have length $(size(feature, 3))"))
    isnothing(theta_init) || length(theta_init) == size(W, 1) ||
        throw(DimensionMismatch("theta_init must have length $(size(W, 1))"))
    if !isnothing(delta)
        isnothing(delta_length) || length(delta) == delta_length ||
            throw(DimensionMismatch("delta must have length $delta_length"))
        all(d -> abs(d) < 1, delta) || throw(ArgumentError("delta must lie in (-1, 1)"))
    end
end

function check_mcmc_settings(num_sample, burn_in, thinning, rhoS_prop_scale; other_scales...)
    num_sample >= 1 || throw(ArgumentError("num_sample must be at least 1"))
    burn_in >= 0 || throw(ArgumentError("burn_in must be non-negative"))
    thinning >= 1 || throw(ArgumentError("thinning must be at least 1"))
    0 < rhoS_prop_scale < 1 || throw(ArgumentError("rhoS_prop_scale must lie in (0, 1)"))
    for (name, value) in other_scales
        value > 0 || throw(ArgumentError("$name must be positive"))
    end
end
