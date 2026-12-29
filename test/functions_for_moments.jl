# Shared helpers for the theoretical skewness/kurtosis of the marginal EFS-CSN distribution.
using LinearAlgebra, YAML

function load_yaml(file_path::String)
    open(file_path, "r") do file
        YAML.load(file)
    end
end

# T×T AR(1) precision matrix
function create_D(N, a)
    matrix = zeros(Float64, N, N)
    for i in 1:N
        matrix[i, i] = (i < N) ? (1 + a^2) : 1
        if i > 1; matrix[i, i - 1] = -a; end
        if i < N; matrix[i, i + 1] = -a; end
    end
    return matrix
end

# Returns (skewness, kurtosis, 3rd_moment_num, 4th_moment_num) as T×K matrices.
#
# With Sigma^{1/2} = kron(invD_c, Omega_s) and A = gamma .* delta (T×K):
#   Skewness_i = b(2b²-1)   * Σⱼ (Aⱼ [Sigma^{1/2}]_{ij})³ / Sigma_ii^{3/2}
#   Kurtosis_i = 2b²(2-3b²) * Σⱼ (Aⱼ [Sigma^{1/2}]_{ij})⁴ / Sigma_ii²
# The sums are evaluated as invD_c.^p * (A.^p * Omega_s.^p), avoiding the full Kronecker product.
#
# delta_type: "zero", "fixed" (scalar), "temporal" (T-vector) or "spatial" (K-vector)
function compute_all_moments(delta_type, W, T, K, tau2, rhoT, rhoS, delta_params)
    delta_type == "zero" && return ntuple(_ -> zeros(T, K), 4)

    b = sqrt(2 / pi)
    Q = Symmetric(rhoS * (Diagonal(sum(W, dims=2)[:]) - W) + (1 - rhoS) * I(K))
    Omega = tau2 * inv(Q)
    Omega_s = sqrt(Symmetric(Omega))
    D = Symmetric(create_D(T, rhoT))
    invD = inv(D)
    invD_c = Matrix(cholesky(Symmetric(invD)).L)

    if delta_type == "fixed"
        delta_arr = fill(delta_params, T, K)
    elseif delta_type == "temporal"
        delta_arr = repeat(reshape(delta_params, T, 1), 1, K)
    elseif delta_type == "spatial"
        delta_arr = repeat(reshape(delta_params, 1, K), T, 1)
    else
        throw(ArgumentError("unknown delta_type: $delta_type"))
    end
    A = delta_arr ./ sqrt.(1 .- b^2 .* delta_arr .^ 2)

    sigma_ii_mat = diag(invD) * diag(Omega)'
    m3_num = b * (2 * b^2 - 1) .* ((invD_c .^ 3) * ((A .^ 3) * (Omega_s .^ 3)))
    m4_num = 2 * b^2 * (2 - 3 * b^2) .* ((invD_c .^ 4) * ((A .^ 4) * (Omega_s .^ 4)))
    skew = m3_num ./ (sigma_ii_mat .^ 1.5)
    kurt = m4_num ./ (sigma_ii_mat .^ 2)

    return skew, kurt, m3_num, m4_num
end

# "fixeddeltapostsampler" / "fixeddelta" -> "fixed", etc.
delta_type_of(name) = String(first(split(name, "delta")))

function get_posterior_delta(delta_type, samples, n)
    delta_type == "zero" && return 0.0
    delta_type == "fixed" && return samples["delta"][n]
    return samples["delta"][n, :]
end

function get_true_delta(delta_type, dict_true, T)
    delta_type == "zero" && return 0.0
    delta_type == "temporal" && return dict_true["delta"][1:T]  # stored as T + T_future
    return dict_true["delta"]
end
