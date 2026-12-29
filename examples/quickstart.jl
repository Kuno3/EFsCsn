# Simulate data on a 4×4 grid and recover the parameters.
# Run from the repository root: julia --project=. examples/quickstart.jl
using EFsCsn, Random

# 0/1 adjacency matrix of an n×n grid
function grid_adjacency(n)
    index(r, c) = (r - 1) * n + c
    W = zeros(n^2, n^2)
    for r in 1:n, c in 1:n
        r < n && (W[index(r, c), index(r + 1, c)] = W[index(r + 1, c), index(r, c)] = 1)
        c < n && (W[index(r, c), index(r, c + 1)] = W[index(r, c + 1), index(r, c)] = 1)
    end
    return W
end

average(x) = sum(x) / length(x)

T = 40
W = grid_adjacency(4)
K = size(W, 1)

Random.seed!(1)
feature = ones(T, K, 2)            # the second covariate is the intercept
feature[:, :, 1] = randn(T, K)

lambda = 2.5
simulator = FixedDeltaSimulator(
    T, W, feature;
    beta=[1.0, 0.5], sigma2=0.01, rhoT=0.5, delta=lambda / sqrt(1 + lambda^2), tau2=1.0, rhoS=0.5
)
simulate(simulator)

sampler = FixedDeltaPostSampler(simulator.y, W, feature)
samples = sampling(
    sampler, 500;
    burn_in=2000, thinning=5,
    delta_prop_scale=0.1, tau2_prop_scale=0.01, rhoS_prop_scale=0.1
)

println("posterior means (true values)")
println("  beta   ", round.([average(samples["beta"][:, j]) for j in 1:2], digits=3), "  (1.0, 0.5)")
println("  rhoT   ", round(average(samples["rhoT"]), digits=3), "  (0.5)")
println("  tau2   ", round(average(samples["tau2"]), digits=3), "  (1.0)")
println("  rhoS   ", round(average(samples["rhoS"]), digits=3), "  (0.5)")
println("  delta  ", round(average(samples["delta"]), digits=3), "  (", round(simulator.delta, digits=3), ")")
