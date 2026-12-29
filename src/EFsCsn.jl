"""
Bayesian spatiotemporal regression with closed skew-normal random effects.

Simulate data with the `*Simulator` types and [`simulate`](@ref); draw from the posterior with
the `*PostSampler` types and [`sampling`](@ref). See the README for the model definition.
"""
module EFsCsn

using Distributions, LinearAlgebra, ProgressMeter, Random

export
    ZeroDeltaSimulator,
    ZeroDeltaSemSimulator,
    FixedDeltaSimulator,
    FixedDeltaSemSimulator,
    TemporalDeltaSimulator,
    TemporalDeltaSemSimulator,
    SpatialDeltaSimulator,
    SpatialDeltaSemSimulator,
    ZeroDeltaPostSampler,
    ZeroDeltaSemPostSampler,
    FixedDeltaPostSampler,
    FixedDeltaSemPostSampler,
    TemporalDeltaPostSampler,
    TemporalDeltaSemPostSampler,
    SpatialDeltaPostSampler,
    SpatialDeltaSemPostSampler,
    simulate,
    sampling

"""
    simulate(simulator)

Fill `simulator.theta`, `simulator.y` and, for the skewed models, `simulator.alpha` with one draw
from the model, and return `simulator`. Uses the global random number generator, which the
simulator's constructor seeds.
"""
function simulate end

"""
    sampling(sampler, num_sample; burn_in=0, thinning=1, kwargs...)

Run the Metropolis-within-Gibbs sampler and return a `Dict{String, Array{Float64}}` of draws.

The chain runs `burn_in` sweeps that are discarded, then `num_sample * thinning` sweeps of which
every `thinning`-th is stored. Burn-in is not multiplied by `thinning`.

# Keyword arguments
- `delta_prop_scale=0.1`: variance of the random-walk proposal for `lambda = delta / sqrt(1 - delta^2)`
  (not in the `ZeroDelta*` models).
- `tau2_prop_scale=0.1`: variance of the log-normal proposal for `tau2` (not in the `ZeroDelta*` models).
- `rhoS_prop_scale=0.1`: scale in (0, 1) of the Beta proposal for `rhoS`; smaller means smaller steps.
- `theta_init`, `beta_init`, `sigma2_init`, `rhoT_init`, `tau2_init`, `rhoS_init` and, for the skewed
  models, `alpha_init`, `delta_init`, `mu_delta_init`, `nu2_delta_init`: starting values. They are
  copied, never modified.
- `progress=true`: show a progress bar.

# Returned draws
The first dimension indexes the `N = num_sample` draws.

| key | size |
|:--|:--|
| `"theta"` | N×T×K |
| `"beta"` | N×p |
| `"sigma2"`, `"rhoT"`, `"tau2"`, `"rhoS"` | N |
| `"lp"` (log posterior up to a constant) | N |
| `"alpha"` (skewed models) | N×T×K |
| `"delta"` (skewed models) | N (fixed), N×T (temporal), N×K (spatial) |
| `"mu_delta"`, `"nu2_delta"` (skewed models) | N |
"""
function sampling end

include("utils.jl")
include("simulator/zerodelta.jl")
include("simulator/zerodeltasem.jl")
include("simulator/fixeddelta.jl")
include("simulator/fixeddeltasem.jl")
include("simulator/temporaldelta.jl")
include("simulator/temporaldeltasem.jl")
include("simulator/spatialdelta.jl")
include("simulator/spatialdeltasem.jl")
include("postsampler/zerodelta.jl")
include("postsampler/zerodeltasem.jl")
include("postsampler/fixeddelta.jl")
include("postsampler/fixeddeltasem.jl")
include("postsampler/temporaldelta.jl")
include("postsampler/temporaldeltasem.jl")
include("postsampler/spatialdelta.jl")
include("postsampler/spatialdeltasem.jl")

end
