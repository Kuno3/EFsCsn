# EFsCsn

A Julia package for Bayesian spatiotemporal regression with skewed random effects.
The latent process combines first-order autoregression in time, a spatial dependence structure (CAR or SEM),
and closed skew-normal (EFS-CSN) innovations whose skewness can be constant, vary over time, or vary over space.
The package provides simulators and MCMC posterior samplers for each variant.

## Model

For time $t = 1, \dots, T$ and location $k = 1, \dots, K$,

$$y_{t} = X_t \beta + \theta_t + \varepsilon_t, \qquad \varepsilon_t \sim N(0, \sigma^2 I_K),$$

$$\theta_t = \rho_T \theta_{t-1} + \Omega^{1/2} \Gamma_t \left\lbrace \Delta_t (\alpha_t - b \mathbf{1}) + (I - \Delta_t^2)^{1/2} z_t \right\rbrace, \qquad b = \sqrt{2/\pi},$$

where $\theta_0 = 0$, $z_{t,k} \sim N(0, 1)$, $\alpha_{t,k} \sim |N(0, 1)|$, $\Delta_t = \mathrm{diag}(\delta_{t,k})$ and
$\Gamma_t = \mathrm{diag}\lbrace(1 - b^2 \delta_{t,k}^2)^{-1/2}\rbrace$. The innovations have mean zero and covariance $\Omega$ for
every $\delta_{t,k} \in (-1, 1)$, so $\delta$ controls only the shape. Skewness is often reported as
$\lambda = \delta / \sqrt{1 - \delta^2}$.

**Skewness.** Choose how $\delta_{t,k}$ varies:

| Type prefix | $\delta_{t,k}$ | `delta` |
|:--|:--|:--|
| `ZeroDelta` | $0$ (Gaussian) | none |
| `FixedDelta` | $\delta$ | scalar |
| `TemporalDelta` | $\delta_t$ | length `T` |
| `SpatialDelta` | $\delta_k$ | length `K` |

**Spatial dependence.** Choose the form of $\Omega$:

| Types | $\Omega^{1/2}$ | Requirement on `W` |
|:--|:--|:--|
| `*Simulator`, `*PostSampler` (CAR) | symmetric square root of $\tau^2 \lbrace \rho_S (D_W - W) + (1 - \rho_S) I \rbrace^{-1}$, $D_W = \mathrm{diag}(W \mathbf{1})$ | symmetric, e.g. a 0/1 adjacency matrix |
| `*SemSimulator`, `*SemPostSampler` (SEM) | $\tau (I - \rho_S W)^{-1}$ | spectral radius at most 1, e.g. row-standardized |

`W` must be non-negative with a zero diagonal. Inputs are checked, and a `W` that does not suit the model raises an error.

## Installation

Julia 1.12 or later is required.

```julia
using Pkg
Pkg.add(url="https://github.com/Kuno3/EFsCsn")
```

## Quick start

```julia
using EFsCsn

# y: T×K responses, W: K×K weights, feature: T×K×p covariates (include a column of ones for an intercept)
sampler = FixedDeltaPostSampler(y, W, feature; seed=1)
samples = sampling(
    sampler, 1000;
    burn_in=5000, thinning=10,
    delta_prop_scale=0.1, tau2_prop_scale=0.01, rhoS_prop_scale=0.1
)

samples["beta"]   # 1000×p
samples["theta"]  # 1000×T×K
samples["delta"]  # 1000
```

[examples/quickstart.jl](examples/quickstart.jl) is a complete example that simulates data on a grid and recovers the parameters:

```sh
git clone https://github.com/Kuno3/EFsCsn
cd EFsCsn
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. examples/quickstart.jl
```

Every exported name has a docstring, e.g. `?sampling` or `?FixedDeltaPostSampler`.

## Usage notes

- **Burn-in and thinning.** `sampling` runs `burn_in` sweeps, then `num_sample * thinning` sweeps. Burn-in is counted in single
  sweeps and is not multiplied by `thinning`.
- **Tuning.** `delta`, `tau2` and `rhoS` use Metropolis–Hastings steps in the skewed models, and `rhoS` does in all models. Smaller
  `*_prop_scale` values give smaller steps and higher acceptance. Suitable values depend on the data, and the chains can be
  strongly autocorrelated, so check trace plots and effective sample sizes.
- **Multiple chains.** Constructors seed Julia's global random number generator (`seed=1234` by default). Give each chain its own `seed`.
- **Continuing a chain.** Pass the last draws as `theta_init`, `beta_init` and so on.
- **Missing values** are not supported; `y` must be a complete `T×K` matrix.
- **Priors** and their hyperparameters are listed in the docstring of each `*PostSampler`.

The skew-t files `src/simulator/*skewt.jl` are unfinished and are not loaded by the package.

## Tests and experiments

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

The [test](test) folder also contains the simulation studies and the analysis of US state production data.
See [test/README.md](test/README.md) for how to run them.

## License

[MIT](LICENSE)
