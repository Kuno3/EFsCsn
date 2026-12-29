# Tests and experiments

`runtests.jl` holds the package tests run by `Pkg.test()`. Everything else here is experiment code with its own
dependencies, listed in `Project.toml`. Set them up once from the repository root:

```sh
julia --project=test -e 'using Pkg; Pkg.instantiate()'
```

Scripts activate this environment and locate files relative to themselves, so they can be run from any directory.

## Layout

| Path | Contents |
|:--|:--|
| `{zero,fixed,temporal,spatial}deltasimulator/` | Simulation studies: data generated from one model, fitted with all four |
| `temporaldeltasimulator_largen/`, `spatialdeltasimulator_larget/` | A larger grid and a longer series |
| `produc/` | US state production data (48 states) |
| `simulation_metrics/` | Skewness and kurtosis RMSE, 90% interval coverage and width |
| `prior_sensitivity/` | Prior sensitivity analysis, phases 1, 2, 2b and 3 |
| `figures/` | Density contour figure (the EPS step needs Ghostscript, `gs`) |
| `functions_for_*.jl` | Shared helpers |
| `benchmark.jl`, `smoke_test.jl` | Timing, and a quick check that needs existing MCMC output |

Each study has a `setting.yaml` with its dimensions and MCMC settings. MCMC draws go to `output/`, which is not in the
repository, and summary tables go to `output_analysis/`, which is. Scripts that read draws need the matching study to
have been run first.

## Running a simulation study

```sh
julia test/fixeddeltasimulator/test.jl 1 3          # replications 1 to 3; without arguments, the full study
julia test/fixeddeltasimulator/output_analysis.jl   # accuracy and RMSE tables
julia test/simulation_metrics/add_skewness_kurtosis.jl
julia test/simulation_metrics/coverage_and_width.jl
```

Replications whose output folder already exists are skipped, so delete the folder of an interrupted one before resuming. The full studies are long MCMC runs: try one replication first.
`output_analysis.jl` and the `simulation_metrics` scripts overwrite the tables in `output_analysis/`; the latter process all
four simulation studies.

`burn_in` in `setting.yaml` is counted in single sweeps, not multiplied by `thinning`. Rerunning a study with the
current samplers need not reproduce the stored tables exactly.

## US state production data

`produc/data/` contains `y.csv` (time × state), `feature.csv` (states within years, no header), the 0/1 contiguity matrix
`W.csv`, and `usaww.csv`, which supplies the state names.

```sh
julia test/produc/test.jl                  # or name the models: ... test.jl zerodelta fixeddelta
julia test/produc/output_analysis.jl
julia test/produc/plots/theoretical_moments.jl
julia test/produc/plots/skewness_combined.jl
```

The first model, `zerodelta`, starts cold with `cold_start_burn_in` sweeps of burn-in; the others start from its last draw.
