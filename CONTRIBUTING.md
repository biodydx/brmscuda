# Contributing to brmscuda

Thanks for testing `brmscuda`! Bug reports, model-disagreement reports against
`brms::brm()`, and pull requests are welcome.

## Reporting a bug or posterior disagreement

Please open a GitHub issue with a minimal reproducible example including:

1. **Formula, family, priors, and data simulator** (with a fixed `set.seed()`).
2. **Comparison against `brms::brm()`** (or `brmscuda_check_density()` output if
   `cmdstanr` is installed) showing the disagreement or error.
3. **Environment details:**
   - Output of `sessionInfo()`
   - Output of `cuda_devices()` and `nvcc --version` (or `hipcc --version`)
   - OS (Windows / Linux) and `brms` / `brmscuda` versions.

## Development & testing

- Unit and GPU tests live in `tests/testthat/`. Run them with:
  ```r
  Sys.setenv(NOT_CRAN = "true")
  testthat::test_local()
  ```
- Larger validation scripts (Stan density parity, posterior parity, SBC,
  quadrature) live in `inst/validation/`.
- Keep changes focused, never ignore a `brms` feature silently (send the model to Stan instead),
  and add regression tests for any bug fix.
