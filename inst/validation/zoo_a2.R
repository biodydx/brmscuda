# ==============================================================================
# zoo_a2.R — Item 8: family-driven global dispersion/shape parameter.
#
# The global parameter (the Stan-declared scalar between Intercept and any RE
# block) is no longer hardcoded gaussian sigma: it is a family descriptor
# (.BRMSCUDA_FAMILY_GLOBAL in R/ir.R — name + lower bound). This corpus
# demonstrates the mechanism on gamma(log): Stan declares
# `real<lower=0> shape`, model block mu = exp(eta);
# target += gamma_lpdf(Y | shape, shape ./ mu). Other families (student/nu,
# weibull, lognormal, beta, exponential) arrive with item 9.
#
# Entry fields mirror zoo_a0.R: name/tier/family/formula/prior/data_fn/
# N_default/notes. Priors use the STRING API (brms::prior_string).
# ==============================================================================

.g_a2_gamma_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  mu <- exp(0.3 + 0.8 * x1)
  data.frame(y = rgamma(N, shape = 2.5, rate = 2.5 / mu), x1 = x1)
}

zoo_a2 <- function() {
  list(
    list(
      name = "a32_gamma_log",
      tier = "A",
      family = brms::brmsfamily("gamma", "log"),
      formula = bf(y ~ x1),
      prior = NULL,
      N_default = 200L,
      data_fn = .g_a2_gamma_data,
      notes = paste("Item 8: gamma(log) — global param is `shape` (not sigma).",
                    "Stan: real<lower=0> shape; mu = exp(eta);",
                    "gamma_lpdf(Y | shape, shape ./ mu). Engine fused form",
                    "gamma_log_lpdf(y, eta, shape) with rate = shape*exp(-eta);",
                    "gradient needs eng_digamma (shape derivative)")
    )
  )
}