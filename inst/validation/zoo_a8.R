# ==============================================================================
# zoo_a8.R — Item 12: Remaining Tier A priors:
#   lognormal(), beta(), and constant() (on sigma, nu, Intercept).
# ==============================================================================

.g_a8_lnb_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  y <- 0.5 + 0.6 * x1 + rnorm(N, 0, 0.9)
  data.frame(y = y, x1 = x1)
}

.g_a8_const_sig_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  y <- 0.4 + 0.8 * x1 + rnorm(N, 0, 1.0)
  data.frame(y = y, x1 = x1)
}

.g_a8_const_nu_int_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  y <- 0.5 + 0.8 * x1 + 0.9 * rt(N, df = 5)
  data.frame(y = y, x1 = x1)
}

zoo_a8 <- function() {
  list(
    list(
      name = "a49_priors_lognormal_beta",
      tier = "A",
      family = gaussian(),
      formula = bf(y ~ x1),
      prior = c(
        brms::prior_string("beta(2, 2)", class = "b", lb = 0, ub = 1),
        brms::prior_string("lognormal(0, 0.5)", class = "sigma")
      ),
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a8_lnb_data,
      notes = "Item 12: beta(2,2) on b [0,1] + lognormal(0,0.5) on sigma"
    ),
    list(
      name = "a50_prior_constant_sigma",
      tier = "A",
      family = gaussian(),
      formula = bf(y ~ x1),
      prior = brms::prior_string("constant(1)", class = "sigma"),
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a8_const_sig_data,
      notes = "Item 12: constant(1) on sigma (moved to transformed parameters)"
    ),
    list(
      name = "a51_prior_constant_nu_int",
      tier = "A",
      family = brms::student(),
      formula = bf(y ~ x1),
      prior = c(
        brms::prior_string("constant(5)", class = "nu"),
        brms::prior_string("constant(0.5)", class = "Intercept")
      ),
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a8_const_nu_int_data,
      notes = "Item 12: constant(5) on nu + constant(0.5) on Intercept (student)"
    )
  )
}
