# ==============================================================================
# zoo_a10_stress.R — Item 14: Tier A stress zoo:
#   - separated binomial-probit (link saturation near 0/1)
#   - flat-b near-separation (extreme logit eta, proper posterior)
#   - tight boundary priors (true effects pressed against lb/ub)
#   - N = 5000 large-N hierarchical model
# ==============================================================================

.g_a10_bin_probit_sep_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  n <- rep(10L, N)
  p <- pnorm(0.3 + 2.5 * x1)
  data.frame(y = rbinom(N, n, p), n = n, x1 = x1)
}

.g_a10_flat_sep_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  p <- plogis(0.2 + 2.8 * x1)
  data.frame(y = rbinom(N, 1L, p), x1 = x1)
}

.g_a10_boundary_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  x2 <- rnorm(N)
  y <- 0.5 + 0.02 * x1 + 0.48 * x2 + rnorm(N, 0, 0.5)
  data.frame(y = y, x1 = x1, x2 = x2)
}

.g_a10_n5000_data <- function(seed, N) {
  set.seed(seed)
  G <- 25L
  g <- factor(rep(seq_len(G), length.out = N))
  u <- rnorm(G, 0, 0.6)
  x1 <- rnorm(N)
  x2 <- rnorm(N)
  x3 <- rnorm(N)
  y <- 0.5 + 0.8 * x1 - 0.5 * x2 + 0.3 * x3 + u[as.integer(g)] + rnorm(N, 0, 1.0)
  data.frame(y = y, x1 = x1, x2 = x2, x3 = x3, g = g)
}

zoo_a10_stress <- function() {
  list(
    list(
      name = "a55_stress_bin_probit_sep",
      tier = "A",
      family = brms::brmsfamily("binomial", "probit"),
      formula = bf(y | trials(n) ~ x1),
      prior = brms::prior_string("normal(0, 2)", class = "b"),
      N_default = 150L,
      sbc = FALSE,
      data_fn = .g_a10_bin_probit_sep_data,
      notes = "Item 14 stress: separated binomial-probit (Phi saturation)"
    ),
    list(
      name = "a56_stress_flat_b_near_sep",
      tier = "A",
      family = brms::bernoulli(),
      formula = bf(y ~ x1),
      prior = NULL,
      N_default = 150L,
      sbc = FALSE,
      data_fn = .g_a10_flat_sep_data,
      notes = "Item 14 stress: flat-b near-separation bernoulli(logit)"
    ),
    list(
      name = "a57_stress_boundary_priors",
      tier = "A",
      family = gaussian(),
      formula = bf(y ~ x1 + x2),
      prior = c(
        brms::prior_string("normal(0, 1)", class = "b", lb = 0, ub = 0.5),
        brms::prior_string("exponential(2)", class = "sigma")
      ),
      N_default = 200L,
      sbc = FALSE,
      data_fn = .g_a10_boundary_data,
      notes = "Item 14 stress: true coefs pressed against lb=0 / ub=0.5 bounds"
    ),
    list(
      name = "a58_stress_n5000",
      tier = "A",
      family = gaussian(),
      formula = bf(y ~ x1 + x2 + x3 + (1 | g)),
      prior = NULL,
      N_default = 5000L,
      sbc = FALSE,
      data_fn = .g_a10_n5000_data,
      notes = "Item 14 stress: N = 5000 gaussian + 3 predictors + (1|g) (25 groups)"
    )
  )
}
