# ==============================================================================
# zoo_a3.R — Item 9a: 0- and 1-global-parameter Tier A families:
#   exponential(log), geometric(log), lognormal(identity), weibull(log),
#   negbinomial(log), negbinomial2(log), beta(logit).
# ==============================================================================

.g_a3_exp_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  mu <- exp(0.4 + 0.6 * x1)
  data.frame(y = rexp(N, rate = 1 / mu), x1 = x1)
}

.g_a3_geom_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  mu <- exp(0.5 + 0.5 * x1)
  data.frame(y = rnbinom(N, size = 1, mu = mu), x1 = x1)
}

.g_a3_lnorm_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  data.frame(y = rlnorm(N, meanlog = 0.3 + 0.7 * x1, sdlog = 0.6), x1 = x1)
}

.g_a3_weibull_data <- function(seed, N) {
  set.seed(seed)
  x1 <- runif(N, -1, 1)
  shape <- 1.8
  mu <- exp(-1.2 + 0.4 * x1)
  data.frame(y = rweibull(N, shape = shape, scale = mu / gamma(1 + 1 / shape)),
             x1 = x1)
}

.g_a3_nb_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  mu <- exp(0.6 + 0.5 * x1)
  data.frame(y = rnbinom(N, size = 3.0, mu = mu), x1 = x1)
}

.g_a3_nb2_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  mu <- exp(0.6 + 0.5 * x1)
  data.frame(y = rnbinom(N, size = 2.5, mu = mu), x1 = x1)
}

.g_a3_beta_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  mu <- plogis(0.2 + 0.7 * x1)
  phi <- 8.0
  y <- rbeta(N, shape1 = mu * phi, shape2 = (1 - mu) * phi)
  y <- pmin(pmax(y, 1e-6), 1 - 1e-6)
  data.frame(y = y, x1 = x1)
}

zoo_a3 <- function() {
  list(
    list(
      name = "a33_exponential_log",
      tier = "A",
      family = brms::exponential(),
      formula = bf(y ~ x1),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a3_exp_data,
      notes = "Item 9a: exponential(log), 0 global params"
    ),
    list(
      name = "a34_geometric_log",
      tier = "A",
      family = brms::geometric(),
      formula = bf(y ~ x1),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a3_geom_data,
      notes = "Item 9a: geometric(log), neg_binomial_2_log_lpmf(Y | eta, 1)"
    ),
    list(
      name = "a35_lognormal_id",
      tier = "A",
      family = brms::lognormal(),
      formula = bf(y ~ x1),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a3_lnorm_data,
      notes = "Item 9a: lognormal(identity), global param sigma (lb=0)"
    ),
    list(
      name = "a36_weibull_log",
      tier = "A",
      family = brms::weibull(),
      formula = bf(y ~ x1),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a3_weibull_data,
      notes = "Item 9a: weibull(log), global param shape (lb=0)"
    ),
    list(
      name = "a37_negbinomial_log",
      tier = "A",
      family = brms::negbinomial(),
      formula = bf(y ~ x1),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a3_nb_data,
      notes = "Item 9a: negbinomial(log), global param shape (inv_gamma default prior)"
    ),
    list(
      name = "a38_negbinomial2_log",
      tier = "A",
      family = brms::brmsfamily("negbinomial2"),
      formula = bf(y ~ x1),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a3_nb2_data,
      notes = "Item 9a: negbinomial2(log), global param sigma = 1/phi (gamma default prior)"
    ),
    list(
      name = "a39_beta_logit",
      tier = "A",
      family = brms::Beta(),
      formula = bf(y ~ x1),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a3_beta_data,
      notes = "Item 9a: beta(logit), global param phi (lb=0)"
    )
  )
}
