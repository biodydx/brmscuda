# ==============================================================================
# Model Zoo — Tier B, Group B7 (Item 25: hurdle_*, zero_inflated_*,
# zero_one_inflated_beta — both scalar and distributional hu/zi/zoi/coi).
# ==============================================================================

.zoo_b7_data_hpois <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  hu <- 0.30
  mu <- exp(0.8 + 0.5 * x1 - 0.3 * x2)
  y <- integer(N)
  is_z <- rbinom(N, 1L, hu) == 1L
  for (i in which(!is_z)) {
    v <- 0L
    while (v == 0L) v <- rpois(1L, mu[i])
    y[i] <- v
  }
  data.frame(y = y, x1 = x1, x2 = x2)
}

.zoo_b7_data_hpois_dpar <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  hu <- plogis(-0.5 + 0.8 * x2)
  mu <- exp(0.8 + 0.5 * x1)
  y <- integer(N)
  is_z <- rbinom(N, 1L, hu) == 1L
  for (i in which(!is_z)) {
    v <- 0L
    while (v == 0L) v <- rpois(1L, mu[i])
    y[i] <- v
  }
  data.frame(y = y, x1 = x1, x2 = x2)
}

.zoo_b7_data_hnb <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  hu <- 0.25; shape <- 3.0
  mu <- exp(1.0 + 0.5 * x1 - 0.3 * x2)
  y <- integer(N)
  is_z <- rbinom(N, 1L, hu) == 1L
  for (i in which(!is_z)) {
    v <- 0L
    while (v == 0L) v <- rnbinom(1L, size = shape, mu = mu[i])
    y[i] <- v
  }
  data.frame(y = y, x1 = x1, x2 = x2)
}

.zoo_b7_data_hgamma <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  hu <- 0.25; shape <- 4.0
  mu <- exp(0.6 + 0.4 * x1 - 0.25 * x2)
  is_z <- rbinom(N, 1L, hu) == 1L
  y <- ifelse(is_z, 0.0, rgamma(N, shape = shape, rate = shape / mu))
  data.frame(y = y, x1 = x1, x2 = x2)
}

.zoo_b7_data_hlnorm <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  hu <- 0.25; sigma <- 0.5
  mu <- 0.5 + 0.4 * x1 - 0.3 * x2
  is_z <- rbinom(N, 1L, hu) == 1L
  y <- ifelse(is_z, 0.0, rlnorm(N, meanlog = mu, sdlog = sigma))
  data.frame(y = y, x1 = x1, x2 = x2)
}

.zoo_b7_data_zip <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  zi <- 0.30
  mu <- exp(0.8 + 0.5 * x1 - 0.3 * x2)
  is_z <- rbinom(N, 1L, zi) == 1L
  y <- ifelse(is_z, 0L, rpois(N, mu))
  data.frame(y = y, x1 = x1, x2 = x2)
}

.zoo_b7_data_zip_dpar <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  zi <- plogis(-0.4 + 0.9 * x2)
  mu <- exp(0.9 + 0.5 * x1)
  is_z <- rbinom(N, 1L, zi) == 1L
  y <- ifelse(is_z, 0L, rpois(N, mu))
  data.frame(y = y, x1 = x1, x2 = x2)
}

.zoo_b7_data_zinb <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  zi <- 0.25; shape <- 3.5
  mu <- exp(1.0 + 0.5 * x1 - 0.3 * x2)
  is_z <- rbinom(N, 1L, zi) == 1L
  y <- ifelse(is_z, 0L, rnbinom(N, size = shape, mu = mu))
  data.frame(y = y, x1 = x1, x2 = x2)
}

.zoo_b7_data_zib <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  zi <- 0.25; phi <- 8.0
  mu <- plogis(0.2 + 0.6 * x1 - 0.4 * x2)
  is_z <- rbinom(N, 1L, zi) == 1L
  yb <- pmin(pmax(rbeta(N, mu * phi, (1 - mu) * phi), 1e-4), 1 - 1e-4)
  y <- ifelse(is_z, 0.0, yb)
  data.frame(y = y, x1 = x1, x2 = x2)
}

.zoo_b7_data_zoib <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  zoi <- 0.30; coi <- 0.45; phi <- 8.0
  mu <- plogis(0.2 + 0.6 * x1 - 0.4 * x2)
  is_zo <- rbinom(N, 1L, zoi) == 1L
  is_one <- rbinom(N, 1L, coi) == 1L
  yb <- pmin(pmax(rbeta(N, mu * phi, (1 - mu) * phi), 1e-4), 1 - 1e-4)
  y <- ifelse(is_zo, ifelse(is_one, 1.0, 0.0), yb)
  data.frame(y = y, x1 = x1, x2 = x2)
}

zoo_b7_zihurdle <- function() {
  list(
    list(
      name = "b33_hurdle_poisson",
      tier = "B",
      sbc = TRUE,
      formula = y ~ x1 + x2,
      family = brms::hurdle_poisson(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(beta(2, 2), class = hu)
      ),
      data_fn = .zoo_b7_data_hpois,
      N_default = 150L,
      notes = "hurdle_poisson(log) with scalar hu"
    ),
    list(
      name = "b34_hurdle_poisson_dpar",
      tier = "B",
      sbc = FALSE,
      formula = brms::bf(y ~ x1, hu ~ x2),
      family = brms::hurdle_poisson(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(normal(0, 1), class = b, dpar = hu)
      ),
      data_fn = .zoo_b7_data_hpois_dpar,
      N_default = 180L,
      notes = "hurdle_poisson(log) with distributional hu ~ x2 (default logistic(0,1) Intercept_hu)"
    ),
    list(
      name = "b35_hurdle_negbinomial",
      tier = "B",
      sbc = FALSE,
      formula = y ~ x1 + x2,
      family = brms::hurdle_negbinomial(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(gamma(2, 0.5), class = shape),
        brms::prior(beta(2, 2), class = hu)
      ),
      data_fn = .zoo_b7_data_hnb,
      N_default = 180L,
      notes = "hurdle_negbinomial(log) with shape + hu"
    ),
    list(
      name = "b36_hurdle_gamma",
      tier = "B",
      sbc = FALSE,
      formula = y ~ x1 + x2,
      family = brms::hurdle_gamma(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(gamma(2, 0.5), class = shape),
        brms::prior(beta(2, 2), class = hu)
      ),
      data_fn = .zoo_b7_data_hgamma,
      N_default = 150L,
      notes = "hurdle_gamma(log) with shape + hu"
    ),
    list(
      name = "b37_hurdle_lognormal",
      tier = "B",
      sbc = FALSE,
      formula = y ~ x1 + x2,
      family = brms::hurdle_lognormal(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(exponential(2), class = sigma),
        brms::prior(beta(2, 2), class = hu)
      ),
      data_fn = .zoo_b7_data_hlnorm,
      N_default = 150L,
      notes = "hurdle_lognormal(identity) with sigma + hu"
    ),
    list(
      name = "b38_zero_inflated_poisson",
      tier = "B",
      sbc = TRUE,
      formula = y ~ x1 + x2,
      family = brms::zero_inflated_poisson(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(beta(2, 2), class = zi)
      ),
      data_fn = .zoo_b7_data_zip,
      N_default = 150L,
      notes = "zero_inflated_poisson(log) with scalar zi"
    ),
    list(
      name = "b39_zero_inflated_poisson_dpar",
      tier = "B",
      sbc = FALSE,
      formula = brms::bf(y ~ x1, zi ~ x2),
      family = brms::zero_inflated_poisson(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(normal(0, 1), class = b, dpar = zi)
      ),
      data_fn = .zoo_b7_data_zip_dpar,
      N_default = 180L,
      notes = "zero_inflated_poisson(log) with distributional zi ~ x2 (default logistic(0,1) Intercept_zi)"
    ),
    list(
      name = "b40_zero_inflated_negbinomial",
      tier = "B",
      sbc = FALSE,
      formula = y ~ x1 + x2,
      family = brms::zero_inflated_negbinomial(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(gamma(2, 0.5), class = shape),
        brms::prior(beta(2, 2), class = zi)
      ),
      data_fn = .zoo_b7_data_zinb,
      N_default = 180L,
      notes = "zero_inflated_negbinomial(log) with shape + zi"
    ),
    list(
      name = "b41_zero_inflated_beta",
      tier = "B",
      sbc = FALSE,
      formula = y ~ x1 + x2,
      family = brms::zero_inflated_beta(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(gamma(2, 0.25), class = phi),
        brms::prior(beta(2, 2), class = zi)
      ),
      data_fn = .zoo_b7_data_zib,
      N_default = 150L,
      notes = "zero_inflated_beta(logit) with phi + zi"
    ),
    list(
      name = "b42_zero_one_inflated_beta",
      tier = "B",
      sbc = TRUE,
      formula = y ~ x1 + x2,
      family = brms::zero_one_inflated_beta(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(gamma(2, 0.25), class = phi),
        brms::prior(beta(2, 2), class = zoi),
        brms::prior(beta(2, 2), class = coi)
      ),
      data_fn = .zoo_b7_data_zoib,
      N_default = 150L,
      notes = "zero_one_inflated_beta(logit) with phi + zoi + coi"
    )
  )
}
