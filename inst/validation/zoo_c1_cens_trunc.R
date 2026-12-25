# ==============================================================================
# Model Zoo — Tier C, Group C1 (Item 29: cens() + trunc()).
# ==============================================================================

.zoo_c1_data_cens_gauss <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  y_true <- rnorm(N, 1.5 + 0.7 * x1 - 0.5 * x2, 0.9)
  cens <- ifelse(y_true > 2.5, 1L, ifelse(y_true < 0.3, -1L, 0L))
  y <- pmin(pmax(y_true, 0.3), 2.5)
  data.frame(y = y, x1 = x1, x2 = x2, cens = cens)
}

.zoo_c1_data_cens_int <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  y_true <- rnorm(N, 1.5 + 0.7 * x1 - 0.5 * x2, 0.9)
  cens <- integer(N); y <- y_true; y2 <- y_true
  # ~20% right, ~15% left, ~20% interval
  is_r <- y_true > 2.5
  is_l <- y_true < 0.2
  is_i <- !is_r & !is_l & (seq_len(N) %% 4L == 0L)
  cens[is_r] <- 1L; y[is_r] <- 2.5
  cens[is_l] <- -1L; y[is_l] <- 0.2
  cens[is_i] <- 2L; y[is_i] <- floor(y_true[is_i] * 2) / 2; y2[is_i] <- y[is_i] + 0.5
  data.frame(y = y, y2 = y2, x1 = x1, x2 = x2, cens = cens)
}

.zoo_c1_data_cens_weib <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N, 0, 0.5); x2 <- rnorm(N, 0, 0.5)
  shape <- 2.2
  mu <- exp(0.3 + 0.5 * x1 - 0.4 * x2)
  y_true <- rweibull(N, shape = shape, scale = mu / gamma(1 + 1 / shape))
  c_time <- 1.9
  cens <- ifelse(y_true > c_time, 1L, 0L)
  y <- pmin(y_true, c_time)
  data.frame(y = y, x1 = x1, x2 = x2, cens = cens)
}

.zoo_c1_data_cens_lnorm <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  y_true <- rlnorm(N, meanlog = 0.5 + 0.4 * x1 - 0.3 * x2, sdlog = 0.5)
  cens <- ifelse(y_true > 2.8, 1L, ifelse(y_true < 0.7, -1L, 0L))
  y <- pmin(pmax(y_true, 0.7), 2.8)
  data.frame(y = y, x1 = x1, x2 = x2, cens = cens)
}

.zoo_c1_data_trunc_gauss <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  mu <- 2.2 + 0.6 * x1 - 0.5 * x2
  y <- numeric(N)
  for (i in seq_len(N)) {
    v <- -1
    while (v <= 0 || v >= 5) v <- rnorm(1L, mu[i], 1.1)
    y[i] <- v
  }
  data.frame(y = y, x1 = x1, x2 = x2)
}

.zoo_c1_data_trunc_pois <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  lam <- exp(1.2 + 0.35 * x1 - 0.25 * x2)
  y <- integer(N)
  for (i in seq_len(N)) {
    v <- 0L
    while (v < 1L || v > 10L) v <- rpois(1L, lam[i])
    y[i] <- v
  }
  data.frame(y = y, x1 = x1, x2 = x2)
}

.zoo_c1_data_cens_trunc <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  mu <- 1.8 + 0.6 * x1
  y_true <- numeric(N)
  for (i in seq_len(N)) {
    v <- -1
    while (v <= 0) v <- rnorm(1L, mu[i], 0.9)
    y_true[i] <- v
  }
  cens <- ifelse(y_true > 2.8, 1L, 0L)
  y <- pmin(y_true, 2.8)
  data.frame(y = y, x1 = x1, cens = cens)
}

zoo_c1_cens_trunc <- function() {
  list(
    list(
      name = "c01_cens_gaussian",
      tier = "C",
      sbc = FALSE,
      formula = y | cens(cens) ~ x1 + x2,
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma)
      ),
      data_fn = .zoo_c1_data_cens_gauss,
      N_default = 150L,
      notes = "gaussian(identity) with left + right censoring"
    ),
    list(
      name = "c02_cens_interval_gaussian",
      tier = "C",
      sbc = FALSE,
      formula = y | cens(cens, y2) ~ x1 + x2,
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma)
      ),
      data_fn = .zoo_c1_data_cens_int,
      N_default = 150L,
      notes = "gaussian(identity) with left, right, and interval censoring (rcens)"
    ),
    list(
      name = "c03_cens_weibull",
      tier = "C",
      sbc = FALSE,
      formula = y | cens(cens) ~ x1 + x2,
      family = brms::weibull(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(gamma(3, 1), class = shape)
      ),
      data_fn = .zoo_c1_data_cens_weib,
      N_default = 150L,
      notes = "weibull(log) survival model with right censoring"
    ),
    list(
      name = "c04_cens_lognormal",
      tier = "C",
      sbc = FALSE,
      formula = y | cens(cens) ~ x1 + x2,
      family = brms::lognormal(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(exponential(2), class = sigma)
      ),
      data_fn = .zoo_c1_data_cens_lnorm,
      N_default = 150L,
      notes = "lognormal(identity) with left + right censoring"
    ),
    list(
      name = "c05_trunc_gaussian_lub",
      tier = "C",
      sbc = FALSE,
      formula = y | trunc(lb = 0, ub = 5) ~ x1 + x2,
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(2, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma)
      ),
      data_fn = .zoo_c1_data_trunc_gauss,
      N_default = 150L,
      notes = "gaussian(identity) with two-sided truncation [0, 5]"
    ),
    list(
      name = "c06_trunc_poisson_lub",
      tier = "C",
      sbc = FALSE,
      formula = y | trunc(lb = 1, ub = 10) ~ x1 + x2,
      family = stats::poisson(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(1, 1), class = Intercept)
      ),
      data_fn = .zoo_c1_data_trunc_pois,
      N_default = 150L,
      notes = "poisson(log) with two-sided truncation [1, 10] (incomplete gamma lcdf)"
    ),
    list(
      name = "c07_cens_trunc_gaussian",
      tier = "C",
      sbc = FALSE,
      formula = y | cens(cens) + trunc(lb = 0) ~ x1,
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(1.5, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma)
      ),
      data_fn = .zoo_c1_data_cens_trunc,
      N_default = 150L,
      notes = "gaussian(identity) with combined right censoring and lower truncation lb = 0"
    )
  )
}
