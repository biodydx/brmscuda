# ==============================================================================
# Model Zoo — Tier D, Group D1 (Item 36: ar() / ma() / arma() autocorrelation).
# ==============================================================================

.zoo_d1_data_ar1 <- function(seed, N) {
  set.seed(seed)
  x <- rnorm(N)
  mu0 <- 1.0 + 0.7 * x
  y <- numeric(N)
  err <- numeric(N)
  for (n in seq_len(N)) {
    mu_n <- mu0[n] + if (n > 1L) 0.55 * err[n - 1L] else 0.0
    y[n] <- rnorm(1L, mu_n, 0.7)
    err[n] <- y[n] - mu0[n]
  }
  data.frame(y = y, x = x, t = seq_len(N))
}

.zoo_d1_data_ar2_panel <- function(seed, N) {
  set.seed(seed)
  G <- 6L
  T_per <- N %/% G
  N_use <- G * T_per
  x <- rnorm(N_use)
  g <- factor(rep(seq_len(G), each = T_per))
  tm <- rep(seq_len(T_per), times = G)
  mu0 <- 0.5 + 0.6 * x
  y <- numeric(N_use)
  err <- numeric(N_use)
  for (gg in seq_len(G)) {
    off <- (gg - 1L) * T_per
    for (k in seq_len(T_per)) {
      n <- off + k
      mu_n <- mu0[n] +
        (if (k > 1L) 0.5 * err[n - 1L] else 0.0) +
        (if (k > 2L) -0.25 * err[n - 2L] else 0.0)
      y[n] <- rnorm(1L, mu_n, 0.7)
      err[n] <- y[n] - mu0[n]
    }
  }
  data.frame(y = y, x = x, t = tm, g = g)
}

.zoo_d1_data_ma1 <- function(seed, N) {
  set.seed(seed)
  x <- rnorm(N)
  mu0 <- -0.4 + 0.8 * x
  y <- numeric(N)
  err <- numeric(N)
  for (n in seq_len(N)) {
    mu_n <- mu0[n] + if (n > 1L) 0.5 * err[n - 1L] else 0.0
    y[n] <- rnorm(1L, mu_n, 0.7)
    err[n] <- y[n] - mu_n
  }
  data.frame(y = y, x = x, t = seq_len(N))
}

.zoo_d1_data_arma11_stud <- function(seed, N) {
  set.seed(seed)
  G <- 4L
  T_per <- N %/% G
  N_use <- G * T_per
  x <- rnorm(N_use)
  g <- factor(rep(seq_len(G), each = T_per))
  tm <- rep(seq_len(T_per), times = G)
  mu0 <- 0.8 + 0.6 * x
  y <- numeric(N_use)
  err <- numeric(N_use)
  for (gg in seq_len(G)) {
    off <- (gg - 1L) * T_per
    for (k in seq_len(T_per)) {
      n <- off + k
      mu_ma <- mu0[n] + if (k > 1L) 0.35 * err[n - 1L] else 0.0
      mu_fin <- mu_ma + if (k > 1L) 0.45 * err[n - 1L] else 0.0
      y[n] <- mu_fin + 0.7 * rt(1L, df = 7)
      err[n] <- y[n] - mu_ma
    }
  }
  data.frame(y = y, x = x, t = tm, g = g)
}

zoo_d1_autocor <- function() {
  list(
    list(
      name = "d01_ar1_gaussian",
      tier = "D",
      sbc = FALSE,
      formula = brms::bf(y ~ x + ar(time = t, p = 1)),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(normal(0, 0.5), class = ar, lb = -1, ub = 1),
        brms::prior(exponential(1), class = sigma)
      ),
      data_fn = .zoo_d1_data_ar1,
      N_default = 150L,
      notes = "AR(1) Gaussian with bounded ar in [-1, 1]"
    ),
    list(
      name = "d02_ar2_panel_gaussian",
      tier = "D",
      sbc = FALSE,
      formula = brms::bf(y ~ x + ar(time = t, gr = g, p = 2)),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(normal(0, 0.5), class = ar),
        brms::prior(exponential(1), class = sigma)
      ),
      data_fn = .zoo_d1_data_ar2_panel,
      N_default = 180L,
      notes = "Panel AR(2) Gaussian grouped by gr = g"
    ),
    list(
      name = "d03_ma1_gaussian",
      tier = "D",
      sbc = FALSE,
      formula = brms::bf(y ~ x + ma(time = t, q = 1)),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(normal(0, 0.5), class = ma, lb = -1, ub = 1),
        brms::prior(exponential(1), class = sigma)
      ),
      data_fn = .zoo_d1_data_ma1,
      N_default = 150L,
      notes = "MA(1) Gaussian with bounded ma in [-1, 1]"
    ),
    list(
      name = "d04_arma11_student",
      tier = "D",
      sbc = FALSE,
      formula = brms::bf(y ~ x + arma(time = t, gr = g, p = 1, q = 1)),
      family = brms::student(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(normal(0, 0.5), class = ar, lb = -1, ub = 1),
        brms::prior(normal(0, 0.5), class = ma, lb = -1, ub = 1),
        brms::prior(exponential(1), class = sigma),
        brms::prior(gamma(3, 0.2), class = nu)
      ),
      data_fn = .zoo_d1_data_arma11_stud,
      N_default = 200L,
      notes = "Panel ARMA(1, 1) Student-t grouped by gr = g"
    )
  )
}
