# ==============================================================================
# zoo_a7.R — Item 11: offset() and weights() (incl. scale = TRUE & combined).
# ==============================================================================

.g_a7_pois_off_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  off <- log(runif(N, 0.5, 3.0))
  mu <- exp(0.4 + 0.6 * x1 + off)
  data.frame(y = rpois(N, lambda = mu), x1 = x1, off = off)
}

.g_a7_gauss_wt_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  w <- runif(N, 0.5, 2.0)
  y <- 0.5 + 0.8 * x1 + rnorm(N, 0, 0.7)
  data.frame(y = y, x1 = x1, w = w)
}

.g_a7_pois_ow_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  off <- log(runif(N, 0.5, 2.5))
  w <- runif(N, 0.5, 2.0)
  mu <- exp(0.3 + 0.5 * x1 + off)
  data.frame(y = rpois(N, lambda = mu), x1 = x1, off = off, w = w)
}

zoo_a7 <- function() {
  list(
    list(
      name = "a46_poisson_offset",
      tier = "A",
      family = poisson(),
      formula = bf(y ~ x1 + offset(off)),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a7_pois_off_data,
      notes = "Item 11: poisson(log) with offset()"
    ),
    list(
      name = "a47_gaussian_weights",
      tier = "A",
      family = gaussian(),
      formula = bf(y | weights(w) ~ x1),
      prior = NULL,
      N_default = 200L,
      sbc = FALSE,
      data_fn = .g_a7_gauss_wt_data,
      notes = "Item 11: gaussian(identity) with observation weights()"
    ),
    list(
      name = "a48_poisson_offset_weights",
      tier = "A",
      family = poisson(),
      formula = bf(y | weights(w, scale = TRUE) ~ x1 + offset(off)),
      prior = NULL,
      N_default = 200L,
      sbc = FALSE,
      data_fn = .g_a7_pois_ow_data,
      notes = "Item 11: poisson(log) with offset() + weights(scale = TRUE)"
    )
  )
}
