# ==============================================================================
# zoo_a5.R — Item 9c: Gamma non-log links:
#   Gamma(inverse) and Gamma(identity) (positive-domain eta > 0).
# ==============================================================================

.g_a5_gamma_inv_data <- function(seed, N) {
  set.seed(seed)
  x1 <- runif(N, -0.5, 0.5)
  eta <- 2.0 + 0.6 * x1
  shape <- 4.0
  data.frame(y = rgamma(N, shape = shape, rate = shape * eta), x1 = x1)
}

.g_a5_gamma_id_data <- function(seed, N) {
  set.seed(seed)
  x1 <- runif(N, -0.5, 0.5)
  eta <- 2.0 + 0.6 * x1
  shape <- 4.0
  data.frame(y = rgamma(N, shape = shape, rate = shape / eta), x1 = x1)
}

zoo_a5 <- function() {
  list(
    list(
      name = "a42_gamma_inv",
      tier = "A",
      family = brms::brmsfamily("gamma", "inverse"),
      formula = bf(y ~ x1),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a5_gamma_inv_data,
      notes = "Item 9c: gamma(inverse), rate = shape * eta, positive-domain eta > 0"
    ),
    list(
      name = "a43_gamma_id",
      tier = "A",
      family = brms::brmsfamily("gamma", "identity"),
      formula = bf(y ~ x1),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a5_gamma_id_data,
      notes = "Item 9c: gamma(identity), rate = shape / eta, positive-domain eta > 0"
    )
  )
}
