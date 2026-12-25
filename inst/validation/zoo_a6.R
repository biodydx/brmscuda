# ==============================================================================
# zoo_a6.R — Item 10: Poisson non-log links:
#   poisson(identity) [positive-domain eta > 0] and poisson(sqrt) [mu = eta^2].
# ==============================================================================

.g_a6_pois_id_data <- function(seed, N) {
  set.seed(seed)
  x1 <- runif(N, -0.5, 0.5)
  lambda <- 2.5 + 0.8 * x1
  data.frame(y = rpois(N, lambda = lambda), x1 = x1)
}

.g_a6_pois_sqrt_data <- function(seed, N) {
  set.seed(seed)
  x1 <- runif(N, -0.5, 0.5)
  eta <- 2.0 + 0.6 * x1
  data.frame(y = rpois(N, lambda = eta^2), x1 = x1)
}

zoo_a6 <- function() {
  list(
    list(
      name = "a44_poisson_id",
      tier = "A",
      family = brms::brmsfamily("poisson", "identity"),
      formula = bf(y ~ x1),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a6_pois_id_data,
      notes = "Item 10: poisson(identity), positive-domain eta > 0"
    ),
    list(
      name = "a45_poisson_sqrt",
      tier = "A",
      family = brms::brmsfamily("poisson", "sqrt"),
      formula = bf(y ~ x1),
      prior = c(
        brms::prior_string("normal(2, 0.5)", class = "Intercept", lb = 1),
        brms::prior_string("normal(0.6, 0.5)", class = "b")
      ),
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a6_pois_sqrt_data,
      notes = "Item 10: poisson(sqrt), mu = square(eta), lb=1 on Intercept keeps eta > 0 across init/posterior"
    )
  )
}
