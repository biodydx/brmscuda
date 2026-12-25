# ==============================================================================
# Model Zoo — Tier B, Group B8 (Item 26: rate(), subset()).
# ==============================================================================

.zoo_b8_data_rate_pois <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  denom <- runif(N, 0.5, 4.0)
  mu <- exp(0.3 + 0.5 * x1 - 0.3 * x2) * denom
  y <- rpois(N, mu)
  data.frame(y = y, x1 = x1, x2 = x2, denom = denom)
}

.zoo_b8_data_rate_nb <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  denom <- runif(N, 0.5, 4.0)
  shape <- 2.5
  mu <- exp(0.4 + 0.5 * x1 - 0.3 * x2) * denom
  y <- rnbinom(N, size = shape * denom, mu = mu)
  data.frame(y = y, x1 = x1, x2 = x2, denom = denom)
}

.zoo_b8_data_subset_gauss <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  sub <- rep(c(TRUE, TRUE, FALSE), length.out = N)
  y <- rnorm(N, 1.0 + 0.7 * x1 - 0.5 * x2, 0.8)
  data.frame(y = y, x1 = x1, x2 = x2, sub = sub)
}

.zoo_b8_data_rate_subset_re <- function(seed, N) {
  set.seed(seed)
  G <- 8L
  g <- factor(rep(seq_len(G), length.out = N))
  u <- rnorm(G, 0, 0.4)
  x1 <- rnorm(N)
  denom <- runif(N, 0.5, 3.5)
  sub <- rep(c(TRUE, TRUE, TRUE, FALSE), length.out = N)
  mu <- exp(0.2 + 0.5 * x1 + u[as.integer(g)]) * denom
  y <- rpois(N, mu)
  data.frame(y = y, x1 = x1, g = g, denom = denom, sub = sub)
}

zoo_b8_rate_subset <- function() {
  list(
    list(
      name = "b43_rate_poisson",
      tier = "B",
      sbc = TRUE,
      formula = y | rate(denom) ~ x1 + x2,
      family = stats::poisson(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0, 1.5), class = Intercept)
      ),
      data_fn = .zoo_b8_data_rate_pois,
      N_default = 120L,
      notes = "poisson(log) with rate(denom)"
    ),
    list(
      name = "b44_rate_negbinomial",
      tier = "B",
      sbc = FALSE,
      formula = y | rate(denom) ~ x1 + x2,
      family = brms::negbinomial(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(gamma(2, 0.5), class = shape)
      ),
      data_fn = .zoo_b8_data_rate_nb,
      N_default = 150L,
      notes = "negbinomial(log) with rate(denom) (mu + log_denom, shape .* denom)"
    ),
    list(
      name = "b45_subset_gaussian",
      tier = "B",
      sbc = FALSE,
      formula = y | subset(sub) ~ x1 + x2,
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma)
      ),
      data_fn = .zoo_b8_data_subset_gauss,
      N_default = 150L,
      notes = "gaussian(identity) with subset(sub)"
    ),
    list(
      name = "b46_rate_subset_poisson",
      tier = "B",
      sbc = FALSE,
      formula = y | rate(denom) + subset(sub) ~ x1 + (1 | g),
      family = stats::poisson(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(exponential(2), class = sd)
      ),
      data_fn = .zoo_b8_data_rate_subset_re,
      N_default = 160L,
      notes = "poisson(log) with rate(denom) + subset(sub) + (1|g)"
    )
  )
}
