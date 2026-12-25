# ==============================================================================
# Model Zoo — Tier C, Group C7 (Item 35: mixture() of supported families).
# ==============================================================================

.zoo_c7_data_mix2_gauss <- function(seed, N) {
  set.seed(seed)
  x <- rnorm(N)
  z <- rbinom(N, 1, 0.4)
  y <- ifelse(z == 0, -2.0 + 0.5 * x + rnorm(N, 0, 0.7),
                       2.2 - 0.4 * x + rnorm(N, 0, 0.8))
  data.frame(y = y, x = x)
}

.zoo_c7_data_mix3_gauss <- function(seed, N) {
  set.seed(seed)
  x <- rnorm(N)
  z <- sample.int(3L, N, replace = TRUE, prob = c(0.3, 0.4, 0.3))
  mu <- ifelse(z == 1L, -3.2 + 0.4 * x,
        ifelse(z == 2L,  0.0 + 0.6 * x,
                         3.4 - 0.5 * x))
  sig <- ifelse(z == 1L, 0.6, ifelse(z == 2L, 0.7, 0.65))
  y <- rnorm(N, mu, sig)
  data.frame(y = y, x = x)
}

.zoo_c7_data_mix2_pois <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  z <- rbinom(N, 1, 0.45)
  eta <- ifelse(z == 0, 0.6 + 0.8 * x1, 2.2 - 0.8 * x2)
  y <- rpois(N, exp(eta))
  data.frame(y = y, x1 = x1, x2 = x2)
}

.zoo_c7_data_mix2_het <- function(seed, N) {
  set.seed(seed)
  z <- rbinom(N, 1, 0.45)
  y <- ifelse(z == 0, rnorm(N, -2.5, 0.7),
                       2.5 + 0.8 * rt(N, df = 5))
  data.frame(y = y)
}

zoo_c7_mixture <- function() {
  list(
    list(
      name = "c34_mix2_gauss_ordered",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(y ~ x),
      family = brms::mixture(stats::gaussian(), stats::gaussian()),
      prior = c(
        brms::prior(normal(-2, 1), class = Intercept, dpar = mu1),
        brms::prior(normal(2, 1), class = Intercept, dpar = mu2),
        brms::prior(normal(0, 1), class = b, dpar = mu1),
        brms::prior(normal(0, 1), class = b, dpar = mu2),
        brms::prior(exponential(1), class = sigma1),
        brms::prior(exponential(1), class = sigma2),
        brms::prior(dirichlet(2, 2), class = theta)
      ),
      data_fn = .zoo_c7_data_mix2_gauss,
      N_default = 160L,
      notes = "2-component Gaussian mixture with ordered intercepts and dirichlet(2,2) theta"
    ),
    list(
      name = "c35_mix3_gauss_ordered",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(y ~ x),
      family = brms::mixture(stats::gaussian(), stats::gaussian(), stats::gaussian()),
      prior = c(
        brms::prior(normal(-3, 1), class = Intercept, dpar = mu1),
        brms::prior(normal(0, 1), class = Intercept, dpar = mu2),
        brms::prior(normal(3, 1), class = Intercept, dpar = mu3),
        brms::prior(normal(0, 1), class = b, dpar = mu1),
        brms::prior(normal(0, 1), class = b, dpar = mu2),
        brms::prior(normal(0, 1), class = b, dpar = mu3),
        brms::prior(exponential(1), class = sigma1),
        brms::prior(exponential(1), class = sigma2),
        brms::prior(exponential(1), class = sigma3),
        brms::prior(dirichlet(2, 2, 2), class = theta)
      ),
      data_fn = .zoo_c7_data_mix3_gauss,
      N_default = 240L,
      notes = "3-component Gaussian mixture with ordered[3] intercepts and 3-simplex theta"
    ),
    list(
      name = "c36_mix2_pois_distinct",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(y ~ 1, mu1 ~ x1, mu2 ~ x2),
      family = brms::mixture(stats::poisson(), stats::poisson()),
      prior = c(
        brms::prior(normal(0.6, 0.5), class = Intercept, dpar = mu1),
        brms::prior(normal(2.2, 0.5), class = Intercept, dpar = mu2),
        brms::prior(normal(0.8, 0.5), class = b, dpar = mu1),
        brms::prior(normal(-0.8, 0.5), class = b, dpar = mu2),
        brms::prior(dirichlet(2, 2), class = theta)
      ),
      data_fn = .zoo_c7_data_mix2_pois,
      N_default = 180L,
      notes = "2-component Poisson mixture with ordered intercepts and distinct predictors mu1 ~ x1, mu2 ~ x2"
    ),
    list(
      name = "c37_mix2_gauss_student",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(y ~ 1),
      family = brms::mixture(stats::gaussian(), brms::student()),
      prior = c(
        brms::prior(normal(-2.5, 0.6), class = Intercept, dpar = mu1),
        brms::prior(normal(2.5, 0.6), class = Intercept, dpar = mu2),
        brms::prior(exponential(1), class = sigma1),
        brms::prior(exponential(1), class = sigma2),
        brms::prior(gamma(3, 0.2), class = nu2),
        brms::prior(dirichlet(2, 2), class = theta)
      ),
      data_fn = .zoo_c7_data_mix2_het,
      N_default = 180L,
      notes = "Heterogeneous mixture(gaussian, student) intercept-only (Kc = 0)"
    )
  )
}
