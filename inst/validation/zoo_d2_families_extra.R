# ==============================================================================
# Model Zoo — Tier D, Group D2 (Item 37: Extra families: asym_laplace,
# frechet, inverse.gaussian, beta_binomial, exgaussian).
# ==============================================================================

.zoo_d2_data_asym_laplace <- function(seed, N) {
  set.seed(seed)
  x <- rnorm(N)
  q <- 0.35
  u <- runif(N)
  eps <- ifelse(u < q, log(u / q) / (1 - q), -log((1 - u) / (1 - q)) / q)
  y <- 1.0 + 0.8 * x + 0.6 * eps
  data.frame(y = y, x = x)
}

.zoo_d2_data_frechet <- function(seed, N) {
  set.seed(seed)
  x <- runif(N, -0.5, 0.5)
  nu <- 4.0
  mu <- exp(1.5 + 0.4 * x)
  s <- mu / gamma(1 - 1 / nu)
  y <- s * (-log(runif(N)))^(-1 / nu)
  data.frame(y = y, x = x)
}

.zoo_d2_data_invgauss <- function(seed, N) {
  set.seed(seed)
  x <- rnorm(N)
  mu <- exp(0.6 + 0.4 * x)
  lam <- 5.0
  # Michael-Schucany-Haas inverse Gaussian sampler
  v <- rnorm(N)^2
  w <- mu + (mu^2 * v) / (2 * lam) - (mu / (2 * lam)) * sqrt(4 * mu * lam * v + mu^2 * v^2)
  z <- runif(N)
  y <- ifelse(z <= mu / (mu + w), w, mu^2 / w)
  data.frame(y = y, x = x)
}

.zoo_d2_data_betabinom <- function(seed, N) {
  set.seed(seed)
  x <- rnorm(N)
  tr <- sample(10L:20L, N, replace = TRUE)
  mu <- plogis(0.3 + 0.7 * x)
  phi <- 6.0
  p <- rbeta(N, mu * phi, (1 - mu) * phi)
  y <- rbinom(N, tr, p)
  data.frame(y = y, tr = tr, x = x)
}

.zoo_d2_data_exgauss <- function(seed, N) {
  set.seed(seed)
  x <- rnorm(N)
  mu <- 2.0 + 0.7 * x
  beta <- 0.8
  sig <- 0.5
  y <- rnorm(N, mu - beta, sig) + rexp(N, rate = 1 / beta)
  data.frame(y = y, x = x)
}

zoo_d2_families_extra <- function() {
  list(
    list(
      name = "d05_asym_laplace_id",
      tier = "D",
      sbc = FALSE,
      formula = brms::bf(y ~ x),
      family = brms::asym_laplace(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma),
        brms::prior(beta(2, 2), class = quantile)
      ),
      data_fn = .zoo_d2_data_asym_laplace,
      N_default = 160L,
      notes = "asym_laplace(identity) quantile regression with estimated quantile"
    ),
    list(
      name = "d06_frechet_log",
      tier = "D",
      sbc = FALSE,
      formula = brms::bf(y ~ x),
      family = brms::frechet(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0.5, 1), class = Intercept),
        brms::prior(gamma(3, 0.5), class = nu)
      ),
      data_fn = .zoo_d2_data_frechet,
      N_default = 160L,
      notes = "frechet(log) with nu > 1"
    ),
    list(
      name = "d07_invgauss_log",
      tier = "D",
      sbc = FALSE,
      formula = brms::bf(y ~ x),
      family = stats::inverse.gaussian(link = "log"),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0.5, 1), class = Intercept),
        brms::prior(gamma(2, 0.5), class = shape)
      ),
      data_fn = .zoo_d2_data_invgauss,
      N_default = 160L,
      notes = "inverse.gaussian(log) with shape > 0"
    ),
    list(
      name = "d08_beta_binomial_logit",
      tier = "D",
      sbc = FALSE,
      formula = brms::bf(y | trials(tr) ~ x),
      family = brms::beta_binomial(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(gamma(2, 0.2), class = phi)
      ),
      data_fn = .zoo_d2_data_betabinom,
      N_default = 160L,
      notes = "beta_binomial(logit) overdispersed binomial with trials()"
    ),
    list(
      name = "d09_exgaussian_id",
      tier = "D",
      sbc = FALSE,
      formula = brms::bf(y ~ x),
      family = brms::exgaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(2, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma),
        brms::prior(exponential(1), class = beta)
      ),
      data_fn = .zoo_d2_data_exgauss,
      N_default = 160L,
      notes = "exgaussian(identity) exponentially modified Gaussian (RT model)"
    )
  )
}
