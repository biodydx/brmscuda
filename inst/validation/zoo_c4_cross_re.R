# ==============================================================================
# Model Zoo — Tier C, Group C4 (Item 32: (1 | ID | g) cross-formula / cross-dpar
# correlations + general K >= 3 correlated RE).
# ==============================================================================

.zoo_c4_data_cross_zib2 <- function(seed, N) {
  set.seed(seed)
  G <- 12L
  g <- factor(rep(seq_len(G), length.out = N))
  x1 <- rnorm(N); x2 <- rnorm(N)
  z0 <- rnorm(G); z1 <- rnorm(G)
  u_mu <- 0.55 * z0
  u_zi <- 0.65 * (0.5 * z0 + sqrt(0.75) * z1)
  gi <- as.integer(g)
  mu <- plogis(0.2 + 0.6 * x1 + u_mu[gi])
  zi <- plogis(-0.7 + 0.5 * x2 + u_zi[gi])
  phi <- 10.0
  y <- ifelse(runif(N) < zi, 0.0, rbeta(N, mu * phi, (1 - mu) * phi))
  data.frame(y = y, x1 = x1, x2 = x2, g = g)
}

.zoo_c4_data_cross_hln3 <- function(seed, N) {
  set.seed(seed)
  G <- 12L
  g <- factor(rep(seq_len(G), length.out = N))
  x1 <- rnorm(N); x2 <- rnorm(N)
  Z <- matrix(rnorm(G * 3L), G, 3L)
  L <- matrix(c(1, 0.4, 0.3, 0, sqrt(0.84), 0.25, 0, 0, sqrt(1 - 0.09 - 0.0625)), 3, 3)
  U <- Z %*% t(L)
  gi <- as.integer(g)
  mu <- 0.7 + 0.45 * x1 + 0.5 * U[gi, 1L] + 0.4 * U[gi, 2L] * x1
  hu <- plogis(-0.7 + 0.5 * x2 + 0.6 * U[gi, 3L])
  y <- ifelse(runif(N) < hu, 0.0, rlnorm(N, mu, 0.45))
  data.frame(y = y, x1 = x1, x2 = x2, g = g)
}

.zoo_c4_data_k3_corr <- function(seed, N) {
  set.seed(seed)
  G <- 15L
  g <- factor(rep(seq_len(G), length.out = N))
  x1 <- rnorm(N); x2 <- rnorm(N)
  Z <- matrix(rnorm(G * 3L), G, 3L)
  L <- matrix(c(1, 0.5, -0.3, 0, sqrt(0.75), 0.3, 0, 0, sqrt(1 - 0.09 - 0.09)), 3, 3)
  U <- Z %*% t(L)
  gi <- as.integer(g)
  mu <- 1.0 + 0.6 * x1 - 0.5 * x2 +
        0.8 * U[gi, 1L] + 0.6 * U[gi, 2L] * x1 + 0.5 * U[gi, 3L] * x2
  y <- rnorm(N, mu, 0.6)
  data.frame(y = y, x1 = x1, x2 = x2, g = g)
}

.zoo_c4_data_cross_hln <- function(seed, N) {
  set.seed(seed)
  G <- 12L
  g <- factor(rep(seq_len(G), length.out = N))
  x1 <- rnorm(N); x2 <- rnorm(N)
  z0 <- rnorm(G); z1 <- rnorm(G)
  u_mu <- 0.5 * z0
  u_hu <- 0.6 * (0.5 * z0 + sqrt(0.75) * z1)
  gi <- as.integer(g)
  mu <- 0.7 + 0.4 * x1 + u_mu[gi]
  hu <- plogis(-0.7 + 0.5 * x2 + u_hu[gi])
  y <- ifelse(runif(N) < hu, 0.0, rlnorm(N, mu, 0.45))
  data.frame(y = y, x1 = x1, x2 = x2, g = g)
}

zoo_c4_cross_re <- function() {
  list(
    list(
      name = "c20_cross_re_id_zib",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(y ~ x1 + (1 | ID | g), zi ~ x2 + (1 | ID | g)),
      family = brms::zero_inflated_beta(),
      prior = c(
        brms::prior(normal(0, 1.5), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(gamma(3, 0.3), class = phi),
        brms::prior(normal(0, 1.5), class = b, dpar = zi),
        brms::prior(logistic(0, 1), class = Intercept, dpar = zi),
        brms::prior(exponential(2), class = sd),
        brms::prior(exponential(2), class = sd, dpar = zi),
        brms::prior(lkj(2), class = cor)
      ),
      data_fn = .zoo_c4_data_cross_zib2,
      N_default = 240L,
      notes = "zero_inflated_beta with cross-dpar correlated RE (1 | ID | g) on mu & zi"
    ),
    list(
      name = "c21_cross_re_id_k3",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(y ~ x1 + (1 + x1 | ID | g), hu ~ x2 + (1 | ID | g)),
      family = brms::hurdle_lognormal(),
      prior = c(
        brms::prior(normal(0, 1.5), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(exponential(2), class = sigma),
        brms::prior(normal(0, 1.5), class = b, dpar = hu),
        brms::prior(logistic(0, 1), class = Intercept, dpar = hu),
        brms::prior(exponential(2), class = sd),
        brms::prior(exponential(3), class = sd, dpar = hu),
        brms::prior(lkj(2), class = cor)
      ),
      data_fn = .zoo_c4_data_cross_hln3,
      N_default = 240L,
      notes = "hurdle_lognormal K=3 cross-dpar correlated RE with distinct mu/hu sd priors"
    ),
    list(
      name = "c22_re_corr_k3_gauss",
      tier = "C",
      sbc = FALSE,
      formula = y ~ x1 + x2 + (1 + x1 + x2 | g),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma),
        brms::prior(exponential(2), class = sd),
        brms::prior(lkj(2), class = cor)
      ),
      data_fn = .zoo_c4_data_k3_corr,
      N_default = 240L,
      notes = "gaussian(identity) K=3 correlated random intercept + 2 slopes (1 + x1 + x2 | g)"
    ),
    list(
      name = "c23_re_dpar_uncor",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(y ~ x1 + (1 | g), hu ~ x2 + (1 | g)),
      family = brms::hurdle_lognormal(),
      prior = c(
        brms::prior(normal(0, 1.5), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(exponential(2), class = sigma),
        brms::prior(normal(0, 1.5), class = b, dpar = hu),
        brms::prior(logistic(0, 1), class = Intercept, dpar = hu),
        brms::prior(exponential(2), class = sd),
        brms::prior(exponential(3), class = sd, dpar = hu)
      ),
      data_fn = .zoo_c4_data_cross_hln,
      N_default = 240L,
      notes = "hurdle_lognormal with separate diagonal RE terms on mu and hu"
    ),
    list(
      name = "c24_cross_re_id_hln",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(y ~ x1 + (1 | ID | g), hu ~ x2 + (1 | ID | g)),
      family = brms::hurdle_lognormal(),
      prior = c(
        brms::prior(normal(0, 1.5), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(exponential(2), class = sigma),
        brms::prior(normal(0, 1.5), class = b, dpar = hu),
        brms::prior(logistic(0, 1), class = Intercept, dpar = hu),
        brms::prior(exponential(2), class = sd),
        brms::prior(exponential(2), class = sd, dpar = hu),
        brms::prior(lkj(2), class = cor)
      ),
      data_fn = .zoo_c4_data_cross_hln,
      N_default = 240L,
      notes = "hurdle_lognormal cross-dpar (1 | ID | g) on mu & hu (dpar2 RE in posterior_epred)"
    )
  )
}
