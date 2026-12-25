# ==============================================================================
# Model Zoo — Tier C, Group C6 (Item 34: nl = TRUE, restricted op set).
# ==============================================================================

.zoo_c6_data_exp_decay <- function(seed, N) {
  set.seed(seed)
  x <- seq(0, 3, length.out = N)
  y <- 2.5 * exp(-0.6 * x) + rnorm(N, 0, 0.25)
  data.frame(y = y, x = x)
}

.zoo_c6_data_logistic <- function(seed, N) {
  set.seed(seed)
  x <- seq(-2, 5, length.out = N)
  z <- rnorm(N)
  a <- 2.2 + 0.5 * z
  mu <- a / (1 + exp(-1.2 * (x - 1.5)))
  y <- mu + rnorm(N, 0, 0.25)
  data.frame(y = y, x = x, z = z)
}

.zoo_c6_data_re_sqrt <- function(seed, N) {
  set.seed(seed)
  G <- 8L
  g <- factor(rep(seq_len(G), length.out = N))
  x <- seq(0.1, 1.5, length.out = N)
  w <- runif(N, 0.4, 3.0)
  u_a <- rnorm(G, 0, 0.4)
  a <- 2.2 + u_a[as.integer(g)]
  mu <- a * exp(-0.5 * x) + 0.5 * sqrt(w)
  y <- mu + rnorm(N, 0, 0.25)
  data.frame(y = y, x = x, w = w, g = g)
}

.zoo_c6_data_pois_pow <- function(seed, N) {
  set.seed(seed)
  x <- seq(0.3, 2.5, length.out = N)
  z <- rnorm(N)
  a <- 1.1 + 0.3 * z
  eta <- a * (x ^ 0.55)
  y <- rpois(N, exp(eta))
  data.frame(y = y, x = x, z = z)
}

.zoo_c6_data_corr_invlogit <- function(seed, N) {
  set.seed(seed)
  G <- 10L
  g <- factor(rep(seq_len(G), length.out = N))
  x <- seq(-3, 3, length.out = N)
  z1 <- rnorm(G); z2 <- rnorm(G)
  u_a <- 0.35 * z1
  u_b <- 0.40 * (0.5 * z1 + sqrt(0.75) * z2)
  a <- 0.5 + u_a[as.integer(g)]
  b <- 2.0 + u_b[as.integer(g)]
  mu <- a + b * plogis(1.2 * x)
  y <- mu + rnorm(N, 0, 0.25)
  data.frame(y = y, x = x, g = g)
}

zoo_c6_nl <- function() {
  list(
    list(
      name = "c29_nl_exp_decay",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(y ~ a * exp(b * x), a + b ~ 1, nl = TRUE),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(2, 1), nlpar = a),
        brms::prior(normal(-0.5, 1), nlpar = b),
        brms::prior(exponential(1), class = sigma)
      ),
      data_fn = .zoo_c6_data_exp_decay,
      N_default = 120L,
      notes = "nl = TRUE exponential decay: y ~ a * exp(b * x)"
    ),
    list(
      name = "c30_nl_logistic_growth",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(y ~ a / (1 + exp(-b * (x - c))),
                         a ~ 1 + z, b ~ 1, c ~ 1, nl = TRUE),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(2, 1), nlpar = a, coef = Intercept),
        brms::prior(normal(0, 1), nlpar = a, coef = z),
        brms::prior(normal(1, 0.5), nlpar = b, lb = 0),
        brms::prior(normal(1.5, 1), nlpar = c),
        brms::prior(exponential(1), class = sigma)
      ),
      data_fn = .zoo_c6_data_logistic,
      N_default = 150L,
      notes = "nl = TRUE 3-param logistic growth with covariate on a and bounded b"
    ),
    list(
      name = "c31_nl_re_sqrt",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(y ~ a * exp(b * x) + c * sqrt(w),
                         a ~ 1 + (1 | g), b + c ~ 1, nl = TRUE),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(2, 1), nlpar = a, lb = 0),
        brms::prior(normal(-0.5, 1), nlpar = b),
        brms::prior(normal(0.5, 1), nlpar = c),
        brms::prior(exponential(2), class = sd, nlpar = a),
        brms::prior(exponential(1), class = sigma)
      ),
      data_fn = .zoo_c6_data_re_sqrt,
      N_default = 160L,
      notes = "nl = TRUE with RE on nlpar a, lower bound, 2 covariates, sqrt()"
    ),
    list(
      name = "c32_nl_poisson_pow",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(y ~ a * x^b, a ~ 1 + z, b ~ 1, nl = TRUE),
      family = stats::poisson(),
      prior = c(
        brms::prior(normal(1, 1), nlpar = a, coef = Intercept),
        brms::prior(normal(0, 0.5), nlpar = a, coef = z),
        brms::prior(normal(0.5, 0.5), nlpar = b)
      ),
      data_fn = .zoo_c6_data_pois_pow,
      N_default = 150L,
      notes = "nl = TRUE poisson(log) power law y ~ a * x^b with coef priors"
    ),
    list(
      name = "c33_nl_corr_invlogit",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(y ~ a + b * inv_logit(c * x),
                         a ~ 1 + (1 | ID | g),
                         b ~ 1 + (1 | ID | g),
                         c ~ 1, nl = TRUE),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0.5, 1), nlpar = a),
        brms::prior(normal(2, 1), nlpar = b),
        brms::prior(normal(1, 0.5), nlpar = c, lb = 0),
        brms::prior(exponential(2), class = sd, nlpar = a),
        brms::prior(exponential(2), class = sd, nlpar = b),
        brms::prior(lkj(2), class = cor),
        brms::prior(exponential(1), class = sigma)
      ),
      data_fn = .zoo_c6_data_corr_invlogit,
      N_default = 200L,
      notes = "nl = TRUE inv_logit() + correlated cross-nlpar (1|ID|g) RE"
    )
  )
}
