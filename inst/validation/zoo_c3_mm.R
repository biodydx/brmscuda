# ==============================================================================
# Model Zoo — Tier C, Group C3 (Item 31: mm() multi-membership random effects).
# ==============================================================================

.zoo_c3_data_mm2 <- function(seed, N) {
  set.seed(seed)
  G <- 10L
  x1 <- rnorm(N)
  g1 <- factor(sample(seq_len(G), N, replace = TRUE), levels = seq_len(G))
  g2 <- factor(sample(seq_len(G), N, replace = TRUE), levels = seq_len(G))
  u <- rnorm(G, 0, 0.8)
  y <- rnorm(N, 1.0 + 0.7 * x1 + 0.5 * u[as.integer(g1)] + 0.5 * u[as.integer(g2)], 0.7)
  data.frame(y = y, x1 = x1, g1 = g1, g2 = g2)
}

.zoo_c3_data_mm2_wt <- function(seed, N) {
  set.seed(seed)
  G <- 10L
  x1 <- rnorm(N)
  g1 <- factor(sample(seq_len(G), N, replace = TRUE), levels = seq_len(G))
  g2 <- factor(sample(seq_len(G), N, replace = TRUE), levels = seq_len(G))
  w1 <- runif(N, 0.2, 0.8); w2 <- 1.0 - w1
  u <- rnorm(G, 0, 0.85)
  y <- rnorm(N, 0.8 + 0.6 * x1 + w1 * u[as.integer(g1)] + w2 * u[as.integer(g2)], 0.65)
  data.frame(y = y, x1 = x1, g1 = g1, g2 = g2, w1 = w1, w2 = w2)
}

.zoo_c3_data_mm3_bern <- function(seed, N) {
  set.seed(seed)
  G <- 10L
  x1 <- rnorm(N)
  g1 <- factor(sample(seq_len(G), N, replace = TRUE), levels = seq_len(G))
  g2 <- factor(sample(seq_len(G), N, replace = TRUE), levels = seq_len(G))
  g3 <- factor(sample(seq_len(G), N, replace = TRUE), levels = seq_len(G))
  u <- rnorm(G, 0, 0.9)
  eta <- -0.2 + 0.8 * x1 + (u[as.integer(g1)] + u[as.integer(g2)] + u[as.integer(g3)]) / 3
  y <- rbinom(N, 1L, plogis(eta))
  data.frame(y = y, x1 = x1, g1 = g1, g2 = g2, g3 = g3)
}

.zoo_c3_data_mm_corr <- function(seed, N) {
  set.seed(seed)
  G <- 12L
  x1 <- rnorm(N)
  g1 <- factor(sample(seq_len(G), N, replace = TRUE), levels = seq_len(G))
  g2 <- factor(sample(seq_len(G), N, replace = TRUE), levels = seq_len(G))
  z0 <- rnorm(G); z1 <- rnorm(G)
  u0 <- 0.8 * z0
  u1 <- 0.6 * (0.5 * z0 + sqrt(1 - 0.25) * z1)
  re_eff <- 0.5 * (u0[as.integer(g1)] + u1[as.integer(g1)] * x1) +
            0.5 * (u0[as.integer(g2)] + u1[as.integer(g2)] * x1)
  y <- rnorm(N, 0.9 + 0.7 * x1 + re_eff, 0.6)
  data.frame(y = y, x1 = x1, g1 = g1, g2 = g2)
}

.zoo_c3_data_mm_plus_re <- function(seed, N) {
  set.seed(seed)
  G0 <- 8L; G1 <- 10L
  x1 <- rnorm(N)
  g0 <- factor(rep(seq_len(G0), length.out = N))
  g1 <- factor(sample(seq_len(G1), N, replace = TRUE), levels = seq_len(G1))
  g2 <- factor(sample(seq_len(G1), N, replace = TRUE), levels = seq_len(G1))
  u0 <- rnorm(G0, 0, 0.7); u1 <- rnorm(G1, 0, 0.8)
  y <- rnorm(N, 1.0 + 0.6 * x1 + u0[as.integer(g0)] +
             0.5 * u1[as.integer(g1)] + 0.5 * u1[as.integer(g2)], 0.65)
  data.frame(y = y, x1 = x1, g0 = g0, g1 = g1, g2 = g2)
}

zoo_c3_mm <- function() {
  list(
    list(
      name = "c15_mm_gaussian",
      tier = "C",
      sbc = FALSE,
      formula = y ~ x1 + (1 | mm(g1, g2)),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma),
        brms::prior(exponential(2), class = sd)
      ),
      data_fn = .zoo_c3_data_mm2,
      N_default = 150L,
      notes = "gaussian(identity) with 2-way multi-membership (1 | mm(g1, g2))"
    ),
    list(
      name = "c16_mm_weighted_gaussian",
      tier = "C",
      sbc = FALSE,
      formula = y ~ x1 + (1 | mm(g1, g2, weights = cbind(w1, w2))),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma),
        brms::prior(exponential(2), class = sd)
      ),
      data_fn = .zoo_c3_data_mm2_wt,
      N_default = 150L,
      notes = "gaussian(identity) with weighted multi-membership mm(g1, g2, weights=)"
    ),
    list(
      name = "c17_mm3_bernoulli",
      tier = "C",
      sbc = FALSE,
      formula = y ~ x1 + (1 | mm(g1, g2, g3)),
      family = brms::bernoulli(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(2), class = sd)
      ),
      data_fn = .zoo_c3_data_mm3_bern,
      N_default = 180L,
      notes = "bernoulli(logit) with 3-way multi-membership (1 | mm(g1, g2, g3))"
    ),
    list(
      name = "c18_mm_slope_corr",
      tier = "C",
      sbc = FALSE,
      formula = y ~ x1 + (1 + x1 | mm(g1, g2)),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma),
        brms::prior(exponential(2), class = sd),
        brms::prior(lkj(2), class = cor)
      ),
      data_fn = .zoo_c3_data_mm_corr,
      N_default = 180L,
      notes = "gaussian(identity) with correlated random slope on mm(g1, g2)"
    ),
    list(
      name = "c19_mm_plus_re",
      tier = "C",
      sbc = FALSE,
      formula = y ~ x1 + (1 | g0) + (1 | mm(g1, g2)),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma),
        brms::prior(exponential(2), class = sd)
      ),
      data_fn = .zoo_c3_data_mm_plus_re,
      N_default = 180L,
      notes = "gaussian(identity) combining standard (1 | g0) and (1 | mm(g1, g2))"
    )
  )
}
