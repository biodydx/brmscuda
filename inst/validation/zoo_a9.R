# ==============================================================================
# zoo_a9.R — Item 13: Kc = 0 intercept-only models (y ~ 1 and y ~ 1 + (1|g)).
# ==============================================================================

.g_a9_gauss_data <- function(seed, N) {
  set.seed(seed)
  data.frame(y = rnorm(N, mean = 1.2, sd = 0.8))
}

.g_a9_bern_data <- function(seed, N) {
  set.seed(seed)
  data.frame(y = rbinom(N, 1L, plogis(0.6)))
}

.g_a9_re_gauss_data <- function(seed, N) {
  set.seed(seed)
  G <- 10L
  g <- factor(rep(seq_len(G), length.out = N))
  u <- rnorm(G, 0, 0.7)
  y <- 1.0 + u[as.integer(g)] + rnorm(N, 0, 0.8)
  data.frame(y = y, g = g)
}

zoo_a9 <- function() {
  list(
    list(
      name = "a52_kc0_gaussian",
      tier = "A",
      family = gaussian(),
      formula = bf(y ~ 1),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a9_gauss_data,
      notes = "Item 13: Kc = 0 intercept-only gaussian"
    ),
    list(
      name = "a53_kc0_bernoulli",
      tier = "A",
      family = brms::bernoulli(),
      formula = bf(y ~ 1),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a9_bern_data,
      notes = "Item 13: Kc = 0 intercept-only bernoulli"
    ),
    list(
      name = "a54_kc0_re_gaussian",
      tier = "A",
      family = gaussian(),
      formula = bf(y ~ 1 + (1 | g)),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_a9_re_gauss_data,
      notes = "Item 13: Kc = 0 intercept-only gaussian with (1|g)"
    )
  )
}
