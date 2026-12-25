# ==============================================================================
# zoo_b2_smooth.R — Item 20 (Tier B): s() / t2() penalized spline smooths
#   (1D s(), factor by=, 2D t2() with nb=3, bernoulli smooth, smooth + RE).
# ==============================================================================

.g_b2_s1d_data <- function(seed, N) {
  set.seed(seed)
  x1 <- runif(N, -2, 2)
  mu <- 0.5 + 1.5 * sin(1.5 * x1)
  data.frame(y = rnorm(N, mu, 0.4), x1 = x1)
}

.g_b2_sby_data <- function(seed, N) {
  set.seed(seed)
  fac <- factor(rep(c("a", "b"), length.out = N))
  x1 <- runif(N, -2, 2)
  mu <- ifelse(fac == "a", 0.3 + 1.4 * sin(1.3 * x1), -0.4 + 1.2 * cos(1.3 * x1))
  data.frame(y = rnorm(N, mu, 0.4), x1 = x1, fac = fac)
}

.g_b2_t2_data <- function(seed, N) {
  set.seed(seed)
  x1 <- runif(N, -2, 2)
  x2 <- runif(N, -2, 2)
  mu <- 0.2 + 1.0 * sin(x1) + 0.8 * cos(x2) + 0.6 * sin(x1) * cos(x2)
  data.frame(y = rnorm(N, mu, 0.4), x1 = x1, x2 = x2)
}

.g_b2_sbern_data <- function(seed, N) {
  set.seed(seed)
  x1 <- runif(N, -2, 2)
  x2 <- rnorm(N)
  eta <- -0.2 + 0.7 * x2 + 1.5 * sin(1.4 * x1)
  data.frame(y = rbinom(N, 1L, plogis(eta)), x1 = x1, x2 = x2)
}

.g_b2_sre_data <- function(seed, N) {
  set.seed(seed)
  G <- 12L
  g <- factor(rep(seq_len(G), length.out = N))
  u <- rnorm(G, 0, 0.6)
  x1 <- runif(N, -2, 2)
  mu <- 0.3 + 1.3 * sin(1.5 * x1) + u[as.integer(g)]
  data.frame(y = rnorm(N, mu, 0.4), x1 = x1, g = g)
}

zoo_b2_smooth <- function() {
  list(
    list(
      name = "b07_smooth_1d_gaussian",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ s(x1, k = 6)),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_b2_s1d_data,
      notes = "Item 20: 1D s(x1, k=6) gaussian smooth (Kc=0, Ks=1, nb_1=1)"
    ),
    list(
      name = "b08_smooth_by_factor",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ fac + s(x1, by = fac, k = 5)),
      prior = NULL,
      N_default = 240L,
      sbc = FALSE,
      data_fn = .g_b2_sby_data,
      notes = "Item 20: factor-by smooth s(x1, by=fac, k=5) (2 smooth terms sharing 1 sds label)"
    ),
    list(
      name = "b09_smooth_t2_2d",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ t2(x1, x2, k = 4)),
      prior = NULL,
      N_default = 250L,
      sbc = TRUE,
      data_fn = .g_b2_t2_data,
      notes = "Item 20: 2D tensor smooth t2(x1, x2, k=4) (Ks=3, nb_1=3)"
    ),
    list(
      name = "b10_smooth_bernoulli",
      tier = "B",
      family = brms::bernoulli(),
      formula = brms::bf(y ~ x2 + s(x1, k = 6)),
      prior = NULL,
      N_default = 250L,
      sbc = TRUE,
      data_fn = .g_b2_sbern_data,
      notes = "Item 20: bernoulli(logit) with FE x2 + 1D smooth s(x1, k=6)"
    ),
    list(
      name = "b11_smooth_re_gaussian",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ s(x1, k = 6) + (1 | g)),
      prior = NULL,
      N_default = 240L,
      sbc = FALSE,
      data_fn = .g_b2_sre_data,
      notes = "Item 20: 1D smooth s(x1, k=6) + random intercept (1|g)"
    )
  )
}
