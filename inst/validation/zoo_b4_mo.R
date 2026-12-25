# ==============================================================================
# zoo_b4_mo.R — Item 22 (Tier B): Monotonic effects mo()
#   Gaussian mo(), interaction mo(m1)*x + mo(m2), Bernoulli mo() with custom
#   Dirichlet + bsp priors, and Gaussian mo() + (1|g).
#   (Category-specific cs() requires ordinal families and is validated in Item 23
#    alongside sratio/cratio/acat.)
# ==============================================================================

.g_b4_mo_gauss_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  m1 <- ordered(sample(1:4, N, replace = TRUE))
  steps <- c(0, 0.4, 1.5, 3.0)
  mu <- 0.5 + 0.7 * x1 + 0.8 * steps[as.integer(m1)]
  data.frame(y = rnorm(N, mu, 0.5), x1 = x1, m1 = m1)
}

.g_b4_mo_inter_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  m1 <- ordered(sample(1:4, N, replace = TRUE))
  m2 <- ordered(sample(1:5, N, replace = TRUE))
  s1 <- c(0, 0.3, 1.4, 3.0)
  s2 <- c(0, 0.5, 1.2, 2.5, 4.0)
  s3 <- c(0, 0.8, 1.8, 3.0)
  mu <- 0.3 + 0.6 * x1 + 0.7 * s1[as.integer(m1)] - 0.5 * s2[as.integer(m2)] +
        0.5 * s3[as.integer(m1)] * x1
  data.frame(y = rnorm(N, mu, 0.5), x1 = x1, m1 = m1, m2 = m2)
}

.g_b4_mo_bern_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  m1 <- ordered(sample(1:4, N, replace = TRUE))
  steps <- c(0, 0.5, 1.6, 3.0)
  eta <- -1.2 + 0.6 * x1 + 0.9 * steps[as.integer(m1)]
  data.frame(y = rbinom(N, 1L, stats::plogis(eta)), x1 = x1, m1 = m1)
}

.g_b4_mo_re_data <- function(seed, N) {
  set.seed(seed)
  G <- 8L
  g <- factor(rep(seq_len(G), length.out = N))
  u <- rnorm(G, 0, 0.6)
  m1 <- ordered(sample(1:4, N, replace = TRUE))
  steps <- c(0, 0.6, 1.8, 3.0)
  mu <- 0.4 + 0.8 * steps[as.integer(m1)] + u[as.integer(g)]
  data.frame(y = rnorm(N, mu, 0.5), m1 = m1, g = g)
}

zoo_b4_mo <- function() {
  list(
    list(
      name = "b18_mo_gaussian",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ x1 + mo(m1)),
      prior = c(
        brms::prior_string("normal(0, 2)", class = "b"),
        brms::prior_string("dirichlet(2, 2, 2)", class = "simo", coef = "mom11")
      ),
      N_default = 160L,
      sbc = TRUE,
      data_fn = .g_b4_mo_gauss_data,
      notes = "Item 22: Gaussian y ~ x1 + mo(m1) with Dirichlet(2,2,2) simplex"
    ),
    list(
      name = "b19_mo_interaction",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ x1 + mo(m1) + mo(m2) + mo(m1):x1),
      prior = c(
        brms::prior_string("normal(0, 2)", class = "b"),
        brms::prior_string("dirichlet(2, 2, 2)", class = "simo", coef = "mom11"),
        brms::prior_string("dirichlet(2, 2, 2, 2)", class = "simo", coef = "mom21"),
        brms::prior_string("dirichlet(2, 2, 2)", class = "simo", coef = "mom1:x11")
      ),
      N_default = 200L,
      sbc = FALSE,
      data_fn = .g_b4_mo_inter_data,
      notes = "Item 22: multi-mo + mo(m1):x1 Csp interaction"
    ),
    list(
      name = "b20_mo_bernoulli_prior",
      tier = "B",
      family = brms::bernoulli(),
      formula = brms::bf(y ~ x1 + mo(m1)),
      prior = c(
        brms::prior_string("normal(0, 1.5)", class = "b"),
        brms::prior_string("normal(0.5, 1)", class = "b", coef = "mom1"),
        brms::prior_string("dirichlet(1, 2, 3)", class = "simo", coef = "mom11")
      ),
      N_default = 240L,
      sbc = TRUE,
      data_fn = .g_b4_mo_bern_data,
      notes = "Item 22: Bernoulli mo() with non-uniform Dirichlet(1,2,3) + coef bsp prior"
    ),
    list(
      name = "b21_mo_re_gaussian",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ mo(m1) + (1 | g)),
      prior = c(
        brms::prior_string("normal(0, 2)", class = "b"),
        brms::prior_string("dirichlet(2, 2, 2)", class = "simo", coef = "mom11")
      ),
      N_default = 160L,
      sbc = FALSE,
      data_fn = .g_b4_mo_re_data,
      notes = "Item 22: Kc=0 mo(m1) + (1|g) random intercept"
    )
  )
}
