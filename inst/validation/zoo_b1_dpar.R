# ==============================================================================
# zoo_b1_dpar.R — Item 19 (Tier B): Distributional regression
#   (sigma ~, phi ~, shape ~, nu ~; with/without intercept; combined with RE).
# ==============================================================================

.g_b1_gauss_sigma_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  x2 <- rnorm(N)
  mu <- 0.5 + 1.2 * x1
  sigma <- exp(-0.2 + 0.5 * x2)
  data.frame(y = rnorm(N, mu, sigma), x1 = x1, x2 = x2)
}

.g_b1_beta_phi_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  x2 <- rnorm(N)
  mu <- plogis(0.3 + 0.8 * x1)
  phi <- exp(2.0 + 0.6 * x2)
  y <- rbeta(N, mu * phi, (1 - mu) * phi)
  y <- pmin(pmax(y, 1e-6), 1 - 1e-6)
  data.frame(y = y, x1 = x1, x2 = x2)
}

.g_b1_gamma_shape_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  x2 <- rnorm(N)
  mu <- exp(0.4 + 0.5 * x1)
  shape <- exp(1.0 + 0.5 * x2)
  data.frame(y = rgamma(N, shape = shape, rate = shape / mu), x1 = x1, x2 = x2)
}

.g_b1_student_sigma_nu_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  x2 <- rnorm(N)
  mu <- 0.5 + 1.0 * x1
  sigma <- exp(-0.1 + 0.4 * x2)
  nu <- exp(1.2 + 0.4 * x1) + 1.0
  y <- mu + sigma * rt(N, df = nu)
  data.frame(y = y, x1 = x1, x2 = x2)
}

.g_b1_gauss_re_sigma_data <- function(seed, N) {
  set.seed(seed)
  G <- 12L
  g <- factor(rep(seq_len(G), length.out = N))
  u <- rnorm(G, 0, 0.7)
  x1 <- rnorm(N)
  x2 <- rnorm(N)
  mu <- 0.4 + 1.0 * x1 + u[as.integer(g)]
  sigma <- exp(-0.3 + 0.45 * x2)
  data.frame(y = rnorm(N, mu, sigma), x1 = x1, x2 = x2, g = g)
}

.g_b1_lnorm_noint_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  x2 <- rnorm(N)
  mu <- 0.4 + 0.7 * x1
  sigma <- exp(0.4 * x2)
  data.frame(y = rlnorm(N, meanlog = mu, sdlog = sigma), x1 = x1, x2 = x2)
}

zoo_b1_dpar <- function() {
  list(
    list(
      name = "b01_dpar_gaussian_sigma",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ x1, sigma ~ x2),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_b1_gauss_sigma_data,
      notes = "Item 19: gaussian distributional sigma ~ x2 (log link)"
    ),
    list(
      name = "b02_dpar_beta_phi",
      tier = "B",
      family = brms::Beta(),
      formula = brms::bf(y ~ x1, phi ~ x2),
      prior = NULL,
      N_default = 250L,
      sbc = TRUE,
      data_fn = .g_b1_beta_phi_data,
      notes = "Item 19: beta distributional phi ~ x2 (log link)"
    ),
    list(
      name = "b03_dpar_gamma_shape",
      tier = "B",
      family = brms::brmsfamily("gamma", "log"),
      formula = brms::bf(y ~ x1, shape ~ x2),
      prior = NULL,
      N_default = 250L,
      sbc = TRUE,
      data_fn = .g_b1_gamma_shape_data,
      notes = "Item 19: gamma(log) distributional shape ~ x2 (log link)"
    ),
    list(
      name = "b04_dpar_student_sigma_nu",
      tier = "B",
      family = brms::student(),
      formula = brms::bf(y ~ x1, sigma ~ x2, nu ~ x1),
      prior = c(
        brms::prior_string("normal(0, 1)", class = "b", dpar = "nu"),
        brms::prior_string("normal(1.2, 0.5)", class = "Intercept", dpar = "nu")
      ),
      N_default = 300L,
      sbc = TRUE,
      data_fn = .g_b1_student_sigma_nu_data,
      notes = "Item 19: student distributional sigma ~ x2 (log) + nu ~ x1 (logm1)"
    ),
    list(
      name = "b05_dpar_gaussian_re_sigma",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ x1 + (1 | g), sigma ~ x2),
      prior = NULL,
      N_default = 240L,
      sbc = FALSE,
      data_fn = .g_b1_gauss_re_sigma_data,
      notes = "Item 19: gaussian RE (1|g) + distributional sigma ~ x2"
    ),
    list(
      name = "b06_dpar_lognormal_noint",
      tier = "B",
      family = brms::lognormal(),
      formula = brms::bf(y ~ x1, sigma ~ 0 + x2),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = .g_b1_lnorm_noint_data,
      notes = "Item 19: lognormal no-intercept distributional sigma ~ 0 + x2"
    )
  )
}
