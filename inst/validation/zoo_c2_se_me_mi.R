# ==============================================================================
# Model Zoo — Tier C, Group C2 (Item 30: se(), me(), mi()).
# ==============================================================================

.zoo_c2_data_se <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  se_y <- runif(N, 0.25, 0.65)
  y <- rnorm(N, 1.2 + 0.7 * x1 - 0.5 * x2, se_y)
  data.frame(y = y, se_y = se_y, x1 = x1, x2 = x2)
}

.zoo_c2_data_se_re <- function(seed, N) {
  set.seed(seed)
  G <- 10L
  g <- factor(rep(seq_len(G), length.out = N))
  u <- rnorm(G, 0, 0.6)
  x1 <- rnorm(N)
  se_y <- runif(N, 0.2, 0.5)
  sigma_true <- 0.5
  y <- rnorm(N, 0.8 + 0.6 * x1 + u[as.integer(g)], sqrt(sigma_true^2 + se_y^2))
  data.frame(y = y, se_y = se_y, x1 = x1, g = g)
}

.zoo_c2_data_se_student <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  se_y <- runif(N, 0.25, 0.55)
  sigma_true <- 0.5
  y <- 1.0 + 0.7 * x1 + sqrt(sigma_true^2 + se_y^2) * rt(N, df = 6)
  data.frame(y = y, se_y = se_y, x1 = x1)
}

.zoo_c2_data_me1 <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  xtrue <- rnorm(N, 0.2, 1.0)
  sdx <- runif(N, 0.15, 0.3)
  xme <- rnorm(N, xtrue, sdx)
  y <- rnorm(N, 1.0 + 0.6 * x1 + 0.9 * xtrue, 0.65)
  data.frame(y = y, x1 = x1, xme = xme, sdx = sdx)
}

.zoo_c2_data_me2 <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  xt1 <- rnorm(N, 0.0, 1.0); sdx1 <- runif(N, 0.2, 0.35); xme1 <- rnorm(N, xt1, sdx1)
  xt2 <- rnorm(N, 0.3, 0.9); sdx2 <- runif(N, 0.2, 0.35); xme2 <- rnorm(N, xt2, sdx2)
  y <- rnorm(N, 0.8 + 0.5 * x1 + 0.8 * xt1 - 0.7 * xt2, 0.7)
  data.frame(y = y, x1 = x1, xme1 = xme1, sdx1 = sdx1, xme2 = xme2, sdx2 = sdx2)
}

.zoo_c2_data_mi_gauss <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  y <- rnorm(N, 1.4 + 0.8 * x1 - 0.6 * x2, 0.8)
  y[seq_len(10L)] <- NA_real_
  data.frame(y = y, x1 = x1, x2 = x2)
}

.zoo_c2_data_mi_lnorm <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  y <- rlnorm(N, 0.6 + 0.5 * x1 - 0.4 * x2, 0.45)
  y[seq_len(8L)] <- NA_real_
  data.frame(y = y, x1 = x1, x2 = x2)
}

zoo_c2_se_me_mi <- function() {
  list(
    list(
      name = "c08_se_gaussian_fixed",
      tier = "C",
      sbc = FALSE,
      formula = y | se(se_y) ~ x1 + x2,
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept)
      ),
      data_fn = .zoo_c2_data_se,
      N_default = 120L,
      notes = "gaussian(identity) with known sampling error se() (sigma = 0 fixed)"
    ),
    list(
      name = "c09_se_gaussian_sigma_re",
      tier = "C",
      sbc = FALSE,
      formula = y | se(se_y, sigma = TRUE) ~ x1 + (1 | g),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma),
        brms::prior(exponential(2), class = sd)
      ),
      data_fn = .zoo_c2_data_se_re,
      N_default = 120L,
      notes = "gaussian(identity) meta-analysis se(sigma = TRUE) + (1 | g)"
    ),
    list(
      name = "c10_se_student_sigma",
      tier = "C",
      sbc = FALSE,
      formula = y | se(se_y, sigma = TRUE) ~ x1,
      family = brms::student(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma),
        brms::prior(gamma(2, 0.2), class = nu)
      ),
      data_fn = .zoo_c2_data_se_student,
      N_default = 120L,
      notes = "student(identity) with se(sigma = TRUE)"
    ),
    list(
      name = "c11_me_gaussian",
      tier = "C",
      sbc = FALSE,
      formula = y ~ x1 + me(xme, sdx),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma),
        brms::prior(normal(0, 2), class = meanme),
        brms::prior(exponential(1), class = sdme)
      ),
      data_fn = .zoo_c2_data_me1,
      N_default = 80L,
      notes = "gaussian(identity) with measurement error predictor me(xme, sdx)"
    ),
    list(
      name = "c12_me_two_uncor",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(y ~ x1 + me(xme1, sdx1) + me(xme2, sdx2)) + brms::set_mecor(FALSE),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma),
        brms::prior(normal(0, 2), class = meanme),
        brms::prior(exponential(1), class = sdme)
      ),
      data_fn = .zoo_c2_data_me2,
      N_default = 45L,
      notes = "gaussian(identity) with two uncorrelated me() predictors (set_mecor(FALSE))"
    ),
    list(
      name = "c13_mi_gaussian",
      tier = "C",
      sbc = FALSE,
      formula = y | mi() ~ x1 + x2,
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma)
      ),
      data_fn = .zoo_c2_data_mi_gauss,
      N_default = 100L,
      notes = "gaussian(identity) with missing response imputation mi() (Nmi = 10)"
    ),
    list(
      name = "c14_mi_lognormal",
      tier = "C",
      sbc = FALSE,
      formula = y | mi() ~ x1 + x2,
      family = brms::lognormal(),
      prior = c(
        brms::prior(normal(0, 1), class = b),
        brms::prior(normal(0, 1.5), class = Intercept),
        brms::prior(exponential(2), class = sigma)
      ),
      data_fn = .zoo_c2_data_mi_lnorm,
      N_default = 100L,
      notes = "lognormal(identity) with positive missing response imputation mi() (Nmi = 8)"
    )
  )
}
