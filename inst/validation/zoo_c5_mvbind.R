# ==============================================================================
# Model Zoo — Tier C, Group C5 (Item 33: mvbind() with/without set_rescor()
# for gaussian and student).
# ==============================================================================

.zoo_c5_data_mv2_gauss <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  z1 <- rnorm(N); z2 <- rnorm(N)
  rho <- 0.55
  e1 <- 0.7 * z1
  e2 <- 0.9 * (rho * z1 + sqrt(1 - rho^2) * z2)
  y1 <- 1.0 + 0.7 * x1 - 0.4 * x2 + e1
  y2 <- -0.5 - 0.5 * x1 + 0.6 * x2 + e2
  data.frame(y1 = y1, y2 = y2, x1 = x1, x2 = x2)
}

.zoo_c5_data_mv3_gauss <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  Z <- matrix(rnorm(N * 3L), N, 3L)
  L <- matrix(c(1, 0.5, -0.3, 0, sqrt(0.75), 0.35, 0, 0, sqrt(1 - 0.09 - 0.1225)), 3, 3)
  E <- Z %*% t(L)
  y1 <- 1.0 + 0.6 * x1 + 0.7 * E[, 1L]
  y2 <- -0.3 + 0.8 * x1 + 0.8 * E[, 2L]
  y3 <- 0.5 - 0.5 * x1 + 0.6 * E[, 3L]
  data.frame(y1 = y1, y2 = y2, y3 = y3, x1 = x1)
}

.zoo_c5_data_mv2_stud <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  nu <- 6.0
  w <- sqrt(nu / rchisq(N, df = nu))
  z1 <- rnorm(N); z2 <- rnorm(N)
  rho <- 0.5
  e1 <- w * 0.7 * z1
  e2 <- w * 0.85 * (rho * z1 + sqrt(1 - rho^2) * z2)
  y1 <- 0.8 + 0.7 * x1 + e1
  y2 <- -0.4 - 0.6 * x1 + e2
  data.frame(y1 = y1, y2 = y2, x1 = x1)
}

zoo_c5_mvbind <- function() {
  list(
    list(
      name = "c25_mv_gauss_rescor",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(mvbind(y1, y2) ~ x1 + x2) + brms::set_rescor(TRUE),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b, resp = y1),
        brms::prior(normal(0, 2), class = b, resp = y2),
        brms::prior(normal(0, 2), class = Intercept, resp = y1),
        brms::prior(normal(0, 2), class = Intercept, resp = y2),
        brms::prior(exponential(1), class = sigma, resp = y1),
        brms::prior(exponential(1), class = sigma, resp = y2),
        brms::prior(lkj(2), class = rescor)
      ),
      data_fn = .zoo_c5_data_mv2_gauss,
      N_default = 150L,
      notes = "mvbind(y1, y2) gaussian with set_rescor(TRUE) (multi_normal_cholesky)"
    ),
    list(
      name = "c26_mv_gauss_norescor",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(mvbind(y1, y2) ~ x1 + x2) + brms::set_rescor(FALSE),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b, resp = y1),
        brms::prior(normal(0, 2), class = b, resp = y2),
        brms::prior(normal(0, 2), class = Intercept, resp = y1),
        brms::prior(normal(0, 2), class = Intercept, resp = y2),
        brms::prior(exponential(1), class = sigma, resp = y1),
        brms::prior(exponential(1), class = sigma, resp = y2)
      ),
      data_fn = .zoo_c5_data_mv2_gauss,
      N_default = 150L,
      notes = "mvbind(y1, y2) gaussian with set_rescor(FALSE) (independent responses)"
    ),
    list(
      name = "c27_mv_gauss3_rescor",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(mvbind(y1, y2, y3) ~ x1) + brms::set_rescor(TRUE),
      family = stats::gaussian(),
      prior = c(
        brms::prior(normal(0, 2), class = b, resp = y1),
        brms::prior(normal(0, 2), class = b, resp = y2),
        brms::prior(normal(0, 2), class = b, resp = y3),
        brms::prior(normal(0, 2), class = Intercept, resp = y1),
        brms::prior(normal(0, 2), class = Intercept, resp = y2),
        brms::prior(normal(0, 2), class = Intercept, resp = y3),
        brms::prior(exponential(1), class = sigma, resp = y1),
        brms::prior(exponential(1), class = sigma, resp = y2),
        brms::prior(exponential(1), class = sigma, resp = y3),
        brms::prior(lkj(2), class = rescor)
      ),
      data_fn = .zoo_c5_data_mv3_gauss,
      N_default = 150L,
      notes = "mvbind(y1, y2, y3) 3-response gaussian with set_rescor(TRUE)"
    ),
    list(
      name = "c28_mv_student_rescor",
      tier = "C",
      sbc = FALSE,
      formula = brms::bf(mvbind(y1, y2) ~ x1) + brms::set_rescor(TRUE),
      family = brms::student(),
      prior = c(
        brms::prior(normal(0, 2), class = b, resp = y1),
        brms::prior(normal(0, 2), class = b, resp = y2),
        brms::prior(normal(0, 2), class = Intercept, resp = y1),
        brms::prior(normal(0, 2), class = Intercept, resp = y2),
        brms::prior(exponential(1), class = sigma, resp = y1),
        brms::prior(exponential(1), class = sigma, resp = y2),
        brms::prior(gamma(3, 0.2), class = nu),
        brms::prior(lkj(2), class = rescor)
      ),
      data_fn = .zoo_c5_data_mv2_stud,
      N_default = 150L,
      notes = "mvbind(y1, y2) student with set_rescor(TRUE) (multi_student_t)"
    )
  )
}
