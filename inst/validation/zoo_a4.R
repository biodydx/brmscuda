# ==============================================================================
# zoo_a4.R — Item 9b: 2-global-parameter Tier A families:
#   student(identity) [sigma, nu], skew_normal(identity) [sigma, alpha].
# ==============================================================================

.g_a4_student_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  y <- 0.5 + 0.8 * x1 + 0.8 * rt(N, df = 5)
  data.frame(y = y, x1 = x1)
}

.g_a4_skew_normal_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  mu <- 0.5 + 0.8 * x1
  sigma <- 1.0
  alpha <- 3.0
  delta <- alpha / sqrt(1 + alpha^2)
  omega <- sigma / sqrt(1 - (2 / pi) * delta^2)
  xi <- mu - omega * delta * sqrt(2 / pi)
  w <- delta * abs(rnorm(N)) + sqrt(1 - delta^2) * rnorm(N)
  data.frame(y = xi + omega * w, x1 = x1)
}

zoo_a4 <- function() {
  list(
    list(
      name = "a40_student_id",
      tier = "A",
      family = brms::student(),
      formula = bf(y ~ x1),
      prior = NULL,
      N_default = 250L,
      sbc = TRUE,
      data_fn = .g_a4_student_data,
      notes = "Item 9b: student(identity), 2 global params (sigma lb=0, nu lb=1)"
    ),
    list(
      name = "a41_skew_normal_id",
      tier = "A",
      family = brms::skew_normal(),
      formula = bf(y ~ x1),
      prior = NULL,
      N_default = 250L,
      sbc = TRUE,
      data_fn = .g_a4_skew_normal_data,
      notes = "Item 9b: skew_normal(identity), 2 global params (sigma lb=0, alpha unbounded)"
    )
  )
}
