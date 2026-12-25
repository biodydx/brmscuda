# ==============================================================================
# zoo_a0.R — Phase 2 Tier A0 validation corpus.
#
# Plan section 7 defines the full model zoo (inst/validation/zoo/, grown in
# Phase 3). This file carries the minimal Tier A0 corpus (intercept + fixed
# effects, gaussian/bernoulli/poisson/binomial) consumed by run_g2.R until
# then. Entry fields:
#   name      unique model id
#   tier      coverage tier ("A0")
#   family    brms-accepted family object (stats:: constructors for
#             gaussian/binomial/poisson; brms::bernoulli — DECISIONS
#             2026-12-10 "Family handling")
#   formula   brms::bf() formula
#   prior     prior spec as for brm() (NULL = brms defaults), or NULL
#   data_fn   function(seed, N) -> data.frame (fixed seed => fixed data)
#   N_default default sample size
#   notes     what the model exercises
#
# Priors use the STRING API (brms::prior_string) — prior() is NSE and
# corrupts namespaced calls (DECISIONS 2026-12-10).
# ==============================================================================

.g2_gaussian_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  data.frame(y = rnorm(N, mean = 0.5 + 1.2 * x1 - 0.8 * x2, sd = 1),
             x1 = x1, x2 = x2)
}

zoo_a0 <- function() {
  list(
    list(
      name = "a01_gaussian_default",
      tier = "A0",
      family = stats::gaussian(),
      formula = bf(y ~ x1 + x2),
      prior = NULL,
      N_default = 200L,
      data_fn = .g2_gaussian_data,
      notes = paste("gaussian, brms default priors: data-dependent student_t",
                    "Intercept; default sigma prior student_t(3, 0, 2.5) with",
                    "the always-emitted -1 * student_t_lccdf(0 | ...) constant",
                    "(sigma is declared real<lower=0>)")
    ),
    list(
      name = "a02_gaussian_bounded_lb",
      tier = "A0",
      family = stats::gaussian(),
      formula = bf(y ~ x1 + x2),
      prior = c(prior_string("normal(0, 1)", class = "b", lb = 0),
                prior_string("cauchy(0, 2)", class = "Intercept")),
      N_default = 200L,
      data_fn = .g2_gaussian_data,
      notes = paste("LB transform on b (x = lb + exp(q)) with per-element",
                    "truncation constants; cauchy Intercept; default sigma")
    ),
    list(
      name = "a03_gaussian_bounded_lub",
      tier = "A0",
      family = stats::gaussian(),
      formula = bf(y ~ x1 + x2),
      prior = c(prior_string("normal(0, 1)", class = "b", lb = 0, ub = 2),
                prior_string("normal(0, 1)", class = "Intercept", lb = 0)),
      N_default = 200L,
      data_fn = .g2_gaussian_data,
      notes = paste("LUB transform on b (two-sided truncation via",
                    "log_diff_exp); LB transform on Intercept")
    ),
    list(
      name = "a04_bernoulli_default",
      tier = "A0",
      family = brms::bernoulli(),
      formula = bf(y ~ x1 + x2),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) {
        set.seed(seed)
        x1 <- rnorm(N); x2 <- rnorm(N)
        data.frame(y = rbinom(N, 1, plogis(-0.3 + 0.9 * x1 - 0.6 * x2)),
                   x1 = x1, x2 = x2)
      },
      notes = "bernoulli_logit cutoff branches (incl. |ntheta| > 20); no sigma"
    ),
    list(
      name = "a05_poisson_default",
      tier = "A0",
      family = stats::poisson(),
      formula = bf(y ~ x1 + x2),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) {
        set.seed(seed)
        x1 <- rnorm(N); x2 <- rnorm(N)
        data.frame(y = rpois(N, exp(log(2) + 0.7 * x1 - 0.4 * x2)),
                   x1 = x1, x2 = x2)
      },
      notes = paste("poisson lgamma constant; data-dependent default",
                    "Intercept prior (student_t on median(log(Y)))")
    ),
    list(
      name = "a06_binomial_trials",
      tier = "A0",
      family = stats::binomial(),
      formula = bf(y | trials(n) ~ x1 + x2),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) {
        set.seed(seed)
        x1 <- rnorm(N); x2 <- rnorm(N)
        n <- sample(5:15, N, replace = TRUE)
        data.frame(y = rbinom(N, n, plogis(-0.5 + 0.8 * x1)),
                   n = n, x1 = x1, x2 = x2)
      },
      notes = "trials element; binomial lchoose constant"
    )
  )
}