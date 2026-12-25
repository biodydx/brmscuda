# ==============================================================================
# zoo_a1.R — Phase 3 Tier A validation corpus (fixed-effect expansions).
#
# First increment (P3.1): design-matrix features the generic IR already handles
# (factor predictors, interactions, poly()) — all with an intercept, so the G2
# gate's b_Intercept/layout_full checks apply unchanged. Pinned by
# probe_phase3_scope.out (all SUPPORTED at brmscuda_check level).
#
# Entry fields mirror zoo_a0.R: name/tier/family/formula/prior/data_fn/
# N_default/notes. Priors use the STRING API (brms::prior_string).
# ==============================================================================

.g_a1_factor_data <- function(seed, N) {
  set.seed(seed)
  g <- factor(sample(c("a", "b", "c"), N, replace = TRUE),
              levels = c("a", "b", "c"))
  x1 <- rnorm(N)
  mu <- ifelse(g == "a", 0.0, ifelse(g == "b", 0.8, -0.5))
  data.frame(y = rnorm(N, mean = 0.5 + mu - 0.5 * x1, sd = 1),
             g = g, x1 = x1)
}

.g_a1_interaction_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  data.frame(y = rnorm(N, mean = 0.4 + 0.9 * x1 - 0.6 * x2 + 0.5 * x1 * x2,
                     sd = 1),
             x1 = x1, x2 = x2)
}

.g_a1_poly_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N)
  data.frame(y = rnorm(N, mean = 0.3 + 1.1 * x1 - 0.4 * x1^2, sd = 1),
             x1 = x1)
}

zoo_a1 <- function() {
  list(
    list(
      name = "a07_factor",
      tier = "A",
      family = stats::gaussian(),
      formula = bf(y ~ g),
      prior = NULL,
      N_default = 200L,
      data_fn = .g_a1_factor_data,
      notes = paste("factor predictor (3 levels): dummy-coded design",
                    "(Intercept, gb, gc); K=3 Kc=2; generic-X IR path")
    ),
    list(
      name = "a08_interaction",
      tier = "A",
      family = stats::gaussian(),
      formula = bf(y ~ x1 * x2),
      prior = NULL,
      N_default = 200L,
      data_fn = .g_a1_interaction_data,
      notes = paste("interaction term x1:x2 (x1*x2 expands to x1+x2+x1:x2);",
                    "K=4 Kc=3; coefficient name with ':' in design")
    ),
    list(
      name = "a09_poly",
      tier = "A",
      family = stats::gaussian(),
      formula = bf(y ~ poly(x1, 2)),
      prior = NULL,
      N_default = 200L,
      data_fn = .g_a1_poly_data,
      notes = paste("poly() orthogonal-polynomial basis (poly1, poly2);",
                    "K=3 Kc=2; basis columns enter X like any other column")
    ),
    list(
      name = "a10_factor_numeric",
      tier = "A",
      family = stats::gaussian(),
      formula = bf(y ~ g + x1),
      prior = NULL,
      N_default = 200L,
      data_fn = .g_a1_factor_data,
      notes = paste("mixed factor + numeric design (gb, gc, x1); K=4 Kc=3;",
                    "confirms coefficient naming across term types")
    ),
    list(
      name = "a11_no_intercept",
      tier = "A",
      family = stats::gaussian(),
      formula = bf(y ~ x1 + x2 - 1),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) {
        set.seed(seed)
        x1 <- rnorm(N); x2 <- rnorm(N)
        data.frame(y = rnorm(N, mean = 0.5 * x1 - 0.8 * x2, sd = 1),
                   x1 = x1, x2 = x2)
      },
      notes = paste("genuine no-intercept (x - 1): vector[K] b, raw X,",
                    "alpha=0 glm lpmf; NO b_Intercept GQ; layout = P3.2 no-",
                    "separate-Intercept path")
    ),
    list(
      name = "a12_center_false",
      tier = "A",
      family = stats::gaussian(),
      formula = bf(y ~ x1 + x2, center = FALSE),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) {
        set.seed(seed)
        x1 <- rnorm(N); x2 <- rnorm(N)
        data.frame(y = rnorm(N, mean = 0.5 + 1.2 * x1 - 0.8 * x2, sd = 1),
                   x1 = x1, x2 = x2)
      },
      notes = paste("center = FALSE: X keeps an Intercept COLUMN but there is",
                    "no Kc and no separate Intercept param (vector[K] b, raw",
                    "X); the intercept prior is flat (data-dependent default",
                    "does not apply); NO b_Intercept GQ")
    ),
    list(
      name = "a13_0plus_intercept",
      tier = "A",
      family = stats::gaussian(),
      formula = bf(y ~ 0 + Intercept + x1),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) {
        set.seed(seed)
        x1 <- rnorm(N)
        data.frame(y = rnorm(N, mean = 0.5 + 0.9 * x1, sd = 1), x1 = x1)
      },
      notes = paste("0 + Intercept: explicit Intercept column as one of the K",
                    "coefficients (vector[K] b, raw X); NO b_Intercept GQ;",
                    "same layout as center=FALSE / no-intercept")
    ),
    list(
      name = "a14_bernoulli_probit",
      tier = "A",
      family = brms::bernoulli("probit"),
      formula = bf(y ~ x1 + x2),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) {
        set.seed(seed)
        x1 <- rnorm(N); x2 <- rnorm(N)
        eta <- -0.3 + 0.9 * x1 - 0.6 * x2
        data.frame(y = rbinom(N, 1, pnorm(eta)), x1 = x1, x2 = x2)
      },
      notes = paste("P3.3 composed link: mu = Phi(eta) (Stan normal_cdf",
                    "branches) + plain bernoulli_lpmf; chain rule",
                    "deta = dll/dmu * phi(eta)")
    ),
    list(
      name = "a15_bernoulli_cloglog",
      tier = "A",
      family = brms::bernoulli("cloglog"),
      formula = bf(y ~ x1 + x2),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) {
        set.seed(seed)
        x1 <- rnorm(N); x2 <- rnorm(N)
        eta <- -0.3 + 0.9 * x1 - 0.6 * x2
        data.frame(y = rbinom(N, 1, 1 - exp(-exp(eta))), x1 = x1, x2 = x2)
      },
      notes = paste("P3.3 composed link: mu = 1 - exp(-exp(eta)) (Stan",
                    "inv_cloglog) + plain bernoulli_lpmf; derivative",
                    "exp(eta - exp(eta))")
    ),
    list(
      name = "a16_binomial_probit",
      tier = "A",
      family = stats::binomial("probit"),
      formula = bf(y | trials(n) ~ x1),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) {
        set.seed(seed)
        x1 <- rnorm(N)
        n <- sample(5:15, N, replace = TRUE)
        data.frame(y = rbinom(N, n, pnorm(-0.5 + 0.8 * x1)), n = n, x1 = x1)
      },
      notes = paste("P3.3 composed link: mu = Phi(eta) + plain binomial_lpmf",
                    "(lchoose constant); trials element; chain rule through",
                    "phi(eta)")
    ),
    list(
      name = "a17_gaussian_single_predictor",
      tier = "A",
      family = gaussian(),
      formula = bf(y ~ x1),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) {
        set.seed(seed)
        x1 <- rnorm(N)
        data.frame(y = 1 + 0.7 * x1 + rnorm(N, sd = 0.5), x1 = x1)
      },
      notes = paste("Kc == 1: Stan declares vector[1] b, so CSV/skeleton names",
                    "are b.1 / b[1] and brms renames to b_x1. Regression for",
                    "the size-1-vector bug (fixef() silently dropped the slope)")
    )
  )
}