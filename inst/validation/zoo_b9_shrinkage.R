# ==============================================================================
# Model Zoo — Tier B, Group B9 (Item 27: horseshoe(), R2D2(), dirichlet on
# simplexes).
# ==============================================================================

.zoo_b9_data_gauss <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N); x3 <- rnorm(N); x4 <- rnorm(N)
  y <- rnorm(N, 0.5 + 1.2 * x1 - 0.8 * x2 + 0.0 * x3 + 0.0 * x4, 0.8)
  data.frame(y = y, x1 = x1, x2 = x2, x3 = x3, x4 = x4)
}

.zoo_b9_data_bern <- function(seed, N) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N); x3 <- rnorm(N); x4 <- rnorm(N)
  eta <- -0.2 + 1.1 * x1 - 0.9 * x2 + 0.0 * x3 + 0.0 * x4
  y <- rbinom(N, 1L, plogis(eta))
  data.frame(y = y, x1 = x1, x2 = x2, x3 = x3, x4 = x4)
}

zoo_b9_shrinkage <- function() {
  list(
    list(
      name = "b47_horseshoe_gaussian",
      tier = "B",
      sbc = TRUE,
      formula = y ~ x1 + x2 + x3 + x4,
      family = stats::gaussian(),
      prior = c(
        brms::prior(horseshoe(df = 3, df_global = 3, par_ratio = 0.5, scale_slab = 2), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma)
      ),
      data_fn = .zoo_b9_data_gauss,
      N_default = 120L,
      notes = "gaussian(identity) with regularized horseshoe() (autoscale = TRUE coupling to sigma)"
    ),
    list(
      name = "b48_horseshoe_bernoulli",
      tier = "B",
      sbc = FALSE,
      formula = y ~ x1 + x2 + x3 + x4,
      family = brms::bernoulli(),
      prior = c(
        brms::prior(horseshoe(df = 3, df_global = 3, scale_global = 0.5, scale_slab = 2), class = b),
        brms::prior(normal(0, 1.5), class = Intercept)
      ),
      data_fn = .zoo_b9_data_bern,
      N_default = 150L,
      notes = "bernoulli(logit) with regularized horseshoe() (autoscale = FALSE)"
    ),
    list(
      name = "b49_r2d2_gaussian",
      tier = "B",
      sbc = TRUE,
      formula = y ~ x1 + x2 + x3 + x4,
      family = stats::gaussian(),
      prior = c(
        brms::prior(R2D2(mean_R2 = 0.5, prec_R2 = 3, cons_D2 = c(1.5, 2.5, 2, 1.5)), class = b),
        brms::prior(normal(0, 2), class = Intercept),
        brms::prior(exponential(1), class = sigma)
      ),
      data_fn = .zoo_b9_data_gauss,
      N_default = 120L,
      notes = "gaussian(identity) with R2D2() (autoscale = TRUE sigma^2 + non-uniform dirichlet simplex)"
    ),
    list(
      name = "b50_r2d2_bernoulli",
      tier = "B",
      sbc = FALSE,
      formula = y ~ x1 + x2 + x3 + x4,
      family = brms::bernoulli(),
      prior = c(
        brms::prior(R2D2(mean_R2 = 0.4, prec_R2 = 3, cons_D2 = 2), class = b),
        brms::prior(normal(0, 1.5), class = Intercept)
      ),
      data_fn = .zoo_b9_data_bern,
      N_default = 150L,
      notes = "bernoulli(logit) with R2D2() (autoscale = FALSE, uniform dirichlet(2) simplex)"
    )
  )
}
