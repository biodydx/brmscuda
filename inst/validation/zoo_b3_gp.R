# ==============================================================================
# zoo_b3_gp.R — Item 21 (Tier B): Gaussian Processes
#   Exact small-N GP (1D, 2D anisotropic) + HSGP (k=, c=, by=, gr=, iso=FALSE,
#   matern32).
# ==============================================================================

.g_b3_exact1d_data <- function(seed, N) {
  set.seed(seed)
  n_loc <- 16L
  x_grid <- seq(-24, 24, length.out = n_loc)
  x1 <- rep(x_grid, length.out = N)
  mu <- 0.4 + 1.3 * sin(0.25 * x1)
  data.frame(y = rnorm(N, mu, 0.5), x1 = x1)
}

.g_b3_hsgp1d_data <- function(seed, N) {
  set.seed(seed)
  x1 <- runif(N, -2, 2)
  mu <- 0.3 + 1.4 * sin(1.5 * x1)
  data.frame(y = rnorm(N, mu, 0.55), x1 = x1)
}

.g_b3_hsgp2d_aniso_data <- function(seed, N) {
  set.seed(seed)
  x1 <- runif(N, -2, 2)
  x2 <- runif(N, -2, 2)
  mu <- 0.2 + 1.2 * sin(1.5 * x1) + 1.0 * cos(0.8 * x2)
  data.frame(y = rnorm(N, mu, 0.55), x1 = x1, x2 = x2)
}

.g_b3_hsgp_by_gr_data <- function(seed, N) {
  set.seed(seed)
  grid_x <- seq(-2, 2, length.out = 20L)
  fac <- factor(rep(c("a", "b"), length.out = N))
  x1 <- rep(grid_x, length.out = N)
  mu <- ifelse(fac == "a", 0.4 + 1.3 * sin(1.4 * x1), -0.3 + 1.1 * cos(1.4 * x1))
  data.frame(y = rnorm(N, mu, 0.4), x1 = x1, fac = fac)
}

.g_b3_hsgp_m32_data <- function(seed, N) {
  set.seed(seed)
  x1 <- runif(N, -2, 2)
  mu <- 0.2 + 1.3 * sin(1.6 * x1)
  data.frame(y = rnorm(N, mu, 0.4), x1 = x1)
}

.g_b3_exact2d_aniso_data <- function(seed, N) {
  set.seed(seed)
  g1 <- seq(-3, 3, length.out = 4L)
  grid2 <- expand.grid(x1 = g1, x2 = g1)
  idx <- rep(seq_len(nrow(grid2)), length.out = N)
  x1 <- grid2$x1[idx]
  x2 <- grid2$x2[idx]
  mu <- 0.3 + 1.2 * sin(0.8 * x1) + 1.0 * cos(0.7 * x2)
  data.frame(y = rnorm(N, mu, 0.5), x1 = x1, x2 = x2)
}

# y = a(x) + z b(x) (z: a numeric `by`), on a grid of 12 values of x. xw is the same
# grid, wide enough for a well-conditioned exact GP
.g_b3_by_num_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rep(seq(-2, 2, length.out = 12L), length.out = N)
  z <- rnorm(N, 0.5)
  data.frame(y = rnorm(N, 0.4 + z * 1.2 * sin(1.5 * x1), 0.4), x1 = x1, xw = 12 * x1, z = z)
}

.g_b3_by_fac_data <- function(seed, N) {
  set.seed(seed)
  x1 <- rep(seq(-2, 2, length.out = 12L), length.out = N)
  fac <- factor(rep(c("a", "b"), each = 12L, length.out = N))
  x2 <- runif(N, -2, 2)
  g <- factor(sample(8L, N, TRUE))
  f <- ifelse(fac == "a", 0.8 * sin(1.5 * x1), 0.7 * cos(1.4 * x1))
  data.frame(y = rnorm(N, 0.3 + f, 0.4), x1 = x1, xw = 12 * x1, x2 = x2, fac = fac, g = g,
             bin = rbinom(N, 1L, plogis(2 * f + sin(1.5 * x2) + rnorm(8L, 0, 0.6)[g])))
}

# (brms accepts priors on sdgp for single levels of a factor `by` only as a class)
.g_b3_gp_priors <- function(coefs, m = -1) {
  c(brms::prior_string("normal(0, 1)", class = "sdgp"),
    do.call(c, lapply(coefs, function(k) {
      brms::prior_string(sprintf("lognormal(%s, 0.3)", m), class = "lscale", coef = k)
    })))
}

.g_b3_product_data <- function(seed, N) {
  set.seed(seed)
  x1 <- runif(N, -2, 2)
  x2 <- runif(N, -2, 2)
  g <- factor(rep_len(1:10, N))
  f <- sin(x1) * cos(x2)
  data.frame(y = rbinom(N, 1, plogis(1.5 * f)), x1 = x1, x2 = x2, g = g)
}

zoo_b3_gp <- function() {
  list(
    list(
      name = "b12_gp_exact_1d",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ gp(x1, scale = FALSE, gr = TRUE)),
      prior = c(
        brms::prior_string("lognormal(1.2, 0.3)", class = "lscale", coef = "gpx1"),
        brms::prior_string("normal(0, 1.5)", class = "sdgp")
      ),
      N_default = 64L,
      sbc = TRUE,
      data_fn = .g_b3_exact1d_data,
      notes = "Item 21: exact small-N 1D GP (Cholesky + reverse-mode adjoint, 16 locs x 4 reps, gr=TRUE)"
    ),
    list(
      name = "b13_gp_hsgp_1d",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ gp(x1, k = 8, c = 1.5)),
      prior = c(
        brms::prior_string("inv_gamma(5, 1.5)", class = "lscale", coef = "gpx1"),
        brms::prior_string("normal(0, 1.5)", class = "sdgp")
      ),
      N_default = 160L,
      sbc = TRUE,
      data_fn = .g_b3_hsgp1d_data,
      notes = "Item 21: 1D HSGP exp_quad (k=8, c=1.5)"
    ),
    list(
      name = "b14_gp_hsgp_2d_aniso",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ gp(x1, x2, k = 4, c = 1.5, iso = FALSE)),
      prior = c(
        brms::prior_string("inv_gamma(5, 1.5)", class = "lscale", coef = "gpx1x2x1"),
        brms::prior_string("inv_gamma(5, 1.5)", class = "lscale", coef = "gpx1x2x2"),
        brms::prior_string("normal(0, 1.5)", class = "sdgp")
      ),
      N_default = 200L,
      sbc = FALSE,
      data_fn = .g_b3_hsgp2d_aniso_data,
      notes = "Item 21: 2D anisotropic HSGP (k=4, c=1.5, iso=FALSE)"
    ),
    list(
      name = "b15_gp_hsgp_by_gr",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ fac + gp(x1, by = fac, k = 6, c = 1.5, gr = TRUE)),
      # With the default priors R-hat exceeds 1.01 in 17.5% of 200 CmdStan fits
      # of one dataset, and in 14.5% of 200 GPU fits.
      prior = .g_b3_gp_priors(c("gpx1faca", "gpx1facb")),
      N_default = 160L,
      sbc = FALSE,
      data_fn = .g_b3_hsgp_by_gr_data,
      notes = "Item 21: HSGP with by=fac and gr=TRUE (compressed Nsubgp=20 per level)"
    ),
    list(
      name = "b16_gp_hsgp_matern32",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ gp(x1, k = 8, c = 1.5, cov = "matern32")),
      # With the default priors both samplers have weak tails (400 chains each:
      # 5% quantile of the 4-chain tail ESS of lscale 184 CmdStan, 117 GPU).
      prior = c(
        brms::prior_string("lognormal(-0.5, 0.3)", class = "lscale", coef = "gpx1"),
        brms::prior_string("normal(0, 1)", class = "sdgp")
      ),
      N_default = 160L,
      sbc = TRUE,
      data_fn = .g_b3_hsgp_m32_data,
      notes = "Item 21: 1D HSGP Matern 3/2 (k=8, c=1.5)"
    ),
    list(
      name = "b17_gp_exact_2d_aniso",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ gp(x1, x2, iso = FALSE, scale = FALSE, gr = TRUE)),
      prior = c(
        brms::prior_string("lognormal(0.7, 0.35)", class = "lscale", coef = "gpx1x2x1"),
        brms::prior_string("lognormal(0.7, 0.35)", class = "lscale", coef = "gpx1x2x2"),
        brms::prior_string("normal(0, 1.5)", class = "sdgp")
      ),
      N_default = 64L,
      sbc = FALSE,
      data_fn = .g_b3_exact2d_aniso_data,
      notes = "Item 21: exact small-N 2D anisotropic GP (iso=FALSE, 16 locs x 4 reps, gr=TRUE)"
    ),
    list(
      name = "b51_gp_exact_by_numeric",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ gp(xw, by = z, scale = FALSE)),
      prior = .g_b3_gp_priors("gpxwz", 1.5),
      N_default = 120L,
      sbc = TRUE,
      data_fn = .g_b3_by_num_data,
      notes = "exact GP multiplied by a numeric by-variable"
    ),
    list(
      name = "b52_gp_hsgp_by_numeric",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ gp(x1, by = z, k = 8, c = 1.5)),
      prior = .g_b3_gp_priors("gpx1z"),
      N_default = 120L,
      sbc = TRUE,
      data_fn = .g_b3_by_num_data,
      notes = "HSGP multiplied by a numeric by-variable"
    ),
    list(
      name = "b53_gp_exact_by_factor",
      tier = "B",
      family = stats::gaussian(),
      formula = brms::bf(y ~ fac + gp(xw, by = fac, scale = FALSE)),
      prior = c(brms::prior_string("normal(0, 1)", class = "b"),
                .g_b3_gp_priors(c("gpxwfaca", "gpxwfacb"), 1.5)),
      N_default = 120L,
      sbc = TRUE,
      data_fn = .g_b3_by_fac_data,
      notes = "one exact GP per factor level"
    ),
    list(
      name = "b54_gp_hsgp_by_factor_bernoulli",
      tier = "B",
      family = brms::bernoulli(),
      formula = brms::bf(bin ~ fac + gp(x1, by = fac, k = 8, c = 1.5) +
                           gp(x2, k = 6, c = 1.5, cov = "matern32") + (1 | g)),
      prior = .g_b3_gp_priors(c("gpx1faca", "gpx1facb", "gpx2")),
      N_default = 360L,
      sbc = FALSE,
      data_fn = .g_b3_by_fac_data,
      notes = "one HSGP per factor level, a second HSGP and a group-level term"
    ),
    list(
      name = "b55_gp_hsgp_2d_bernoulli",
      tier = "B",
      family = brms::bernoulli(),
      formula = brms::bf(y ~ x1 + gp(x1, x2, k = 6, c = 1.5)),
      prior = c(brms::prior_string("normal(0, 1)", class = "b"), .g_b3_gp_priors("gpx1x2")),
      N_default = 300L,
      sbc = TRUE,
      data_fn = .g_b3_product_data,
      notes = "two-dimensional HSGP, stored as the product of two tables"
    ),
    list(
      name = "b56_smooth_t2_re_bernoulli",
      tier = "B",
      family = brms::bernoulli(),
      formula = brms::bf(y ~ t2(x1, x2, bs = "ps", k = c(8, 8)) + (1 | g)),
      prior = c(brms::prior_string("normal(0, 1)", class = "b"),
                brms::prior_string("exponential(1.5)", class = "sds"),
                brms::prior_string("exponential(1.5)", class = "sd")),
      N_default = 300L,
      sbc = FALSE,
      data_fn = .g_b3_product_data,
      notes = "t2() whose doubly penalised block is stored as a product, with a group-level term"
    )
  )
}
