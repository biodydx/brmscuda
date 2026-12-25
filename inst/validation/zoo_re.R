# ==============================================================================
# zoo_re.R — P3.7 random-intercept validation corpus (gaussian (1|g) only).
#
# Same entry format as zoo_a0.R (see its header). New corpora are picked up
# automatically by every gate script (zoo_load.R sources all zoo_*.R).
#
# Scope contract (R/ir.R .brmscuda_a0_check): gaussian family, one random
# intercept, M_1 == 1, NC_1 == 0. Out-of-scope RE forms stay on the
# Stan-fallback path and are NOT zoo models.
# ==============================================================================

.zoo_re_data <- function(seed, N, G = 12L, sd_g = 0.8) {
  set.seed(seed)
  gid <- sample(seq_len(G), N, replace = TRUE)
  b_g <- rnorm(G, 0, sd_g)          # group intercepts
  x1 <- rnorm(N)
  mu <- 0.5 + 1.2 * x1 + b_g[gid]
  data.frame(y = rnorm(N, mean = mu, sd = 1), x1 = x1, g = factor(gid))
}

zoo_re <- function() {
  list(
    list(
      name = "a18_re_intercept_gaussian",
      tier = "RE",
      family = stats::gaussian(),
      formula = bf(y ~ x1 + (1 | g)),
      prior = NULL,
      N_default = 200L,
      data_fn = .zoo_re_data,
      notes = paste("gaussian (1|g) random intercept: RE index gather",
                    "(mu[n] += sd_1 * z_1[J_1[n]] * Z_1_1[n], no dense",
                    "indicator), std_normal(z_1) model term, sd_1 LB",
                    "transform + default student_t(3, 0, 2.5) prior with",
                    "the 0-truncation constant, z_1 flat q layout",
                    "(array[1] vector[N_1]), r_1_1 transformed parameter")
    )
  )
}