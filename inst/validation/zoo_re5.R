# ==============================================================================
# zoo_re5.R — item 5: (1+x|g), CORRELATED random intercept + random slope.
#   a26: gaussian (1+x1|g)
#   a27: bernoulli (1+x1|g)
#
# Same entry format as the other zoo corpora (see zoo_a0.R / zoo_re4.R);
# picked up automatically by every gate script via zoo_load.R.
#
# Scope contract (R/ir.R .brmscuda_a0_check + step 3b): the single group-level
# term with M_1 == 2 (the (1+x|g) form) and an lkj_corr_cholesky(eta = 1)
# class-"L" prior (brms's default). The Stan layout is the correlated branch
# of stan-predictor.R:
#   vector<lower=0>[M_1] sd_1;   matrix[M_1, N_1] z_1;   (COLUMN-major q!)
#   cholesky_factor_corr[M_1] L_1;   (K(K-1)/2 = 1 free q value, tanh-based
#     constrain: L = [[1, 0], [tanh(qL), sqrt(1 - tanh(qL)^2)]])
#   r_1 = scale_r_cor(z_1, sd_1, L_1) = transpose(diag_pre_multiply(SD, L)
#     * z_1);  mu[n] += r_1_1[J_1[n]] * Z_1_1[n] + r_1_2[J_1[n]] * Z_1_2[n];
#   lprior += lkj_corr_cholesky_lpdf(L_1 | 1)  — eta = 1 and K = 2 make the
#     L-dependent terms vanish, so it is the constant do_lkj_constant(1, 2);
#   MODEL block: std_normal_lpdf(to_vector(z_1))  (flat per-element, layout-
#     agnostic);
#   generated quantities: Cor_1 = multiply_lower_tri_self_transpose(L_1),
#     cor_1 extracts its lower-triangular off-diagonals (converter item 5).
# The standata is IDENTICAL to the diagonal (1+x||g) form; the class-"L"
# prior_summary row is the signal for the correlated form
#.
# ==============================================================================

.zoo_re5_data <- function(seed, N, G = 12L, sd_g = 0.8, sd_slope = 0.5,
                          rho = 0.6, family = c("gaussian", "bernoulli")) {
  family <- match.arg(family)
  set.seed(seed)
  gid <- sample(seq_len(G), N, replace = TRUE)
  # CORRELATED group effects: (b_g, b_s) ~ N(0, diag(sd) L L^T diag(sd)) with
  # L the Cholesky factor of the correlation [[1, rho], [rho, 1]] — exercises
  # the t/s chain rule away from the identity.
  Lg <- matrix(c(1, rho, 0, sqrt(1 - rho^2)), 2L, 2L)
  eps <- matrix(stats::rnorm(2L * G), 2L, G)
  b <- diag(c(sd_g, sd_slope)) %*% Lg %*% eps
  b_g <- b[1L, ]
  b_s <- b[2L, ]
  x1 <- stats::rnorm(N)
  mu <- 0.5 + 1.2 * x1 + b_g[gid] + b_s[gid] * x1
  if (family == "bernoulli") {
    data.frame(y = stats::rbinom(N, 1L, plogis(mu)), x1 = x1,
               g = factor(gid))
  } else {
    data.frame(y = stats::rnorm(N, mean = mu, sd = 1), x1 = x1,
               g = factor(gid))
  }
}

zoo_re5 <- function() {
  list(
    list(
      name = "a26_re_corr_gaussian",
      tier = "RE",
      family = stats::gaussian(),
      formula = bf(y ~ x1 + (1 + x1 | g)),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = function(seed, N) .zoo_re5_data(seed, N, family = "gaussian"),
      notes = paste("gaussian (1+x1|g): ONE term with M_1 == 2 CORRELATED",
                    "coefficients. z_1 is matrix[2, N_1] (COLUMN-major q,",
                    "dim = NULL), sd_1 vector<lower=0>[2] (LB transform),",
                    "L_1 cholesky_factor_corr[2] (1 free q, tanh constrain,",
                    "logJ = log(1 - t^2)); gather is scale_r_cor:",
                    "re = sd0*z0*Z1 + sd1*(t*z0 + s*z1)*Z2; LKJ(1) prior is",
                    "the constant do_lkj_constant(1, 2); std_normal on",
                    "to_vector(z_1) in the MODEL block; sd prior",
                    "student_t(3, 0, 2.5) with -2*lccdf truncation")
    ),
    list(
      name = "a27_re_corr_bernoulli",
      tier = "RE",
      family = brms::bernoulli(),
      formula = bf(y ~ x1 + (1 + x1 | g)),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = function(seed, N) .zoo_re5_data(seed, N, family = "bernoulli"),
      notes = paste("bernoulli (1+x1|g): same M_1 == 2 correlated RE layout",
                    "as a26 (the RE gather/prior codegen is family-agnostic);",
                    "pins the logit-link composition with the correlated",
                    "random slope (no sigma parameter in this family)")
    )
  )
}