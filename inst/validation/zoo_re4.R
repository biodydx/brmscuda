# ==============================================================================
# zoo_re4.R — item 4: (1+x||g), DIAGONAL random intercept + random slope.
#   a24: gaussian (1+x1||g)
#   a25: bernoulli (1+x1||g)
#
# Same entry format as zoo_a0.R / zoo_re.R / zoo_re2.R / zoo_re3.R (see their
# headers); picked up automatically by every gate script via zoo_load.R.
#
# Scope contract (R/ir.R .brmscuda_a0_check): M_t == 2 DIAGONAL coefficients
# in ONE term (the || form). The Stan layout is the diagonal branch of
# stan-predictor.R:
#   vector<lower=0>[M_1] sd_1;   array[M_1] vector[N_1] z_1;
#   r_1_m = sd_1[m] * z_1[m] (transformed parameters, one per coefficient),
#   mu[n] += r_1_1[J_1[n]] * Z_1_1[n] + r_1_2[J_1[n]] * Z_1_2[n],
#   std_normal_lpdf(z_1[m]) per m in the MODEL block, sd prior
#   student_t(3, 0, 2.5) vectorised with -M_1*lccdf(0|3, 0, 2.5) truncation.
# Z_1_1 is the all-1 intercept column, Z_1_2 the per-observation x values
#. The standata is IDENTICAL for (1+x||g) and
# the correlated (1+x|g); the class-"L" prior_summary row is the rejection
# signal for the correlated form — a24/a25
# must stay diagonal.
# ==============================================================================

.zoo_re4_data <- function(seed, N, G = 12L, sd_g = 0.8, sd_slope = 0.5,
                          family = c("gaussian", "bernoulli")) {
  family <- match.arg(family)
  set.seed(seed)
  gid <- sample(seq_len(G), N, replace = TRUE)
  b_g <- stats::rnorm(G, 0, sd_g)        # group intercepts
  b_s <- stats::rnorm(G, 0, sd_slope)    # group slopes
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

zoo_re4 <- function() {
  list(
    list(
      name = "a24_re_slope_gaussian",
      tier = "RE",
      family = stats::gaussian(),
      formula = bf(y ~ x1 + (1 + x1 || g)),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) .zoo_re4_data(seed, N, family = "gaussian"),
      notes = paste("gaussian (1+x1||g): ONE term with M_1 == 2 diagonal",
                    "coefficients. Gather is an index over the diagonal:",
                    "mu[n] += sum_m sd_1[m] * z_1[m, J_1[n]] * Z_1_m[n]",
                    "(Stan's dense-indicator form is algebraically",
                    "identical); z_1 is array[2] vector[N_1] (flat q, 2*N_1",
                    "elements), sd_1 vector<lower=0>[2] (LB transform),",
                    "std_normal_lpdf per z_1[m] in the MODEL block, sd prior",
                    "student_t(3, 0, 2.5) with -2*lccdf truncation, two",
                    "transformed-parameter vectors r_1_1 and r_1_2")
    ),
    list(
      name = "a25_re_slope_bernoulli",
      tier = "RE",
      family = brms::bernoulli(),
      formula = bf(y ~ x1 + (1 + x1 || g)),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) .zoo_re4_data(seed, N, family = "bernoulli"),
      notes = paste("bernoulli (1+x1||g): same M_1 == 2 diagonal RE layout",
                    "as a24 (the RE gather/prior codegen is family-",
                    "agnostic); pins the logit-link composition with the",
                    "random slope (no sigma parameter in this family)")
    )
  )
}