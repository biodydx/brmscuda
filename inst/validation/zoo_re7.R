# ==============================================================================
# zoo_re7.R — item 7: group-specific / per-coef sd priors; lkj priors.
#   a30: gaussian (1|g1)+(1|g2) with DIFFERENT sd priors per group term
#        (student_t(3,0,1) on g1, cauchy(0,2) on g2).
#   a31: gaussian (1+x1|g) with lkj_corr_cholesky(eta = 2) (brms's default
#        eta = 1 makes the LKJ density constant; item 7 generalises to ANY
#        eta — the engine emits the full do_lkj_constant + (2*eta-2)*log(L[2,2])
#        cholesky density).
#
# Same entry format as the other zoo corpora (see zoo_a0.R / zoo_re6.R);
# picked up automatically by every gate script via zoo_load.R.
#
# Scope notes:
#   * group-specific sd priors are PER-TERM descriptors — Stan emits
#     student_t_lpdf(sd_1 | 3, 0, 1) and cauchy_lpdf(sd_2 | 0, 2) separately,
#     each with its own -M_t*lccdf(0) truncation; the IR's per-term sd prior
#     resolution (res_sd$groups in Stan term order) already carries them.
#   * coef-specific sd priors are REJECTED BY BRMS ITSELF ("priors do not
#     correspond to any model parameter") before the IR sees them, so there is
#     no Stan layout to support — documented, not implemented.
#   * lkj(eta) is internally converted by brms to lkj_corr_cholesky(eta); the
#     only new Stan element is lkj_corr_cholesky_lpdf(L_1 | eta) with eta != 1.
# ==============================================================================

# NR-2 group bump (2026-12-12): a30 first ran G1 = 4 / G2 = 3 and hard-failed
# full G3 on the ESS checks — at those few levels BOTH backends miss the 400
# tail-ESS floor (Stan oracle min ESS 37/163/328 over the 1000/2000/4000 ladder
# rungs, GPU/Stan tail ratio 0.08-0.34) while mean/sd/q parity is exact (0/48).
# NR-2 prescribes changing the DATA (more groups / obs), NEVER the gate. Bumped
# to 8/6 — above the item-3 a22/a23 6/4 configuration that passed G3 at 1000
# draws with ratio ~0.68. The feature under test (two
# group terms with DIFFERENT sd priors) and N are unchanged.
.zoo_re7a_data <- function(seed, N, G1 = 8L, G2 = 6L, sd1 = 0.8, sd2 = 0.4) {
  set.seed(seed)
  g1 <- factor(sample(seq_len(G1), N, replace = TRUE))
  g2 <- factor(sample(seq_len(G2), N, replace = TRUE))
  b1 <- stats::rnorm(G1, 0, sd1)[as.integer(g1)]
  b2 <- stats::rnorm(G2, 0, sd2)[as.integer(g2)]
  x1 <- stats::rnorm(N)
  mu <- 0.5 + 1.2 * x1 + b1 + b2
  data.frame(y = stats::rnorm(N, mean = mu, sd = 1), x1 = x1, g1 = g1, g2 = g2)
}

.zoo_re7b_data <- function(seed, N, G = 12L, sd_g = 0.8, sd_slope = 0.5,
                           rho = 0.5) {
  set.seed(seed)
  gid <- sample(seq_len(G), N, replace = TRUE)
  Lg <- matrix(c(1, rho, 0, sqrt(1 - rho^2)), 2L, 2L)
  eps <- matrix(stats::rnorm(2L * G), 2L, G)
  b <- diag(c(sd_g, sd_slope)) %*% Lg %*% eps
  b_g <- b[1L, ]
  b_s <- b[2L, ]
  x1 <- stats::rnorm(N)
  mu <- 0.5 + 1.2 * x1 + b_g[gid] + b_s[gid] * x1
  data.frame(y = stats::rnorm(N, mean = mu, sd = 1), x1 = x1,
             g = factor(gid))
}

zoo_re7 <- function() {
  list(
    list(
      name = "a30_re_groupsd_gaussian",
      tier = "RE",
      family = stats::gaussian(),
      formula = bf(y ~ x1 + (1 | g1) + (1 | g2)),
      prior = c(prior(student_t(3, 0, 1), class = "sd", group = "g1"),
                prior(cauchy(0, 2), class = "sd", group = "g2")),
      N_default = 200L,
      sbc = TRUE,
      data_fn = function(seed, N) .zoo_re7a_data(seed, N),
      notes = paste("gaussian (1|g1)+(1|g2) with DIFFERENT sd priors per",
                    "group term: student_t(3,0,1) on sd_1, cauchy(0,2) on",
                    "sd_2 (group-specific class-sd priors). Stan emits each",
                    "term's prior separately with its own -M_t*lccdf(0)",
                    "truncation; the IR per-term sd resolution carries them")
    ),
    list(
      name = "a31_re_lkj2_gaussian",
      tier = "RE",
      family = stats::gaussian(),
      formula = bf(y ~ x1 + (1 + x1 | g)),
      prior = prior(lkj_corr_cholesky(2), class = "cor"),
      N_default = 200L,
      sbc = TRUE,
      data_fn = function(seed, N) .zoo_re7b_data(seed, N),
      notes = paste("gaussian (1+x1|g) with lkj_corr_cholesky(eta = 2): the",
                    "FULL LKJ cholesky density do_lkj_constant(eta,2) +",
                    "(2*eta-2)*log(L[2,2]) (eta != 1 is non-constant, unlike",
                    "brms's default eta = 1); rho = 0.5 correlated data")
    )
  )
}