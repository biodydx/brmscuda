# ==============================================================================
# zoo_re2.R — P3.7 item 2: random intercepts for the non-gaussian families
# (bernoulli logit, poisson log, binomial logit with trials).
#
# Same entry format as zoo_a0.R / zoo_re.R (see their headers); picked up
# automatically by every gate script via zoo_load.R.
#
# Scope contract (R/ir.R .brmscuda_a0_check): one random intercept, M_1 == 1,
# NC_1 == 0, families gaussian/bernoulli/poisson/binomial. The RE layout,
# sd prior, index gather and converter columns are family-agnostic — pinned
# against a fresh CmdStan oracle by probe_re_families_layout.{R,out}
# (identical skeleton b/Intercept/sd_1/z_1 -> r_1_1/lprior/b_Intercept for
# all three families; the likelihood consumes the RE-augmented eta via
# bernoulli_logit_glm_lpmf / poisson_log_glm_lpmf / binomial_logit_lpmf).
# ==============================================================================

.zoo_re2_data <- function(seed, N, G = 12L, sd_g = 0.8,
                          fam = c("bernoulli", "poisson", "binomial")) {
  fam <- match.arg(fam)
  set.seed(seed)
  gid <- sample(seq_len(G), N, replace = TRUE)
  b_g <- rnorm(G, 0, sd_g)          # group intercepts
  x1 <- rnorm(N)
  if (fam == "bernoulli") {
    mu <- stats::plogis(0.3 + 0.8 * x1 + b_g[gid])
    data.frame(y = stats::rbinom(N, 1L, mu), x1 = x1, g = factor(gid))
  } else if (fam == "poisson") {
    lam <- exp(0.1 + 0.4 * x1 + 0.5 * b_g[gid])
    data.frame(y = stats::rpois(N, lam), x1 = x1, g = factor(gid))
  } else {
    mu <- stats::plogis(0.3 + 0.8 * x1 + b_g[gid])
    data.frame(y = stats::rbinom(N, 5L, mu), n = rep(5L, N),
               x1 = x1, g = factor(gid))
  }
}

zoo_re2 <- function() {
  list(
    list(
      name = "a19_re_intercept_bernoulli",
      tier = "RE",
      family = brms::bernoulli(),
      formula = bf(y ~ x1 + (1 | g)),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) .zoo_re2_data(seed, N, fam = "bernoulli"),
      notes = paste("bernoulli(logit) (1|g): RE index gather feeding the",
                    "fused bernoulli_logit likelihood (Stan passes the",
                    "RE-augmented offset mu to bernoulli_logit_glm_lpmf);",
                    "no sigma; sd prior student_t(3, 0, 2.5) + 0-truncation")
    ),
    list(
      name = "a20_re_intercept_poisson",
      tier = "RE",
      family = stats::poisson(),
      formula = bf(y ~ x1 + (1 | g)),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) .zoo_re2_data(seed, N, fam = "poisson"),
      notes = paste("poisson(log) (1|g): RE index gather feeding the",
                    "fused poisson_log likelihood (Stan passes the",
                    "RE-augmented offset mu to poisson_log_glm_lpmf);",
                    "no sigma; count response (Y can be 0)")
    ),
    list(
      name = "a21_re_intercept_binomial",
      tier = "RE",
      family = stats::binomial(),
      formula = bf(y | trials(n) ~ x1 + (1 | g)),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) .zoo_re2_data(seed, N, fam = "binomial"),
      notes = paste("binomial(logit, trials) (1|g): RE index gather feeding",
                    "binomial_logit_lpmf on (Y, n) — Stan computes mu =",
                    "Intercept + Xc*b + r_1_1*Z then the plain binomial_logit",
                    "lpmf (no fused form carries the group effects); trials",
                    "standata element; no sigma")
    )
  )
}