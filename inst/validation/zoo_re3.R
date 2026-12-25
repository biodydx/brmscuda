# ==============================================================================
# zoo_re3.R — P3.7 item 3: TWO group-level terms.
#   a22: (1|g) + (1|g2)      — two independent random intercepts
#   a23: (1|g/g2)            — nested; brms expands it to (1|g) + (1|g:g2)
#
# Same entry format as zoo_a0.R / zoo_re.R / zoo_re2.R (see their headers);
# picked up automatically by every gate script via zoo_load.R.
#
# Scope contract (R/ir.R .brmscuda_a0_check): up to two group-level terms,
# random intercepts only (M_t == 1), no correlations (NC_t == 0). The Stan
# layout is pinned by probe_re_multi_layout.out: parameters are
# INTERLEAVED in Stan order (sd_1, z_1, sd_2, z_2) and the transformed
# parameters follow term order (r_1_1, r_2_1, lprior); the per-term sd prior
# (student_t(3, 0, 2.5) + 0-truncation each) is pinned by
# probe_re_multi_prior.out (prior_summary group rows in Stan term
# order: g, g2 / g, g:g2).
# ==============================================================================

.zoo_re3_data <- function(seed, N, G1 = 6L, G2 = 4L,
                          sd_g1 = 0.6, sd_g2 = 0.4, nested = FALSE) {
  set.seed(seed)
  g <- factor(sample(seq_len(G1), N, replace = TRUE))
  g2 <- factor(sample(seq_len(G2), N, replace = TRUE))
  b1 <- stats::rnorm(G1, 0, sd_g1)
  if (nested) {
    # (1|g/g2): term 2 is the g:g2 INTERACTION — a random effect per
    # observed (g, g2) combination (brms builds J_2 over the combinations)
    key <- paste(g, g2, sep = ".")
    uk <- unique(key)
    b2 <- stats::rnorm(length(uk), 0, sd_g2)
    b_g2 <- b2[match(key, uk)]
  } else {
    b_g2 <- stats::rnorm(G2, 0, sd_g2)[as.integer(g2)]
  }
  x1 <- stats::rnorm(N)
  mu <- 0.3 + 0.7 * x1 + b1[as.integer(g)] + b_g2
  data.frame(y = stats::rnorm(N, mu, 0.9), x1 = x1, g = g, g2 = g2)
}

zoo_re3 <- function() {
  list(
    list(
      name = "a22_re_multi_gaussian",
      tier = "RE",
      family = stats::gaussian(),
      formula = bf(y ~ x1 + (1 | g) + (1 | g2)),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) .zoo_re3_data(seed, N, nested = FALSE),
      notes = paste("gaussian (1|g) + (1|g2): two independent random",
                    "intercepts. Stan layout interleaved (sd_1, z_1, sd_2,",
                    "z_2); each term gathers its own z_t via J_t and adds",
                    "sd_t * z_t[J_t[n]] * Z_t_1[n] to mu; two std_normal",
                    "model terms; two sd priors (student_t(3, 0, 2.5) with",
                    "the 0-truncation constant per term)")
    ),
    list(
      name = "a23_re_nested_gaussian",
      tier = "RE",
      family = stats::gaussian(),
      formula = bf(y ~ x1 + (1 | g/g2)),
      prior = NULL,
      N_default = 200L,
      data_fn = function(seed, N) .zoo_re3_data(seed, N, nested = TRUE),
      notes = paste("gaussian (1|g/g2): brms expands the nested form to two",
                    "terms — (1|g) over the outer levels and (1|g:g2) over",
                    "the OBSERVED interaction combinations (N_2 = number of",
                    "observed g:g2 levels, not G1*G2). Same engine path as",
                    "a22; pins that term 2's J_2 indexes combinations")
    )
  )
}