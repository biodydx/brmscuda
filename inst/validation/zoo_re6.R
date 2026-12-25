# ==============================================================================
# zoo_re6.R — item 6: gr(g, by=), by-factor-grouped random intercepts.
#   a28: gaussian (1|gr(g, by=by))
#   a29: bernoulli (1|gr(g, by=by))
#
# Same entry format as the other zoo corpora (see zoo_a0.R / zoo_re5.R);
# picked up automatically by every gate script via zoo_load.R.
#
# Scope contract (R/ir.R .brmscuda_a0_check): the group levels of g are NESTED
# within the levels of the by-factor `by`; brms fits ONE sd per (coefficient,
# by-level), so sd_1 is `matrix<lower=0>[M_1, Nby_1]` (one sd column per by
# level) instead of the non-by `vector<lower=0>[M_1]`. The Stan layout is
# pinned by probe_gr_by_full.out:
#   matrix<lower=0>[M_1, Nby_1] sd_1;   array[M_1] vector[N_1] z_1;
#   standata adds Nby_1 (int) + Jby_1 (array[N_1] int, by level per group).
#   r_1_1 = transpose(sd_1[1, Jby_1]) .* z_1[1];  (group j uses sd_1[1, Jby_1[j]])
#   lprior += student_t_lpdf(to_vector(sd_1) | 3, 0, 2.5)
#             - M_1 * student_t_lccdf(0 | 3, 0, 2.5);   (truncation coeff = M_1)
#   MODEL block: std_normal_lpdf(z_1[1]).
# The sd flat q is COLUMN-major: element (coeff m, by level b) at
# (b-1)*M_1 + m; the gather picks sd_1[m, Jby_1[group]]. The CORRELATED
# + by form (scale_r_cor_by, array[Nby] cholesky_factor_corr) is rejected
# until a later item (R/ir.R .brmscuda_a0_check).
# ==============================================================================

.zoo_re6_data <- function(seed, N, Gpb = 4L, sd_A = 0.5, sd_B = 1.2,
                          family = c("gaussian", "bernoulli")) {
  family <- match.arg(family)
  set.seed(seed)
  by_lab <- rep(c("A", "B"), length.out = N)
  by <- factor(by_lab)
  # group levels nested within by: "A_1".."A_Gpb", "B_1".."B_Gpb"
  g_lab <- character(N)
  for (bl in c("A", "B")) {
    idx <- which(by_lab == bl)
    g_lab[idx] <- paste0(bl, "_",
                         sample(seq_len(Gpb), length(idx), replace = TRUE))
  }
  g <- factor(g_lab)
  # per-group intercept sd keyed by the group's by level (exercises the by
  # gather: A groups draw sd_1[., A], B groups sd_1[., B])
  gsd <- vapply(levels(g), function(gl)
    if (substr(gl, 1L, 1L) == "A") sd_A else sd_B, numeric(1))
  b_g <- stats::rnorm(length(gsd), 0, gsd)
  x1 <- stats::rnorm(N)
  mu <- 0.5 + 1.2 * x1 + b_g[as.integer(g)]
  if (family == "bernoulli") {
    data.frame(y = stats::rbinom(N, 1L, plogis(mu)), x1 = x1,
               g = g, by = by)
  } else {
    data.frame(y = stats::rnorm(N, mean = mu, sd = 1), x1 = x1,
               g = g, by = by)
  }
}

zoo_re6 <- function() {
  list(
    list(
      name = "a28_re_by_gaussian",
      tier = "RE",
      family = stats::gaussian(),
      formula = bf(y ~ x1 + (1 | gr(g, by = by))),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = function(seed, N) .zoo_re6_data(seed, N, family = "gaussian"),
      notes = paste("gaussian (1|gr(g, by=by)): by-factor-grouped random",
                    "intercepts. sd_1 is matrix<lower=0>[1, Nby_1] (LB,",
                    "COLUMN-major q); standata adds Nby_1 + Jby_1 (array[N_1]",
                    "by level per group); gather uses sd_1[1, Jby_1[group]];",
                    "sd prior student_t(3, 0, 2.5) over to_vector(sd_1) with",
                    "-1*lccdf truncation; std_normal on z_1 in MODEL block")
    ),
    list(
      name = "a29_re_by_bernoulli",
      tier = "RE",
      family = brms::bernoulli(),
      formula = bf(y ~ x1 + (1 | gr(g, by = by))),
      prior = NULL,
      N_default = 200L,
      sbc = TRUE,
      data_fn = function(seed, N) .zoo_re6_data(seed, N, family = "bernoulli"),
      notes = paste("bernoulli (1|gr(g, by=by)): same by-grouped sd layout",
                    "as a28 (the RE gather/prior codegen is family-agnostic);",
                    "pins the logit-link composition with the by-factor",
                    "random intercept (no sigma parameter in this family)")
    )
  )
}