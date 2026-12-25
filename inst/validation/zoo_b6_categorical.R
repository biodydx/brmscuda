# ==============================================================================
# zoo_b6_categorical.R — Item 24 (Tier B): Categorical (multinomial softmax)
#   3-category, 4-category with per-dpar priors, custom refcat, and Kc=0.
# ==============================================================================

.g_b6_cat_sim <- function(seed, N, cats, B_mat, int_v, ref_idx = 1L) {
  set.seed(seed)
  ncat <- length(cats)
  P <- nrow(B_mat)
  X <- if (P > 0L) matrix(rnorm(N * P), nrow = N, ncol = P) else matrix(0, nrow = N, ncol = 0L)
  eta <- matrix(0.0, nrow = N, ncol = ncat)
  non_ref <- setdiff(seq_len(ncat), ref_idx)
  for (ci in seq_along(non_ref)) {
    k <- non_ref[ci]
    eta[, k] <- int_v[ci] + if (P > 0L) as.numeric(X %*% B_mat[, ci]) else 0.0
  }
  y_int <- integer(N)
  for (n in seq_len(N)) {
    e <- eta[n, ] - max(eta[n, ])
    p <- exp(e) / sum(exp(e))
    y_int[n] <- sample.int(ncat, 1L, prob = p)
  }
  df <- data.frame(y = factor(cats[y_int], levels = cats))
  if (P >= 1L) df$x1 <- X[, 1L]
  if (P >= 2L) df$x2 <- X[, 2L]
  df
}

zoo_b6_categorical <- function() {
  list(
    list(
      name = "b29_cat_3cat",
      tier = "B",
      family = brms::categorical(),
      formula = brms::bf(y ~ x1 + x2),
      prior = c(
        brms::prior_string("normal(0, 1.5)", class = "b", dpar = "mub"),
        brms::prior_string("normal(0, 1.5)", class = "b", dpar = "muc")
      ),
      N_default = 200L,
      sbc = TRUE,
      data_fn = function(seed, N) .g_b6_cat_sim(
        seed, N, c("a", "b", "c"),
        B_mat = cbind(c(0.8, -0.5), c(-0.7, 0.9)),
        int_v = c(0.2, -0.3)
      ),
      notes = "Item 24: 3-category categorical(logit) with 2 predictors"
    ),
    list(
      name = "b30_cat_4cat_priors",
      tier = "B",
      family = brms::categorical(),
      formula = brms::bf(y ~ x1),
      prior = c(
        brms::prior_string("normal(0, 1.5)", class = "b", dpar = "mu2"),
        brms::prior_string("normal(0, 1.5)", class = "b", dpar = "mu3"),
        brms::prior_string("normal(0, 1.5)", class = "b", dpar = "mu4"),
        brms::prior_string("normal(0, 2)", class = "Intercept", dpar = "mu2"),
        brms::prior_string("normal(0, 2)", class = "Intercept", dpar = "mu3"),
        brms::prior_string("normal(0, 2)", class = "Intercept", dpar = "mu4")
      ),
      N_default = 240L,
      sbc = TRUE,
      data_fn = function(seed, N) .g_b6_cat_sim(
        seed, N, c("1", "2", "3", "4"),
        B_mat = rbind(c(0.9, -0.6, 0.3)),
        int_v = c(0.1, -0.2, 0.3)
      ),
      notes = "Item 24: 4-category categorical(logit) with per-dpar b & Intercept priors"
    ),
    list(
      name = "b31_cat_refcat_b",
      tier = "B",
      family = brms::categorical(refcat = "b"),
      formula = brms::bf(y ~ x1 + x2),
      prior = c(
        brms::prior_string("normal(0, 1.5)", class = "b", dpar = "mua"),
        brms::prior_string("normal(0, 1.5)", class = "b", dpar = "muc")
      ),
      N_default = 200L,
      sbc = FALSE,
      data_fn = function(seed, N) .g_b6_cat_sim(
        seed, N, c("a", "b", "c"),
        B_mat = cbind(c(-0.8, 0.5), c(0.6, 0.8)),
        int_v = c(-0.2, 0.3),
        ref_idx = 2L
      ),
      notes = "Item 24: categorical(refcat='b') non-default reference category"
    ),
    list(
      name = "b32_cat_kc0",
      tier = "B",
      family = brms::categorical(),
      formula = brms::bf(y ~ 1),
      prior = NULL,
      N_default = 180L,
      sbc = FALSE,
      data_fn = function(seed, N) .g_b6_cat_sim(
        seed, N, c("a", "b", "c"),
        B_mat = matrix(0, nrow = 0L, ncol = 2L),
        int_v = c(0.3, -0.4)
      ),
      notes = "Item 24: intercept-only (Kc=0) 3-category categorical(logit)"
    ),
    list(
      name = "b33_cat_re_corr",
      tier = "B",
      family = brms::categorical(),
      formula = brms::bf(y ~ x1 + (1 + x1 | g)),
      prior = .b6_re_priors(),
      N_default = 400L,
      sbc = FALSE,
      data_fn = .g_b6_cat_re,
      notes = "categorical with correlated group-level intercept and slope per category"
    ),
    list(
      name = "b34_cat_re_id",
      tier = "B",
      family = brms::categorical(),
      formula = brms::bf(y ~ x1 + (1 | ID | g)),
      prior = .b6_re_priors(),
      N_default = 400L,
      sbc = FALSE,
      data_fn = .g_b6_cat_re,
      notes = "categorical with group-level intercepts correlated across categories"
    ),
    list(
      name = "b35_cat_re_two_offset",
      tier = "B",
      family = brms::categorical(),
      formula = brms::bf(y | weights(w) ~ x1 + offset(o) + (1 | g) + (1 + x1 || h)),
      prior = .b6_re_priors(cor = FALSE),
      N_default = 400L,
      sbc = FALSE,
      data_fn = .g_b6_cat_re,
      notes = "categorical with two grouping factors, offset and weights"
    )
  )
}

.b6_re_priors <- function(cor = TRUE) {
  p <- do.call(c, lapply(c("mub", "muc"), function(d) c(
    brms::prior_string("normal(0, 1.5)", class = "b", dpar = d),
    brms::prior_string("normal(0, 1.5)", class = "Intercept", dpar = d),
    brms::prior_string("normal(0, 1)", class = "sd", dpar = d))))
  if (cor) c(p, brms::prior_string("lkj(2)", class = "cor")) else p
}

.g_b6_cat_re <- function(seed, N) {
  set.seed(seed)
  d <- data.frame(x1 = rnorm(N), o = rnorm(N, 0, 0.3), w = runif(N, 0.5, 1.5),
                  g = factor(rep_len(1:20, N)), h = factor(sample(8, N, TRUE)))
  u <- matrix(rnorm(40, 0, 0.7), 20)
  eta <- cbind(0, 0.3 + 0.7 * d$x1 + u[d$g, 1], -0.2 - 0.5 * d$x1 + u[d$g, 2])
  gum <- matrix(-log(-log(runif(3 * N))), N)
  d$y <- factor(c("a", "b", "c")[max.col(eta + gum)], levels = c("a", "b", "c"))
  d
}
