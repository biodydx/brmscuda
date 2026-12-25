# ==============================================================================
# zoo_b5_ordinal.R — Item 23 (+ Item 22 cs()): Ordinal families
#   cumulative, sratio, cratio, acat x logit/probit/cloglog + cs() + (1|g).
# ==============================================================================

.g_b5_ord_sim <- function(seed, N, fam, link, with_cs = FALSE, with_re = FALSE) {
  set.seed(seed)
  x1 <- rnorm(N)
  x2 <- rnorm(N)
  eta <- 0.8 * x1 + if (!with_cs) -0.5 * x2 else 0.0
  g <- NULL
  if (with_re) {
    G <- 10L
    g <- factor(rep(seq_len(G), length.out = N))
    u <- rnorm(G, 0, 0.5)
    eta <- eta + u[as.integer(g)]
  }
  thres_base <- c(-1.1, 0.1, 1.3)
  bcs_true <- c(0.6, -0.2, -0.7)
  link_F <- function(z) {
    if (link == "logit") stats::plogis(z)
    else if (link == "probit") stats::pnorm(z)
    else -expm1(-exp(z))
  }
  y <- integer(N)
  for (n in seq_len(N)) {
    th <- if (with_cs) thres_base - x2[n] * bcs_true else thres_base
    if (fam == "cumulative") {
      F_v <- link_F(th - eta[n])
      p <- c(F_v[1], diff(F_v), 1 - F_v[length(F_v)])
    } else if (fam == "sratio") {
      F_v <- link_F(th - eta[n])
      p <- numeric(length(th) + 1L)
      surv <- 1.0
      for (k in seq_along(th)) { p[k] <- surv * F_v[k]; surv <- surv * (1 - F_v[k]) }
      p[length(th) + 1L] <- surv
    } else if (fam == "cratio") {
      F_v <- link_F(eta[n] - th)
      p <- numeric(length(th) + 1L)
      surv <- 1.0
      for (k in seq_along(th)) { p[k] <- surv * (1 - F_v[k]); surv <- surv * F_v[k] }
      p[length(th) + 1L] <- surv
    } else {
      q <- link_F(eta[n] - th)
      p <- numeric(length(th) + 1L)
      for (k in seq_along(p)) {
        pk <- 1.0
        if (k > 1L) pk <- pk * prod(q[1:(k - 1L)])
        if (k <= length(th)) pk <- pk * prod(1 - q[k:length(th)])
        p[k] <- pk
      }
      p <- p / sum(p)
    }
    p <- pmax(p, 1e-12); p <- p / sum(p)
    y[n] <- sample.int(length(p), 1L, prob = p)
  }
  df <- data.frame(y = y, x1 = x1, x2 = x2)
  if (with_re) df$g <- g
  df
}

zoo_b5_ordinal <- function() {
  list(
    list(
      name = "b22_ord_cum_logit",
      tier = "B",
      family = brms::cumulative("logit"),
      formula = brms::bf(y ~ x1 + x2),
      prior = brms::prior_string("normal(0, 1.5)", class = "b"),
      N_default = 200L,
      sbc = TRUE,
      data_fn = function(seed, N) .g_b5_ord_sim(seed, N, "cumulative", "logit"),
      notes = "Item 23: cumulative(logit) ordered[3] thresholds"
    ),
    list(
      name = "b23_ord_cum_probit",
      tier = "B",
      family = brms::cumulative("probit"),
      formula = brms::bf(y ~ x1 + x2),
      prior = brms::prior_string("normal(0, 1.5)", class = "b"),
      N_default = 200L,
      sbc = TRUE,
      data_fn = function(seed, N) .g_b5_ord_sim(seed, N, "cumulative", "probit"),
      notes = "Item 23: cumulative(probit) ordered[3] thresholds"
    ),
    list(
      name = "b24_ord_cum_cloglog",
      tier = "B",
      family = brms::cumulative("cloglog"),
      formula = brms::bf(y ~ x1 + x2),
      prior = brms::prior_string("normal(0, 1.5)", class = "b"),
      N_default = 200L,
      sbc = FALSE,
      data_fn = function(seed, N) .g_b5_ord_sim(seed, N, "cumulative", "cloglog"),
      notes = "Item 23: cumulative(cloglog) ordered[3] thresholds"
    ),
    list(
      name = "b25_ord_sratio_cs",
      tier = "B",
      family = brms::sratio("logit"),
      formula = brms::bf(y ~ x1 + cs(x2)),
      prior = c(
        brms::prior_string("normal(0, 1.5)", class = "b"),
        brms::prior_string("normal(0, 2)", class = "Intercept")
      ),
      N_default = 240L,
      sbc = TRUE,
      data_fn = function(seed, N) .g_b5_ord_sim(seed, N, "sratio", "logit", with_cs = TRUE),
      notes = "Item 22+23: sratio(logit) with category-specific cs(x2)"
    ),
    list(
      name = "b26_ord_cratio_probit_cs",
      tier = "B",
      family = brms::cratio("probit"),
      formula = brms::bf(y ~ x1 + cs(x2)),
      prior = brms::prior_string("normal(0, 1.5)", class = "b"),
      N_default = 240L,
      sbc = FALSE,
      data_fn = function(seed, N) .g_b5_ord_sim(seed, N, "cratio", "probit", with_cs = TRUE),
      notes = "Item 22+23: cratio(probit) with category-specific cs(x2)"
    ),
    list(
      name = "b27_ord_acat_cloglog_cs",
      tier = "B",
      family = brms::acat("cloglog"),
      formula = brms::bf(y ~ x1 + cs(x2)),
      prior = brms::prior_string("normal(0, 1.5)", class = "b"),
      N_default = 240L,
      sbc = FALSE,
      data_fn = function(seed, N) .g_b5_ord_sim(seed, N, "acat", "cloglog", with_cs = TRUE),
      notes = "Item 22+23: acat(cloglog) with category-specific cs(x2)"
    ),
    list(
      name = "b28_ord_cum_re",
      tier = "B",
      family = brms::cumulative("logit"),
      formula = brms::bf(y ~ x1 + (1 | g)),
      prior = brms::prior_string("normal(0, 1.5)", class = "b"),
      N_default = 240L,
      sbc = FALSE,
      data_fn = function(seed, N) .g_b5_ord_sim(seed, N, "cumulative", "logit", with_re = TRUE),
      notes = "Item 23: cumulative(logit) + (1|g) random intercept"
    )
  )
}
