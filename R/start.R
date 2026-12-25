# start.R -- where chains start, and on which scales they first move -----------
#
# Stan starts every chain at U(-2, 2) on the unconstrained scale and expects all
# parameters to vary on a scale of about 1. That suits standardized data. With raw
# data (incomes, years, an age under a log link) such a start can lie so far out that a
# chain spends its whole warmup on the way back, or never returns. Here the sampler gets
# a centre and a scale for each unconstrained parameter: it starts chains at
# centre + scale * U(-2, 2) and uses the scales for its first mass matrix and for the
# value that later ones are shrunk to (inst/cuda/engine/brmscuda_nuts.cuh). The
# density is not touched, so the posterior is the same with any centre and scale.
#
# They come from the size of the response and of the columns of the design, and from
# the priors. Scales are rounded towards 1 to powers of 4, and a centre that the usual
# start region reaches is 0, so that standardized data give exactly Stan's start.
# Parameters without a rule below keep it as well. The exception are links that limit the
# linear predictor, such as identity for a Poisson mean: there chains start near the
# centre, inside the limits.

.start_scale <- function(s) {
  s[!is.finite(s) | s <= 0] <- 1
  4^trunc(log2(s) / 2)
}
.start_centre <- function(m, s) ifelse(is.finite(m) & abs(m) > 4 * s, s * round(m / s), 0)
# centre of log(v) for a positive quantity of about size v
.start_log <- function(v) {
  v[!is.finite(v) | v <= 0] <- 1
  log(4) * trunc(log2(v) / 2)
}

# Location and scale of a prior; for a positive parameter its size and the sd of its
# logarithm. Priors with their mode at zero only limit the size: their sd is NA.
.start_prior <- function(d, positive = FALSE) {
  a <- as.numeric(d$args)
  type <- if (is.null(d)) 0L else as.integer(d$type)
  ls <- switch(as.character(type), "1" = , "3" = , "4" = , "11" = a[1:2], "2" = a[2:3], NULL)
  if (!positive) return(if (is.null(ls)) c(0, Inf) else ls)
  if (!is.null(ls)) return(if (ls[1L] > 2 * ls[2L]) c(ls[1L], ls[2L] / ls[1L]) else c(max(ls[1L], 0) + ls[2L], NA))
  switch(as.character(type), "5" = c(1 / a[1L], NA), "6" = c(a[1L] / a[2L], if (a[1L] > 1) 1 / sqrt(a[1L]) else NA),
    "8" = c(a[2L] / (a[1L] + 1), 1 / sqrt(a[1L])), "9" = c(exp(a[1L]), a[2L]), c(Inf, NA))
}

.start_link <- function(link, mu) {
  switch(link, identity = mu, log = log(mu), inverse = 1 / mu, "1/mu^2" = 1 / mu^2, sqrt = sqrt(mu),
    logit = stats::qlogis(mu), probit = , probit_approx = stats::qnorm(mu), cloglog = log(-log1p(-mu)),
    cauchit = tan(pi * (mu - 0.5)), softplus = mu + log(-expm1(-mu)), squareplus = mu - 1 / mu, NaN)
}

# Centre and scale of a linear predictor, whether its link limits it to one side of zero
# (`limited`), and the size of the response on the scale of its residuals (`unit`).
.start_response <- function(fam, link, y, off = NULL, trials = NULL, denom = NULL) {
  out <- list(m = 0, s = 1, unit = 1, mean = 1, limited = FALSE)
  spread <- function(x) {
    s <- stats::sd(x)
    if (is.finite(s) && s > 0) s else if (any(x != 0)) max(abs(x)) else 1
  }
  if (grepl("lognormal", fam)) {
    y <- log(y[y > 0])
    fam <- "gaussian"
  }
  if (!length(y)) return(out)
  prob <- fam %in% c("bernoulli", "binomial", "beta_binomial", "beta", "zero_inflated_binomial",
                     "zero_inflated_beta_binomial", "zero_inflated_beta", "zero_one_inflated_beta")
  if (fam %in% c("gaussian", "student", "skew_normal", "exgaussian", "asym_laplace", "zero_inflated_asym_laplace")) {
    if (link == "identity" && length(off)) y <- y - off
    out$unit <- spread(y)
    out$mean <- mean(y)
    if (link == "identity") {
      out$m <- out$mean
      out$s <- out$unit
      return(out)
    }
    if (out$mean <= 0) return(out)
    lo_hi <- out$mean * c(0.5, 2)
  } else if (prob) {
    out$mean <- (sum(y) + 0.5) / (sum(if (length(trials)) trials else rep(1, length(y))) + 1)
    lo_hi <- if (link %in% c("identity", "log")) c(out$mean / 2, min(2 * out$mean, (1 + out$mean) / 2))
  } else if (fam %in% c("von_mises", "discrete_weibull", .BRMSCUDA_ORDINAL_FAMILIES, "categorical")) {
    return(out)
  } else {
    if (grepl("hurdle|zero_inflated", fam) && any(y > 0)) y <- y[y > 0]
    out$unit <- spread(y)
    out$mean <- max(mean(y), 1e-3 * max(y), 1e-300)
    if (length(denom)) out$mean <- out$mean / mean(denom)
    lo_hi <- out$mean * c(0.5, 2)
  }
  out$m <- .start_link(link, out$mean)
  if (length(lo_hi)) out$s <- abs(diff(.start_link(link, lo_hi))) / 1.4
  if (length(off)) out$m <- out$m - if (link == "log") log(mean(exp(pmin(off, 700)))) else mean(off)
  if (!is.finite(out$m)) out$m <- 0
  if (!is.finite(out$s) || out$s <= 0) out$s <- 1
  if (out$m != 0 && (link %in% c("identity", "inverse", "1/mu^2", "sqrt") || (prob && link == "log"))) {
    out$limited <- TRUE
    out$s <- min(abs(out$m), if (prob && link == "identity") 1 - out$m) / 4
  }
  out
}

# Centres, then scales, of the ir$D unconstrained parameters for one packed dataset.
.brmscuda_start <- function(ir, p) {
  loc <- numeric(ir$D)
  sc <- rep(1, ir$D)
  par <- stats::setNames(ir$params, vapply(ir$params, `[[`, "", "name"))
  col <- function(o, n) p$obs_d[, o + seq_len(n), drop = FALSE]
  rms <- function(X) if (ncol(X)) sqrt(colMeans(X^2)) else numeric()

  # parameter `nm`, real-valued apart from its bounds, near m with scale s in the data;
  # `exact`: use these values as they are
  real <- function(nm, m, s, descs = NULL, exact = FALSE) {
    q <- par[[nm]]
    if (is.null(q)) return()
    n <- q$size
    pr <- vapply(seq_len(n), function(j) .start_prior(if (j <= length(descs)) descs[[j]]), numeric(2L))
    w0 <- rep_len(1 / s^2, n)
    w0[!is.finite(w0)] <- 0
    w1 <- 1 / pr[2L, ]^2
    s <- 1 / sqrt(w0 + w1)
    m <- (rep_len(m, n) * w0 + pr[1L, ] * w1) / (w0 + w1)
    free <- !is.finite(s)
    s[free] <- 1
    m[free] <- 0
    i <- q$q_offset + seq_len(n)
    if (q$transform == 0L) {
      sc[i] <<- if (exact) s else .start_scale(s)
      loc[i] <<- if (exact) m else .start_centre(m, sc[i])
    } else if (q$transform == 1L) {
      loc[i] <<- .start_log(pmax(m - q$lb, s))
    } else if (q$transform == 2L) {
      loc[i] <<- .start_log(pmax(q$ub - m, s))
    } else if (q$transform == 6L) {   # ordered: the first value, then logs of the gaps
      sc[i[1L]] <<- .start_scale(s[1L])
      loc[i[1L]] <<- .start_centre(m[1L], sc[i[1L]])
      loc[i[-1L]] <<- .start_log(s[-1L])
    }
  }
  # positive parameter of about size v
  size <- function(nm, v, descs = NULL) {
    q <- par[[nm]]
    if (is.null(q) || q$transform != 1L) return()
    v <- rep_len(v, q$size)
    for (j in seq_len(q$size)) {
      pr <- .start_prior(if (j <= length(descs)) descs[[j]], TRUE)
      v[j] <- if (is.na(pr[2L])) min(v[j], pr[1L]) else exp((log(v[j]) + log(pr[1L]) / pr[2L]^2) / (1 + 1 / pr[2L]^2))
    }
    loc[q$q_offset + seq_len(q$size)] <<- .start_log(v)
  }
  # population-level coefficients of a predictor with centre and scale r
  coefs <- function(nm, X, r, descs, has_intercept = TRUE) {
    if (is.null(par[[nm]])) return()
    m <- 0
    lim <- isTRUE(r$limited)
    if (!has_intercept && (lim || abs(r$m) > 4 * r$s)) {
      # which combination of the columns is constant?
      G <- crossprod(X)
      m <- r$m * tryCatch(as.numeric(solve(G + diag(1e-9 * diag(G) + 1e-300, ncol(X)), colSums(X))), error = function(e) 0)
    }
    width <- if (lim) ncol(X) * apply(abs(X), 2L, max) else rms(X)
    real(nm, m, r$s / width, descs, lim)
  }
  one <- function(d) if (!is.null(d)) list(d)

  # ---- several responses, mixtures, non-linear models ----
  if (!is.null(ir$mv)) {
    for (r in ir$mv$resps) {
      z <- .start_response(r$family, "identity", p$obs_d[, r$y_obs_d_col + 1L])
      if (r$Kc > 0L) coefs(paste0("b_", r$name), col(r$x_obs_d_off, r$Kc), z, r$priors$b$descs, r$has_intercept)
      real(paste0("Intercept_", r$name), z$m, z$s, one(r$priors$Intercept))
      size(paste0("sigma_", r$name), z$unit, one(r$priors$sigma))
    }
    return(c(loc, sc))
  }
  if (!is.null(ir$mixture)) {
    z <- lapply(ir$mixture$comps, function(r) .start_response(r$family, r$link, p$Y))
    for (k in seq_along(z)) {
      r <- ir$mixture$comps[[k]]
      if (r$Kc > 0L) coefs(paste0("b_", r$dp_name), col(r$x_obs_d_off, r$Kc), z[[k]], r$priors$b$descs, r$has_intercept)
      real(paste0("Intercept_", r$dp_name), z[[k]]$m, z[[k]]$s, NULL, z[[k]]$limited)
      size(paste0("sigma", k), z[[k]]$unit)
    }
    real("ordered_Intercept", z[[1L]]$m, z[[1L]]$s)
    return(c(loc, sc))
  }
  fam <- ir$family$name
  main <- .start_response(fam, ir$family$link, p$Y, p$offsets, p$trials,
                          if (!is.null(ir$rate)) p$obs_d[, ir$rate$obs_d_col + 1L])
  for (g in Filter(Negate(is.null), list(ir$global, ir$global2, ir$global3))) {
    if (g$name %in% c("sigma", "beta")) size(g$name, main$unit, one(ir$priors[[g$name]]))
    if (identical(g$name, "shape") && fam == "inverse.gaussian") size("shape", main$mean^3 / main$unit^2, one(ir$priors$shape))
  }
  if (!is.null(ir$nl)) {
    # the units of these parameters are unknown: Stan's start, unless the prior rules it out
    for (r in ir$nl$nlpars) {
      nm <- paste0("b_", r$name)
      descs <- r$priors$b$descs %||% r$priors$descs %||% r$priors
      pr <- vapply(seq_len(r$K), function(j) .start_prior(if (j <= length(descs)) descs[[j]]), numeric(2L))
      s <- pmin(pr[2L, ], pmax(1, abs(pr[1L, ]) / 10))
      real(nm, pr[1L, ], s)
    }
    return(c(loc, sc))
  }

  # ---- one linear predictor, and those of family parameters ----
  if (is.null(ir$shrinkage)) coefs("b", p$Xc, main, ir$priors$b$descs, ir$has_intercept)
  if (is.null(ir$ordinal)) real("Intercept", main$m, main$s, one(ir$priors$Intercept), main$limited)
  dpars <- if (is.null(ir$categorical)) list(ir$dpar1, ir$dpar2, ir$dpar3) else ir$categorical$dpars
  pred <- c(list(main), lapply(dpars, function(d) {
    z <- list(m = 0, s = 1)
    if (is.null(d)) return(z)
    if (d$name %in% c("sigma", "beta") && d$link %in% c("log", "identity")) {
      z <- if (d$link == "log") list(m = log(main$unit), s = 1) else list(m = main$unit, s = main$unit / 4, limited = TRUE)
    }
    if (d$Kc > 0L) coefs(paste0("b_", d$name), col(d$obs_d_offset, d$Kc), z, d$priors$b$descs, d$has_intercept)
    real(paste0("Intercept_", d$name), z$m, z$s, one(d$priors$Intercept), isTRUE(z$limited))
    z
  }))
  if (!is.null(ir$ordinal) && ir$ordinal$Kcs > 0L) {
    real("bcs", 0, rep(1 / rms(col(ir$ordinal$xcs_obs_d_off, ir$ordinal$Kcs)), each = par$bcs$size / ir$ordinal$Kcs))
  }
  sm <- ir$smooth
  if (!is.null(sm)) {
    if (sm$Ks > 0L) coefs("bs", col(sm$xs_obs_off, sm$Ks), main, sm$priors$bs)
    for (i in seq_along(sm$terms)) {
      ti <- sm$terms[[i]]
      if (ti$nb < 1L) next
      v <- vapply(seq_len(ti$nb), function(j) main$s / sqrt(sum(col(ti$obs_offs[j], ti$knots[j])^2) / p$N), 1)
      size(paste0("sds_", i), v, rep(list(ti$sds_prior), ti$nb))
    }
  }
  for (i in seq_along(ir$gp$terms)) size(paste0("sdgp_", i), main$s, ir$gp$terms[[i]]$sdgp_priors)
  if (!is.null(ir$mo)) real("bsp", 0, main$s, ir$mo$bsp_priors)
  if (!is.null(ir$me)) {
    X <- as.matrix(p$obs_d[, ir$me$xn_obs_d_cols + 1L, drop = FALSE])
    sx <- apply(X, 2L, stats::sd)
    real("bsp", 0, main$s / min(sx), ir$me$bsp_priors)
    for (nm in grep("^meanme_", names(par), value = TRUE)) real(nm, colMeans(X), sx, ir$me$meanme_priors)
    for (nm in grep("^sdme_", names(par), value = TRUE)) size(nm, sx, ir$me$sdme_priors)
  }
  if (!is.null(ir$mi)) real("Ymi", if (fam == "lognormal") exp(main$m) else main$m, main$s)
  for (t in seq_len(ir$re$T %||% 0L)) {
    M <- ir$re[[paste0("M_", t)]]
    k <- ir$re$target_dpar_t[[t]] %||% integer(M)
    z <- if (isTRUE(ir$re$mm_K[t] > 0L)) {
      rep(1, M)
    } else {
      rms(matrix(as.numeric(p$re_Z[[t]]), ncol = M))
    }
    pr <- ir$priors$sd[[t]]
    size(paste0("sd_", t), vapply(k, function(j) pred[[j + 1L]]$s, 1) / z, pr$per_m %||% rep(list(pr), M))
  }
  c(loc, sc)
}

# Appends the start to the packed data that the sampler reads.
.brmscuda_add_start <- function(aux_d, ir, p) {
  st <- .brmscuda_start(ir, p)
  if (length(st) != 2L * ir$D || !all(is.finite(st))) st <- rep(c(0, 1), each = ir$D)
  c(as.numeric(aux_d), st)
}
