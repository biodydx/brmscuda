# R-side mirrors of the engine's constraint transforms and prior densities.
#
# Canonical copy of the validation mirrors (inst/validation/g2_mirrors.R is a
# thin shim delegating here — single source of truth shared by the G2/G3
# gates and the as_brmsfit converter). These are INDEPENDENT of the generated
# CUDA (pure R formulas transcribed from Stan Math semantics); G2 compares
# them against Stan itself (jacobian_semantics + constrain_lprior checks), so
# they are test-verified mirrors, not assumptions.
#
# Transform codes (IR): 0 = identity, 1 = LB (x = lb + exp(q)),
#                        2 = UB (x = ub - exp(q)), 3 = LUB (logistic),
#                        4 = cholesky_factor_corr (item 5; MATRIX-level:
#                        K(K-1)/2 free q -> K x K lower-tri unit-diagonal
#                        factor; see .brmscuda_constrain_chol).
# Prior type codes:     0 = flat, 1 = normal, 2 = student_t, 3 = cauchy,
#                        4 = double_exponential, 5 = exponential,
#                        6 = gamma, 7 = uniform.

.brmscuda_constrain1 <- function(transform, lb, ub, q) {
  switch(as.character(transform),
         "0" = q,
         "1" = lb + exp(q),
         "2" = ub - exp(q),
         "3" = lb + (ub - lb) / (1 + exp(-q)),
         stop("unknown transform code ", transform, call. = FALSE))
}

.brmscuda_logj1 <- function(transform, lb, ub, q) {
  switch(as.character(transform),
         "0" = 0,
         "1" = q,                          # x = lb + exp(q);  d x/dq = exp(q)
         "2" = q,                          # x = ub - exp(q);  |d x/dq| = exp(q)
         "3" = {                           # x = lb + (ub-lb) * iloga(q)
           s <- 1 / (1 + exp(-q))
           log(ub - lb) + log(s) + log1p(-s)
         },
         stop("unknown transform code ", transform, call. = FALSE))
}

# Exact inverse of .brmscuda_constrain1 (unconstrained q from constrained x).
.brmscuda_unconstrain1 <- function(transform, lb, ub, x) {
  switch(as.character(transform),
         "0" = x,
         "1" = log(x - lb),
         "2" = log(ub - x),
         "3" = log((x - lb) / (ub - x)),
         stop("unknown transform code ", transform, call. = FALSE))
}

# ---- item 5: cholesky_factor_corr transform + LKJ prior ---------------------
#
# Exact ports of Stan Math (CmdStan 2.38):
#   prim/constraint/corr_constrain.hpp:
#       corr_constrain(x) = tanh(x);  logJ = sum(log(1 - tanh(x)^2))
#   prim/constraint/cholesky_corr_constrain.hpp:
#       cholesky_corr_constrain(y, K, lp)
# The K x K factor is built row-by-row: the first column x[i,1] = tanh(y)
# directly; later off-diagonals x[i,j] = tanh(y) * sqrt(1 - sum_sqs) with the
# running sum-of-squares, each adding 0.5*log(1 - sum_sqs) to lp; the diagonal
# closes the row as sqrt(1 - sum_sqs). For K = 2 (the only in-scope correlated
# size) the inner normalization loop is EMPTY, so the log-Jacobian is just
# corr_constrain's log(1 - tanh(y_1)^2)
# (L = [[1, 0], [tanh(q0), sqrt(1 - tanh(q0)^2)])].

# cholesky_factor_corr constrain: K(K-1)/2 free q values -> K x K factor.
# Returns list(L = K x K lower-tri unit-diagonal matrix, logJ = log|det dy/dL|).
.brmscuda_constrain_chol <- function(K, y) {
  stopifnot(length(y) == (K * (K - 1L)) %/% 2L)
  z <- tanh(y)                          # corr_constrain
  logJ <- sum(log1p(-z^2))              # corr_constrain log-Jacobian
  x <- matrix(0, nrow = K, ncol = K)
  x[1L, 1L] <- 1L                       # unit diagonal, first entry
  k <- 0L
  for (i in seq.int(2L, K)) {           # Stan i = 1..K-1 (0-indexed)
    k <- k + 1L
    x[i, 1L] <- z[k]                    # first column (no logJ term)
    sum_sqs <- x[i, 1L]^2
    inner <- if (i > 2L) seq.int(2L, i - 1L) else integer(0)
    for (j in inner) {                  # Stan j = 1..i-1 (0-indexed)
      logJ <- logJ + 0.5 * log1p(-sum_sqs)
      k <- k + 1L
      x[i, j] <- z[k] * sqrt(1 - sum_sqs)
      sum_sqs <- sum_sqs + x[i, j]^2
    }
    x[i, i] <- sqrt(1 - sum_sqs)        # diagonal closes the row
  }
  list(L = x, logJ = logJ)
}

# Exact inverse of .brmscuda_constrain_chol (Stan cholesky_corr_free):
# recovers the K(K-1)/2 unconstrained q values from a K x K Cholesky corr factor L.
.brmscuda_unconstrain_chol <- function(L) {
  K <- nrow(L)
  nL <- (K * (K - 1L)) %/% 2L
  q <- numeric(nL)
  k <- 0L
  for (i in seq.int(2L, K)) {
    k <- k + 1L
    q[k] <- atanh(L[i, 1L])
    sum_sqs <- L[i, 1L]^2
    if (i > 2L) {
      for (j in seq.int(2L, i - 1L)) {
        k <- k + 1L
        q[k] <- atanh(L[i, j] / sqrt(1 - sum_sqs))
        sum_sqs <- sum_sqs + L[i, j]^2
      }
    }
  }
  q
}

# Stan Math do_lkj_constant (prim/prob/lkj_corr_lpdf.hpp), exact port.
.brmscuda_do_lkj_constant <- function(eta, K) {
  Km1 <- K - 1L
  if (identical(as.numeric(eta), 1)) {
    nden <- Km1 %/% 2L
    constant <- if (nden > 0L) -sum(vapply(seq_len(nden),
                  function(k) lgamma(2 * k), numeric(1))) else 0
    if ((K %% 2L) == 1L) {
      constant <- constant - 0.25 * (K * K - 1) * log(pi)
      constant <- constant + 0.25 * (Km1 * Km1) * log(2)
      constant <- constant + Km1 * lgamma(0.5 * (K + 1))
    } else {
      constant <- constant - 0.25 * K * (K - 2) * log(pi)
      constant <- constant - 0.25 * (3 * K * K - 4 * K) * log(2)
      constant <- constant - K * lgamma(0.5 * K)
      constant <- constant + Km1 * lgamma(as.numeric(K))
    }
    constant
  } else {
    constant <- Km1 * lgamma(eta + 0.5 * Km1)
    for (k in seq_len(Km1)) {
      constant <- constant - 0.5 * k * log(pi)
      constant <- constant - lgamma(eta + 0.5 * (Km1 - k))
    }
    constant
  }
}

# lkj_corr_cholesky_lpdf (prim/prob/lkj_corr_cholesky_lpdf.hpp): the LKJ(eta)
# density of a cholesky FACTOR L. For eta == 1 the variable part is
# sum_k (Km1 - k) * log(L.diag[k+1]), which vanishes for K = 2, so the density
# reduces to the constant do_lkj_constant(eta, K). L is the K x K constrained
# factor (as produced by .brmscuda_constrain_chol).
.brmscuda_lkj_cholesky_lpdf <- function(L, eta) {
  K <- nrow(L)
  lp <- .brmscuda_do_lkj_constant(eta, K)
  Km1 <- K - 1L
  if (Km1 >= 1L) {
    log_diag <- log(diag(L)[seq.int(2L, K)])  # L[2,2], ..., L[K,K]
    vals <- (Km1 - seq_len(Km1)) * log_diag
    if (!identical(as.numeric(eta), 1)) {
      vals <- vals + (2 * eta - 2) * log_diag
    }
    lp <- lp + sum(vals)
  }
  lp
}

# ---- item 22: Stan Math 2.38 ILR simplex transform + Dirichlet prior --------
.brmscuda_constrain_simplex <- function(y) {
  Nm <- length(y)
  K <- Nm + 1L
  u <- numeric(K)
  sum_w <- 0.0
  for (i in seq.int(Nm, 1L, by = -1L)) {
    n <- as.numeric(i)
    w <- y[i] / sqrt(n * (n + 1.0))
    sum_w <- sum_w + w
    u[i] <- u[i] + sum_w
    u[i + 1L] <- u[i + 1L] - w * n
  }
  max_val <- max(u)
  lse <- max_val + log(sum(exp(u - max_val)))
  x <- exp(u - lse)
  logJ <- -K * lse + 0.5 * log(K)
  list(x = x, logJ = logJ)
}

.brmscuda_unconstrain_simplex <- function(x) {
  K <- length(x)
  Km1 <- K - 1L
  y <- numeric(Km1)
  cumsum_lx <- 0.0
  for (i in seq_len(Km1)) {
    cumsum_lx <- cumsum_lx + log(x[i])
    n <- as.numeric(i)
    y[i] <- (cumsum_lx - n * log(x[i + 1L])) / sqrt(n * (n + 1.0))
  }
  y
}

.brmscuda_dirichlet_lpdf <- function(x, alpha) {
  lp <- lgamma(sum(alpha)) - sum(lgamma(alpha))
  nz <- alpha != 1
  if (any(nz)) lp <- lp + sum((alpha[nz] - 1) * log(x[nz]))
  lp
}

# ---- item 23: ordered[M] transform (Stan Math ordered_constrain/free) -------
.brmscuda_constrain_ordered <- function(y) {
  M <- length(y)
  x <- numeric(M)
  x[1L] <- y[1L]
  logJ <- 0.0
  if (M >= 2L) {
    for (k in seq.int(2L, M)) {
      x[k] <- x[k - 1L] + exp(y[k])
      logJ <- logJ + y[k]
    }
  }
  list(x = x, logJ = logJ)
}

.brmscuda_unconstrain_ordered <- function(x) {
  M <- length(x)
  y <- numeric(M)
  y[1L] <- x[1L]
  if (M >= 2L) {
    for (k in seq.int(2L, M)) {
      y[k] <- log(x[k] - x[k - 1L])
    }
  }
  y
}

# Constrained values per parameter block + total log-Jacobian for one q row.
.brmscuda_constrain_q <- function(ir, q_row) {
  x <- list()
  logj <- 0
  for (p in ir$params) {
    qj <- q_row[p$q_offset + seq_len(p$size)]
    if (identical(as.integer(p$transform), 4L)) {
      # item 5 cholesky_factor_corr: MATRIX-level transform (K(K-1)/2 q ->
      # K x K factor); x[[name]] is the K x K matrix, not a vector.
      res <- .brmscuda_constrain_chol(p$K, qj)
      x[[p$name]] <- res$L
      logj <- logj + res$logJ
    } else if (identical(as.integer(p$transform), 5L)) {
      res <- .brmscuda_constrain_simplex(qj)
      x[[p$name]] <- res$x
      logj <- logj + res$logJ
    } else if (identical(as.integer(p$transform), 6L)) {
      res <- .brmscuda_constrain_ordered(qj)
      x[[p$name]] <- res$x
      logj <- logj + res$logJ
    } else {
      x[[p$name]] <- vapply(seq_along(qj), function(k) {
        .brmscuda_constrain1(p$transform, p$lb, p$ub, qj[k])
      }, numeric(1))
      logj <- logj + sum(vapply(seq_along(qj), function(k) {
        .brmscuda_logj1(p$transform, p$lb, p$ub, qj[k])
      }, numeric(1)))
    }
  }
  list(x = x, logJ = logj)
}

# Vectorised .brmscuda_constrain_q over rows of Q (n x D). Returns a list of
# matrices keyed by parameter name (n x size each), in ir$params order.
.brmscuda_constrain_draws <- function(ir, Q) {
  if (!is.matrix(Q) || ncol(Q) != ir$D) {
    stop("brmscuda: draws matrix must have D = ", ir$D, " columns",
         call. = FALSE)
  }
  n <- nrow(Q)
  out <- vector("list", length(ir$params))
  names(out) <- vapply(ir$params, function(p) p$name, character(1))
  for (p in ir$params) {
    Qp <- Q[, p$q_offset + seq_len(p$size), drop = FALSE]
    if (identical(as.integer(p$transform), 4L)) {
      # item 5 cholesky_factor_corr: n x K(K-1)/2 q -> n x K x K factors.
      K <- p$K
      arr <- array(0, dim = c(n, K, K))
      for (i in seq_len(n)) {
        arr[i, , ] <- .brmscuda_constrain_chol(K, Qp[i, ])$L
      }
      out[[p$name]] <- arr
      next
    }
    if (identical(as.integer(p$transform), 5L)) {
      K <- p$constrained_size
      mat <- matrix(0, nrow = n, ncol = K)
      for (i in seq_len(n)) {
        mat[i, ] <- .brmscuda_constrain_simplex(Qp[i, ])$x
      }
      out[[p$name]] <- mat
      next
    }
    if (identical(as.integer(p$transform), 6L)) {
      M <- p$size
      mat <- matrix(0, nrow = n, ncol = M)
      for (i in seq_len(n)) {
        mat[i, ] <- .brmscuda_constrain_ordered(Qp[i, ])$x
      }
      out[[p$name]] <- mat
      next
    }
    out[[p$name]] <- switch(as.character(p$transform),
      "0" = Qp,
      "1" = matrix(p$lb, n, p$size) + exp(Qp),
      "2" = matrix(p$ub, n, p$size) - exp(Qp),
      "3" = matrix(p$lb, n, p$size) +
            (p$ub - p$lb) / (1 + exp(-Qp)),
      stop("unknown transform code ", p$transform, call. = FALSE))
  }
  out
}

# R-side prior log-density; exact mirror of the engine's prior_lpdf.
# Truncation constants come from the IR descriptors (baked per element,
# ncoef distributed). Vectorised in x.
.brmscuda_prior_dens <- function(type, x, args) {
  if (identical(as.integer(type), 0L)) return(0)
  switch(as.character(type),
         "1" = stats::dnorm(x, mean = args[1], sd = args[2], log = TRUE),
         "2" = {
           nu <- args[1]; mu <- args[2]; sig <- args[3]
           stats::dt((x - mu) / sig, df = nu, log = TRUE) - log(sig)
         },
         "3" = stats::dcauchy(x, location = args[1], scale = args[2], log = TRUE),
         "4" = -log(2 * args[2]) - abs(x - args[1]) / args[2],
         "5" = stats::dexp(x, rate = args[1], log = TRUE),
         "6" = stats::dgamma(x, shape = args[1], rate = args[2], log = TRUE),
         "7" = stats::dunif(x, min = args[1], max = args[2], log = TRUE),
         "8" = args[1] * log(args[2]) - lgamma(args[1]) -
               (args[1] + 1) * log(x) - args[2] / x,
         "9" = stats::dlnorm(x, meanlog = args[1], sdlog = args[2], log = TRUE),
         "10" = stats::dbeta(x, shape1 = args[1], shape2 = args[2], log = TRUE),
         "11" = stats::dlogis(x, location = args[1], scale = args[2], log = TRUE),
         stop("unknown prior type ", type, call. = FALSE))
}

# ---- item 27: shrinkage transformed parameters (horseshoe / R2D2) ----------
.brmscuda_shrinkage_tpars <- function(ir, X) {
  sh <- ir$shrinkage
  zb <- X$zb
  if (identical(sh$type, "horseshoe")) {
    tau <- X$hs_global[, 1L]
    c2 <- (sh$hs_scale_slab^2) * X$hs_slab[, 1L]
    lam2 <- X$hs_local^2
    # scales[s, j] = tau[s] * sqrt(c2[s] * lam2[s, j] / (c2[s] + tau[s]^2 * lam2[s, j]))
    num <- sweep(lam2, 1L, c2, "*")
    den <- sweep(sweep(lam2, 1L, tau^2, "*"), 1L, c2, "+")
    scales <- sweep(sqrt(num / den), 1L, tau, "*")
    b <- zb * scales
    list(b = b, sdb = scales, scales = scales, R2D2_tau2 = NULL)
  } else {
    R2 <- X$R2D2_R2[, 1L]
    base <- if (isTRUE(sh$autoscale)) X$sigma[, 1L]^2 else 1.0
    tau2 <- base * R2 / (1.0 - R2)
    scales <- sqrt(sweep(X$R2D2_phi, 1L, tau2, "*"))
    b <- zb * scales
    list(b = b, sdb = scales, scales = scales, R2D2_tau2 = tau2)
  }
}

.brmscuda_shrinkage_b1 <- function(ir, x) {
  sh <- ir$shrinkage
  if (identical(sh$type, "horseshoe")) {
    tau <- x$hs_global
    c2 <- (sh$hs_scale_slab^2) * x$hs_slab
    lam2 <- x$hs_local^2
    scales <- tau * sqrt(c2 * lam2 / (c2 + tau^2 * lam2))
    x$zb * scales
  } else {
    R2 <- x$R2D2_R2
    base <- if (isTRUE(sh$autoscale)) x$sigma^2 else 1.0
    tau2 <- base * R2 / (1.0 - R2)
    scales <- sqrt(x$R2D2_phi * tau2)
    x$zb * scales
  }
}

# Vectorised .brmscuda_lprior over a list of constrained-draw matrices X
# (as returned by .brmscuda_constrain_draws). Returns a length-n vector.
.brmscuda_lprior_draws <- function(ir, X) {
  n <- if (length(X) > 0L) {
    x1 <- X[[1L]]
    if (length(dim(x1)) >= 1L) dim(x1)[1L] else length(x1)
  } else {
    0L
  }
  lp <- numeric(n)
  if (is.null(ir$shrinkage)) {
    for (j in seq_along(ir$priors$b$descs)) {
      d <- ir$priors$b$descs[[j]]
      lp <- lp + .brmscuda_prior_dens(d$type, X$b[, j], d$args) + d$trunc
    }
  } else {
    sh <- ir$shrinkage
    if (identical(sh$type, "horseshoe")) {
      sc_g <- sh$hs_scale_global * if (isTRUE(sh$autoscale)) X$sigma[, 1L] else 1.0
      lp <- lp + stats::dt(X$hs_global[, 1L] / sc_g, df = sh$hs_df_global, log = TRUE) -
        log(sc_g) - log(0.5)
      lp <- lp + .brmscuda_prior_dens(8L, X$hs_slab[, 1L],
                                      c(0.5 * sh$hs_df_slab, 0.5 * sh$hs_df_slab))
    } else {
      a1 <- sh$R2D2_mean_R2 * sh$R2D2_prec_R2
      a2 <- (1.0 - sh$R2D2_mean_R2) * sh$R2D2_prec_R2
      lp <- lp + .brmscuda_prior_dens(10L, X$R2D2_R2[, 1L], c(a1, a2))
    }
  }
  if (!is.null(ir$priors$Intercept)) {
    d <- ir$priors$Intercept
    lp <- lp + .brmscuda_prior_dens(d$type, X$Intercept[, 1L], d$args) + d$trunc
  }
  if (!is.null(ir$ordinal)) {
    ord <- ir$ordinal
    for (k in seq_len(ord$nthres)) {
      d <- ord$int_priors[[k]]
      lp <- lp + .brmscuda_prior_dens(d$type, X$Intercept[, k], d$args) + d$trunc
    }
    if (ord$Kcs > 0L) {
      # bcs is matrix[Kcs, nthres] column-major: col k, row j at (k-1)*Kcs + j
      for (k in seq_len(ord$nthres)) {
        for (j in seq_len(ord$Kcs)) {
          d <- ord$bcs_priors[[j]]
          lp <- lp + .brmscuda_prior_dens(d$type, X$bcs[, (k - 1L) * ord$Kcs + j], d$args) + d$trunc
        }
      }
    }
  }
  if (!is.null(ir$smooth)) {
    sm <- ir$smooth
    for (j in seq_along(sm$priors$bs)) {
      d <- sm$priors$bs[[j]]
      lp <- lp + .brmscuda_prior_dens(d$type, X$bs[, j], d$args) + d$trunc
    }
    for (i in seq_len(sm$S)) {
      ti <- sm$terms[[i]]
      if (ti$nb > 0L && !is.null(ti$sds_prior)) {
        d <- ti$sds_prior
        sds_i <- X[[sprintf("sds_%d", i)]]
        for (j in seq_len(ti$nb)) {
          lp <- lp + .brmscuda_prior_dens(d$type, sds_i[, j], d$args)
        }
        lp <- lp + d$trunc
      }
    }
  }
  if (!is.null(ir$gp)) {
    for (i in seq_len(ir$gp$G)) {
      gi <- ir$gp$terms[[i]]
      sd_i <- X[[sprintf("sdgp_%d", i)]]
      for (k in seq_len(gi$Kgp)) {
        d <- gi$sdgp_priors[[k]]
        lp <- lp + .brmscuda_prior_dens(d$type, sd_i[, k], d$args) + d$trunc
      }
      ls_i <- X[[sprintf("lscale_%d", i)]]
      for (e in seq_len(gi$Kgp * gi$Dls)) {
        d <- gi$lscale_priors[[e]]
        lp <- lp + .brmscuda_prior_dens(d$type, ls_i[, e], d$args) + d$trunc
      }
    }
  }
  if (!is.null(ir$mo)) {
    for (m in seq_len(ir$mo$Imo)) {
      alpha <- ir$mo$con_simo[[m]]
      xm <- X[[sprintf("simo_%d", m)]]
      c0 <- lgamma(sum(alpha)) - sum(lgamma(alpha))
      lp <- lp + c0
      for (k in seq_along(alpha)) {
        if (alpha[k] != 1) lp <- lp + (alpha[k] - 1) * log(xm[, k])
      }
    }
    for (j in seq_along(ir$mo$bsp_priors)) {
      d <- ir$mo$bsp_priors[[j]]
      lp <- lp + .brmscuda_prior_dens(d$type, X$bsp[, j], d$args) + d$trunc
    }
  }
  if (!is.null(ir$me)) {
    for (j in seq_along(ir$me$bsp_priors)) {
      d <- ir$me$bsp_priors[[j]]
      lp <- lp + .brmscuda_prior_dens(d$type, X$bsp[, j], d$args) + d$trunc
    }
    for (m in seq_along(ir$me$meanme_priors)) {
      d <- ir$me$meanme_priors[[m]]
      lp <- lp + .brmscuda_prior_dens(d$type, X$meanme_1[, m], d$args) + d$trunc
    }
    for (m in seq_along(ir$me$sdme_priors)) {
      d <- ir$me$sdme_priors[[m]]
      lp <- lp + .brmscuda_prior_dens(d$type, X$sdme_1[, m], d$args) + d$trunc
    }
  }
  # Item 8: family-driven global dispersion/shape parameter (gaussian sigma,
  # gamma shape, ...); absent when the family has no global parameter.
  if (!is.null(ir$global) && is.null(ir$dpar1) && !is.null(ir$priors[[ir$global$name]])) {
    d <- ir$priors[[ir$global$name]]
    lp <- lp + .brmscuda_prior_dens(d$type, X[[ir$global$name]][, 1L],
                                    d$args) + d$trunc
  }
  if (!is.null(ir$dpar1)) {
    dp <- ir$dpar1
    b_nm <- paste0("b_", dp$name)
    i_nm <- paste0("Intercept_", dp$name)
    for (j in seq_along(dp$priors$b$descs)) {
      d <- dp$priors$b$descs[[j]]
      lp <- lp + .brmscuda_prior_dens(d$type, X[[b_nm]][, j], d$args) + d$trunc
    }
    if (!is.null(dp$priors$Intercept)) {
      d <- dp$priors$Intercept
      lp <- lp + .brmscuda_prior_dens(d$type, X[[i_nm]][, 1L], d$args) + d$trunc
    }
  }
  if (!is.null(ir$global2) && is.null(ir$dpar2) && !is.null(ir$priors[[ir$global2$name]])) {
    d <- ir$priors[[ir$global2$name]]
    lp <- lp + .brmscuda_prior_dens(d$type, X[[ir$global2$name]][, 1L],
                                    d$args) + d$trunc
  }
  if (!is.null(ir$dpar2)) {
    dp <- ir$dpar2
    b_nm <- paste0("b_", dp$name)
    i_nm <- paste0("Intercept_", dp$name)
    for (j in seq_along(dp$priors$b$descs)) {
      d <- dp$priors$b$descs[[j]]
      lp <- lp + .brmscuda_prior_dens(d$type, X[[b_nm]][, j], d$args) + d$trunc
    }
    if (!is.null(dp$priors$Intercept)) {
      d <- dp$priors$Intercept
      lp <- lp + .brmscuda_prior_dens(d$type, X[[i_nm]][, 1L], d$args) + d$trunc
    }
  }
  if (!is.null(ir$global3) && is.null(ir$dpar3) && !is.null(ir$priors[[ir$global3$name]])) {
    d <- ir$priors[[ir$global3$name]]
    lp <- lp + .brmscuda_prior_dens(d$type, X[[ir$global3$name]][, 1L],
                                    d$args) + d$trunc
  }
  if (!is.null(ir$dpar3)) {
    dp <- ir$dpar3
    b_nm <- paste0("b_", dp$name)
    i_nm <- paste0("Intercept_", dp$name)
    for (j in seq_along(dp$priors$b$descs)) {
      d <- dp$priors$b$descs[[j]]
      lp <- lp + .brmscuda_prior_dens(d$type, X[[b_nm]][, j], d$args) + d$trunc
    }
    if (!is.null(dp$priors$Intercept)) {
      d <- dp$priors$Intercept
      lp <- lp + .brmscuda_prior_dens(d$type, X[[i_nm]][, 1L], d$args) + d$trunc
    }
  }
  if (!is.null(ir$mv)) {
    mv <- ir$mv
    for (rp in mv$resps) {
      b_nm <- paste0("b_", rp$name)
      i_nm <- paste0("Intercept_", rp$name)
      s_nm <- paste0("sigma_", rp$name)
      n_nm <- paste0("nu_", rp$name)
      for (j in seq_along(rp$priors$b$descs)) {
        d <- rp$priors$b$descs[[j]]
        lp <- lp + .brmscuda_prior_dens(d$type, X[[b_nm]][, j], d$args) + d$trunc
      }
      if (!is.null(rp$priors$Intercept)) {
        d <- rp$priors$Intercept
        lp <- lp + .brmscuda_prior_dens(d$type, X[[i_nm]][, 1L], d$args) + d$trunc
      }
      if (!is.null(rp$priors$sigma)) {
        d <- rp$priors$sigma
        lp <- lp + .brmscuda_prior_dens(d$type, X[[s_nm]][, 1L], d$args) + d$trunc
      }
      if (!is.null(rp$priors$nu)) {
        d <- rp$priors$nu
        lp <- lp + .brmscuda_prior_dens(d$type, X[[n_nm]][, 1L], d$args) + d$trunc
      }
    }
    if (isTRUE(mv$has_rescor)) {
      Lr <- X[["Lrescor"]]
      for (i in seq_along(lp)) {
        lp[i] <- lp[i] + .brmscuda_lkj_cholesky_lpdf(Lr[i, , ], mv$rescor_eta)
      }
      if (!is.null(mv$nu_prior)) {
        d <- mv$nu_prior
        lp <- lp + .brmscuda_prior_dens(d$type, X[["nu"]][, 1L], d$args) + d$trunc
      }
    }
    return(lp)
  }
  if (!is.null(ir$nl)) {
    for (np in ir$nl$nlpars) {
      b_nm <- paste0("b_", np$name)
      for (j in seq_along(np$priors$b$descs)) {
        d <- np$priors$b$descs[[j]]
        lp <- lp + .brmscuda_prior_dens(d$type, X[[b_nm]][, j], d$args) + d$trunc
      }
    }
  }
  if (!is.null(ir$mixture)) {
    mx <- ir$mixture
    for (cp in mx$comps) {
      b_nm <- paste0("b_", cp$dp_name)
      for (j in seq_along(cp$priors$b$descs)) {
        d <- cp$priors$b$descs[[j]]
        lp <- lp + .brmscuda_prior_dens(d$type, X[[b_nm]][, j], d$args) + d$trunc
      }
      if (!is.null(cp$priors$Intercept)) {
        d <- cp$priors$Intercept
        iv <- if (isTRUE(mx$ordered)) X$ordered_Intercept[, cp$k] else X[[paste0("Intercept_", cp$dp_name)]][, 1L]
        lp <- lp + .brmscuda_prior_dens(d$type, iv, d$args) + d$trunc
      }
      if (!is.null(cp$priors$g1)) {
        d <- cp$priors$g1
        lp <- lp + .brmscuda_prior_dens(d$type, X[[cp$g1_name]][, 1L], d$args) + d$trunc
      }
      if (!is.null(cp$priors$g2)) {
        d <- cp$priors$g2
        lp <- lp + .brmscuda_prior_dens(d$type, X[[cp$g2_name]][, 1L], d$args) + d$trunc
      }
    }
    th <- X[["theta"]]
    alpha <- mx$con_theta
    c_dir <- lgamma(sum(alpha)) - sum(lgamma(alpha))
    for (k in seq_len(mx$K)) {
      if (alpha[k] != 1.0) lp <- lp + (alpha[k] - 1.0) * log(th[, k])
    }
    lp <- lp + c_dir
    return(lp)
  }
  if (!is.null(ir$categorical)) {
    for (dp in ir$categorical$dpars) {
      b_nm <- paste0("b_", dp$name)
      i_nm <- paste0("Intercept_", dp$name)
      for (j in seq_along(dp$priors$b$descs)) {
        d <- dp$priors$b$descs[[j]]
        lp <- lp + .brmscuda_prior_dens(d$type, X[[b_nm]][, j], d$args) + d$trunc
      }
      if (!is.null(dp$priors$Intercept)) {
        d <- dp$priors$Intercept
        lp <- lp + .brmscuda_prior_dens(d$type, X[[i_nm]][, 1L], d$args) + d$trunc
      }
    }
  }
  if (!is.null(ir$arma)) {
    if (ir$arma$Kar > 0L && !is.null(ir$arma$ar_prior)) {
      d <- ir$arma$ar_prior
      for (k in seq_len(ir$arma$Kar)) {
        lp <- lp + .brmscuda_prior_dens(d$type, X[["ar"]][, k], d$args) + d$trunc
      }
    }
    if (ir$arma$Kma > 0L && !is.null(ir$arma$ma_prior)) {
      d <- ir$arma$ma_prior
      for (k in seq_len(ir$arma$Kma)) {
        lp <- lp + .brmscuda_prior_dens(d$type, X[["ma"]][, k], d$args) + d$trunc
      }
    }
  }
  # P3.7 RE: per-term sd_t prior (M_t elements; trunc is already
  # ncoef-distributed in the IR descriptor, so it is added once per term).
  # A flat term carries the explicit zero descriptor (type 0, dens = 0).
  for (t in seq_along(ir$priors$sd)) {
    d <- ir$priors$sd[[t]]
    sdt <- X[[sprintf("sd_%d", t)]]
    if (!is.null(d$per_m)) {
      for (k in seq_len(ncol(sdt))) {
        dm <- d$per_m[[k]]
        lp <- lp + .brmscuda_prior_dens(dm$type, sdt[, k], dm$args) + dm$trunc
      }
    } else {
      for (k in seq_len(ncol(sdt))) {
        lp <- lp + .brmscuda_prior_dens(d$type, sdt[, k], d$args)
      }
      lp <- lp + d$trunc
    }
  }
  # item 5: LKJ prior on the cholesky factors of correlated terms (Stan lprior
  # block: lkj_corr_cholesky_lpdf(L_t | eta)). X$L_t is n x K x K.
  if (!is.null(ir$re)) {
    for (t in seq_len(ir$re$T)) {
      if (isTRUE(ir$re$corr_t[t])) {
        eta <- ir$re$corr_eta[t]
        Lt <- X[[sprintf("L_%d", t)]]
        for (i in seq_along(lp)) {
          lp[i] <- lp[i] + .brmscuda_lkj_cholesky_lpdf(Lt[i, , ], eta)
        }
      }
    }
  }
  lp
}

# Row-wise lprior for one constrained draw list x (G2 harness shape).
.brmscuda_lprior <- function(ir, x) {
  lp <- 0
  if (is.null(ir$shrinkage)) {
    for (j in seq_along(ir$priors$b$descs)) {
      d <- ir$priors$b$descs[[j]]
      lp <- lp + .brmscuda_prior_dens(d$type, x$b[j], d$args) + d$trunc
    }
  } else {
    sh <- ir$shrinkage
    if (identical(sh$type, "horseshoe")) {
      sc_g <- sh$hs_scale_global * if (isTRUE(sh$autoscale)) x$sigma else 1.0
      lp <- lp + stats::dt(x$hs_global / sc_g, df = sh$hs_df_global, log = TRUE) -
        log(sc_g) - log(0.5)
      lp <- lp + .brmscuda_prior_dens(8L, x$hs_slab,
                                      c(0.5 * sh$hs_df_slab, 0.5 * sh$hs_df_slab))
    } else {
      a1 <- sh$R2D2_mean_R2 * sh$R2D2_prec_R2
      a2 <- (1.0 - sh$R2D2_mean_R2) * sh$R2D2_prec_R2
      lp <- lp + .brmscuda_prior_dens(10L, x$R2D2_R2, c(a1, a2))
    }
  }
  if (!is.null(ir$priors$Intercept)) {
    d <- ir$priors$Intercept
    lp <- lp + .brmscuda_prior_dens(d$type, x$Intercept, d$args) + d$trunc
  }
  if (!is.null(ir$ordinal)) {
    ord <- ir$ordinal
    for (k in seq_len(ord$nthres)) {
      d <- ord$int_priors[[k]]
      lp <- lp + .brmscuda_prior_dens(d$type, x$Intercept[k], d$args) + d$trunc
    }
    if (ord$Kcs > 0L) {
      for (k in seq_len(ord$nthres)) {
        for (j in seq_len(ord$Kcs)) {
          d <- ord$bcs_priors[[j]]
          lp <- lp + .brmscuda_prior_dens(d$type, x$bcs[(k - 1L) * ord$Kcs + j], d$args) + d$trunc
        }
      }
    }
  }
  if (!is.null(ir$smooth)) {
    sm <- ir$smooth
    for (j in seq_along(sm$priors$bs)) {
      d <- sm$priors$bs[[j]]
      lp <- lp + .brmscuda_prior_dens(d$type, x$bs[j], d$args) + d$trunc
    }
    for (i in seq_len(sm$S)) {
      ti <- sm$terms[[i]]
      if (ti$nb > 0L && !is.null(ti$sds_prior)) {
        d <- ti$sds_prior
        for (sv in x[[sprintf("sds_%d", i)]]) {
          lp <- lp + .brmscuda_prior_dens(d$type, sv, d$args)
        }
        lp <- lp + d$trunc
      }
    }
  }
  if (!is.null(ir$gp)) {
    for (i in seq_len(ir$gp$G)) {
      gi <- ir$gp$terms[[i]]
      sd_i <- x[[sprintf("sdgp_%d", i)]]
      for (k in seq_len(gi$Kgp)) {
        d <- gi$sdgp_priors[[k]]
        lp <- lp + .brmscuda_prior_dens(d$type, sd_i[k], d$args) + d$trunc
      }
      ls_i <- x[[sprintf("lscale_%d", i)]]
      for (e in seq_len(gi$Kgp * gi$Dls)) {
        d <- gi$lscale_priors[[e]]
        lp <- lp + .brmscuda_prior_dens(d$type, ls_i[e], d$args) + d$trunc
      }
    }
  }
  if (!is.null(ir$mo)) {
    for (m in seq_len(ir$mo$Imo)) {
      lp <- lp + .brmscuda_dirichlet_lpdf(x[[sprintf("simo_%d", m)]],
                                          ir$mo$con_simo[[m]])
    }
    for (j in seq_along(ir$mo$bsp_priors)) {
      d <- ir$mo$bsp_priors[[j]]
      lp <- lp + .brmscuda_prior_dens(d$type, x$bsp[j], d$args) + d$trunc
    }
  }
  if (!is.null(ir$me)) {
    for (j in seq_along(ir$me$bsp_priors)) {
      d <- ir$me$bsp_priors[[j]]
      lp <- lp + .brmscuda_prior_dens(d$type, x$bsp[j], d$args) + d$trunc
    }
    for (m in seq_along(ir$me$meanme_priors)) {
      d <- ir$me$meanme_priors[[m]]
      lp <- lp + .brmscuda_prior_dens(d$type, x$meanme_1[m], d$args) + d$trunc
    }
    for (m in seq_along(ir$me$sdme_priors)) {
      d <- ir$me$sdme_priors[[m]]
      lp <- lp + .brmscuda_prior_dens(d$type, x$sdme_1[m], d$args) + d$trunc
    }
  }
  # Item 8: family-driven global dispersion/shape parameter (item 8).
  if (!is.null(ir$global) && is.null(ir$dpar1) && !is.null(ir$priors[[ir$global$name]])) {
    d <- ir$priors[[ir$global$name]]
    lp <- lp + .brmscuda_prior_dens(d$type, x[[ir$global$name]], d$args) + d$trunc
  }
  if (!is.null(ir$dpar1)) {
    dp <- ir$dpar1
    b_nm <- paste0("b_", dp$name)
    i_nm <- paste0("Intercept_", dp$name)
    for (j in seq_along(dp$priors$b$descs)) {
      d <- dp$priors$b$descs[[j]]
      lp <- lp + .brmscuda_prior_dens(d$type, x[[b_nm]][j], d$args) + d$trunc
    }
    if (!is.null(dp$priors$Intercept)) {
      d <- dp$priors$Intercept
      lp <- lp + .brmscuda_prior_dens(d$type, x[[i_nm]], d$args) + d$trunc
    }
  }
  if (!is.null(ir$global2) && is.null(ir$dpar2) && !is.null(ir$priors[[ir$global2$name]])) {
    d <- ir$priors[[ir$global2$name]]
    lp <- lp + .brmscuda_prior_dens(d$type, x[[ir$global2$name]], d$args) + d$trunc
  }
  if (!is.null(ir$dpar2)) {
    dp <- ir$dpar2
    b_nm <- paste0("b_", dp$name)
    i_nm <- paste0("Intercept_", dp$name)
    for (j in seq_along(dp$priors$b$descs)) {
      d <- dp$priors$b$descs[[j]]
      lp <- lp + .brmscuda_prior_dens(d$type, x[[b_nm]][j], d$args) + d$trunc
    }
    if (!is.null(dp$priors$Intercept)) {
      d <- dp$priors$Intercept
      lp <- lp + .brmscuda_prior_dens(d$type, x[[i_nm]], d$args) + d$trunc
    }
  }
  if (!is.null(ir$global3) && is.null(ir$dpar3) && !is.null(ir$priors[[ir$global3$name]])) {
    d <- ir$priors[[ir$global3$name]]
    lp <- lp + .brmscuda_prior_dens(d$type, x[[ir$global3$name]], d$args) + d$trunc
  }
  if (!is.null(ir$dpar3)) {
    dp <- ir$dpar3
    b_nm <- paste0("b_", dp$name)
    i_nm <- paste0("Intercept_", dp$name)
    for (j in seq_along(dp$priors$b$descs)) {
      d <- dp$priors$b$descs[[j]]
      lp <- lp + .brmscuda_prior_dens(d$type, x[[b_nm]][j], d$args) + d$trunc
    }
    if (!is.null(dp$priors$Intercept)) {
      d <- dp$priors$Intercept
      lp <- lp + .brmscuda_prior_dens(d$type, x[[i_nm]], d$args) + d$trunc
    }
  }
  if (!is.null(ir$mv)) {
    mv <- ir$mv
    for (rp in mv$resps) {
      b_nm <- paste0("b_", rp$name)
      i_nm <- paste0("Intercept_", rp$name)
      s_nm <- paste0("sigma_", rp$name)
      n_nm <- paste0("nu_", rp$name)
      for (j in seq_along(rp$priors$b$descs)) {
        d <- rp$priors$b$descs[[j]]
        lp <- lp + .brmscuda_prior_dens(d$type, x[[b_nm]][j], d$args) + d$trunc
      }
      if (!is.null(rp$priors$Intercept)) {
        d <- rp$priors$Intercept
        lp <- lp + .brmscuda_prior_dens(d$type, x[[i_nm]], d$args) + d$trunc
      }
      if (!is.null(rp$priors$sigma)) {
        d <- rp$priors$sigma
        lp <- lp + .brmscuda_prior_dens(d$type, x[[s_nm]], d$args) + d$trunc
      }
      if (!is.null(rp$priors$nu)) {
        d <- rp$priors$nu
        lp <- lp + .brmscuda_prior_dens(d$type, x[[n_nm]], d$args) + d$trunc
      }
    }
    if (isTRUE(mv$has_rescor)) {
      lp <- lp + .brmscuda_lkj_cholesky_lpdf(x[["Lrescor"]], mv$rescor_eta)
      if (!is.null(mv$nu_prior)) {
        d <- mv$nu_prior
        lp <- lp + .brmscuda_prior_dens(d$type, x[["nu"]], d$args) + d$trunc
      }
    }
    return(lp)
  }
  if (!is.null(ir$nl)) {
    for (np in ir$nl$nlpars) {
      b_nm <- paste0("b_", np$name)
      for (j in seq_along(np$priors$b$descs)) {
        d <- np$priors$b$descs[[j]]
        lp <- lp + .brmscuda_prior_dens(d$type, x[[b_nm]][j], d$args) + d$trunc
      }
    }
  }
  if (!is.null(ir$mixture)) {
    mx <- ir$mixture
    for (cp in mx$comps) {
      b_nm <- paste0("b_", cp$dp_name)
      for (j in seq_along(cp$priors$b$descs)) {
        d <- cp$priors$b$descs[[j]]
        lp <- lp + .brmscuda_prior_dens(d$type, x[[b_nm]][j], d$args) + d$trunc
      }
      if (!is.null(cp$priors$Intercept)) {
        d <- cp$priors$Intercept
        iv <- if (isTRUE(mx$ordered)) x$ordered_Intercept[cp$k] else x[[paste0("Intercept_", cp$dp_name)]]
        lp <- lp + .brmscuda_prior_dens(d$type, iv, d$args) + d$trunc
      }
      if (!is.null(cp$priors$g1)) {
        d <- cp$priors$g1
        lp <- lp + .brmscuda_prior_dens(d$type, x[[cp$g1_name]], d$args) + d$trunc
      }
      if (!is.null(cp$priors$g2)) {
        d <- cp$priors$g2
        lp <- lp + .brmscuda_prior_dens(d$type, x[[cp$g2_name]], d$args) + d$trunc
      }
    }
    th <- x[["theta"]]
    alpha <- mx$con_theta
    c_dir <- lgamma(sum(alpha)) - sum(lgamma(alpha))
    for (k in seq_len(mx$K)) {
      if (alpha[k] != 1.0) lp <- lp + (alpha[k] - 1.0) * log(th[k])
    }
    lp <- lp + c_dir
    return(lp)
  }
  if (!is.null(ir$categorical)) {
    for (dp in ir$categorical$dpars) {
      b_nm <- paste0("b_", dp$name)
      i_nm <- paste0("Intercept_", dp$name)
      for (j in seq_along(dp$priors$b$descs)) {
        d <- dp$priors$b$descs[[j]]
        lp <- lp + .brmscuda_prior_dens(d$type, x[[b_nm]][j], d$args) + d$trunc
      }
      if (!is.null(dp$priors$Intercept)) {
        d <- dp$priors$Intercept
        lp <- lp + .brmscuda_prior_dens(d$type, x[[i_nm]], d$args) + d$trunc
      }
    }
  }
  if (!is.null(ir$arma)) {
    if (ir$arma$Kar > 0L && !is.null(ir$arma$ar_prior)) {
      d <- ir$arma$ar_prior
      for (k in seq_len(ir$arma$Kar)) {
        lp <- lp + .brmscuda_prior_dens(d$type, x[["ar"]][k], d$args) + d$trunc
      }
    }
    if (ir$arma$Kma > 0L && !is.null(ir$arma$ma_prior)) {
      d <- ir$arma$ma_prior
      for (k in seq_len(ir$arma$Kma)) {
        lp <- lp + .brmscuda_prior_dens(d$type, x[["ma"]][k], d$args) + d$trunc
      }
    }
  }
  # P3.7 RE: per-term sd_t prior (x$sd_t holds the M_t constrained values).
  for (t in seq_along(ir$priors$sd)) {
    d <- ir$priors$sd[[t]]
    sdt <- x[[sprintf("sd_%d", t)]]
    if (!is.null(d$per_m)) {
      for (k in seq_along(sdt)) {
        dm <- d$per_m[[k]]
        lp <- lp + .brmscuda_prior_dens(dm$type, sdt[k], dm$args) + dm$trunc
      }
    } else {
      for (s in sdt) {
        lp <- lp + .brmscuda_prior_dens(d$type, s, d$args)
      }
      lp <- lp + d$trunc
    }
  }
  # item 5: LKJ prior on the cholesky factors of correlated terms (x$L_t is the
  # K x K constrained factor from .brmscuda_constrain_q).
  if (!is.null(ir$re)) {
    for (t in seq_len(ir$re$T)) {
      if (isTRUE(ir$re$corr_t[t])) {
        lp <- lp + .brmscuda_lkj_cholesky_lpdf(
          x[[sprintf("L_%d", t)]], ir$re$corr_eta[t])
      }
    }
  }
  lp
}

# Recursively collect all variable names of a (nested) variable skeleton.
.brmscuda_skel_names <- function(x) {
  if (!is.list(x)) return(character(0))
  unlist(c(names(x), lapply(x, .brmscuda_skel_names)), use.names = FALSE)
}