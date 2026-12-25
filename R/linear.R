# linear.R -- fast engine for models whose predictor is eta = A * theta.
#
# Covers one response with population-level, spline, HSGP and (un)correlated
# group-level terms on mu and population-level predictors on the family
# parameters. .brmscuda_linear() turns an IR plus packed datasets into an
# "execution IR" that the generic writers, codegen and runner handle like any
# other model; NULL means the model stays on the general double precision engine.
#
# Modes: "gram"   gaussian / lognormal with one sigma: sufficient statistics.
#        "single" everything else: per-observation work in single precision
#                 (family density in double precision where no single precision
#                 form exists).
# On the GPU, "gram" and "single" with a single precision density run in single
# precision throughout (plan$fp32), unless the scale of the data forbids it. The
# generated C++ is written in double and converted by .brmscuda_fp32_text().

.LM_FLOAT_FAMILIES <- c("student", "bernoulli", "binomial", "poisson", "negbinomial",
                        "geometric", "gamma", "exponential", "weibull", "beta")
.LM_ORDINAL <- c("cumulative", "sratio", "cratio", "acat")
.LM_LOCATION <- c("gaussian", "student", "skew_normal", "exgaussian", "asym_laplace")
# Largest data: rows, coefficients, dense columns, and values in the matrix of the data.
# Arrays that do not fit into shared memory are moved by .brmscuda_spill().
.LM_MAX_N <- 2^20
.LM_MAX_P <- 2^17
.LM_MAX_DENSE <- 2048L
.LM_MAX_VALUES <- 5e8
# Up to this size the log density is small enough for single precision throughout.
.LM_FP32_N <- 65536L
.LM_FP32_P <- 8192L
.LM_AUX0 <- 8L  # leading per-dataset scalars in aux_d

.lm_pow2 <- function(n, lo) as.integer(max(lo, 2^ceiling(log2(max(n, 1)))))
# Censored lognormal data are packed as log(y), a gaussian model.
.lm_is_location <- function(ir) {
  (ir$family$name %in% .LM_LOCATION ||
     (ir$family$name == "lognormal" && !is.null(ir$cens_trunc))) &&
    identical(ir$family$link, "identity")
}
# Predictor k besides the main one: a family parameter, or a category's mean.
.lm_dpar <- function(ir, k) {
  if (!is.null(ir$categorical)) ir$categorical$dpars[[k]] else ir[[paste0("dpar", k)]]
}
.lm_dpars <- function(ir) {
  if (!is.null(ir$categorical)) return(ir$categorical$dpars)
  list(ir$dpar1, ir$dpar2, ir$dpar3)
}
.lm_re_dims <- function(ir) {
  re <- ir$re
  T <- if (is.null(re)) 0L else as.integer(re$T)
  g <- function(s) vapply(seq_len(T), function(t) as.integer(re[[paste0(s, t)]]), 1L)
  list(T = T, M = g("M_"), J = g("N_"))
}

# Does predictor k have an offset of its own (categorical models)?
.lm_dpar_offset <- function(ir, k) isTRUE(.lm_dpar(ir, k)$offset_col >= 0L)

# Predictor each coefficient of group-level term t belongs to: 0 is the main one.
.lm_re_target <- function(ir, t) {
  as.integer(ir$re$target_dpar_t[[t]] %||% integer(ir$re[[paste0("M_", t)]]))
}

# All HSGPs of a model, one entry per level of a `by` variable. The basis
# columns of a level are zero for the rows of the other levels.
.lm_gps <- function(ir) {
  unlist(lapply(seq_along(ir$gp$terms), function(i) {
    g <- ir$gp$terms[[i]]
    lapply(seq_len(g$Kgp), function(k) {
      s <- g$subs[[k]]
      list(term = i, k = k, z = if (g$Kgp == 1L) paste0("zgp_", i) else sprintf("zgp_%d_%d", i, k),
           size = as.integer(s$z_size), obs_d_off = s$obs_d_off, aux_d_off = s$aux_d_off,
           hsgp = isTRUE(g$is_hsgp), obs_i_col = s$obs_i_col, has_cgp = isTRUE(s$has_cgp),
           Dgp = g$Dgp, Dls = g$Dls, cov_code = g$cov_code, sdgp_prior = g$sdgp_priors[[k]],
           lscale_priors = g$lscale_priors[(k - 1L) * g$Dls + seq_len(g$Dls)])
    })
  }), recursive = FALSE)
}

# ---- exact GPs ----
# f = sdgp * S(lscale) z with the symmetric root S of the correlation matrix,
# interpolated in s = asinh(D / (u0 lscale)); see brmscuda_gproot.cu. With this
# spacing and six nodes the error of S is about 3e-6.
.LM_GPX_H <- 0.08
.LM_GPX_U0 <- 0.5
.LM_GPX_P <- 6L
.LM_GPX_MAX_NODES <- 320L

.brmscuda_gproot_symbol <- function(name) {
  if (is.null(.BRMSCUDA_ENV$gproot_dll)) {
    .BRMSCUDA_ENV$gproot_dll <- dyn.load(.brmscuda_cached_dll("brmscuda_gproot.cu", "the Gaussian process tables"))
  }
  getNativeSymbolInfo(name, .BRMSCUDA_ENV$gproot_dll)$address
}

# Distances of one exact GP of one packed dataset.
.lm_gpx_design <- function(g, p) {
  X <- matrix(p$aux_d[g$aux_d_off + seq_len(g$size * g$Dgp)], g$size, g$Dgp, byrow = TRUE)
  d2 <- unname(as.matrix(stats::dist(X))^2)
  d <- sqrt(d2[d2 > 0])
  list(d2 = d2, D = if (length(d)) max(d) else 1, dmin = if (length(d)) min(d) else 1)
}

# Tables for all datasets: a list over GPs with the number of nodes and one
# table per dataset. NULL if some points are too close together.
.lm_gpx_plan <- function(ir, packed) {
  lapply(.lm_gps(ir), function(g) {
    if (g$hsgp) return(NULL)
    keys <- vapply(packed, function(p) {
      paste(format(p$aux_d[g$aux_d_off + seq_len(g$size * g$Dgp)], digits = 17), collapse = " ")
    }, "")
    first <- which(!duplicated(keys))
    des <- lapply(packed[first], function(p) .lm_gpx_design(g, p))
    # beyond this node exp(-d^2 / (2 l^2)) < 3e-11 for all pairs
    s_max <- max(vapply(des, function(d) asinh(7 * d$D / d$dmin / .LM_GPX_U0), 0))
    nodes <- as.integer(16 * ceiling((s_max / .LM_GPX_H + .LM_GPX_P) / 16))
    tri <- g$size * (g$size + 1L) / 2L
    if (nodes > .LM_GPX_MAX_NODES) return(NA)
    # do.call(): R CMD check would evaluate the symbol, which compiles the library
    tab <- do.call(".C", list(.brmscuda_gproot_symbol("brmscuda_gproot_table"), as.integer(g$size), length(des),
              unlist(lapply(des, `[[`, "d2")), vapply(des, `[[`, 0, "D"), .LM_GPX_U0, nodes,
              .LM_GPX_H, out = double(length(des) * nodes * tri),
              as.integer(max(1L, parallel::detectCores()))))$out
    if (!all(is.finite(tab))) return(NA)
    list(nodes = nodes, tri = as.integer(tri), D = vapply(des, `[[`, 0, "D"),
         tab = matrix(tab, ncol = length(des)), id = match(keys, keys[first]))
  })
}

# Rotate the latent GP variables of draws (rows of q, unconstrained) between
# the engine's parametrisation and that of brms.
.lm_gpx_rotate <- function(ir, packed, q, to_brms = TRUE) {
  gps <- Filter(function(g) !g$hsgp, .lm_gps(ir))
  if (!length(gps)) return(q)
  par <- stats::setNames(ir$params, vapply(ir$params, `[[`, "", "name"))
  hyper <- function(nm, k) {
    p <- par[[nm]]
    .brmscuda_constrain1(p$transform, p$lb, p$ub, q[, p$q_offset + k])
  }
  n <- nrow(q) / length(packed)
  for (g in gps) {
    sd <- hyper(paste0("sdgp_", g$term), g$k)
    ls <- hyper(paste0("lscale_", g$term), g$k)
    jj <- par[[g$z]]$q_offset + seq_len(g$size)
    for (b in seq_along(packed)) {
      i <- (b - 1L) * n + seq_len(n)
      q[i, jj] <- t(matrix(do.call(".C", list(
        .brmscuda_gproot_symbol("brmscuda_gproot_rotate"), as.integer(g$size), as.integer(n),
        as.numeric(.lm_gpx_design(g, packed[[b]])$d2), as.numeric(sd[i]), as.numeric(ls[i]),
        z = as.numeric(t(q[i, jj, drop = FALSE])), if (to_brms) 0L else 1L,
        as.integer(max(1L, parallel::detectCores())), NAOK = TRUE))$z, g$size))
    }
  }
  q
}

# Density and gradient in the parametrisation of brms. The latent variables of
# the two differ by a rotation, so the density is the same. The rotation also
# depends on the hyperparameters; that part uses central differences.
.lm_gpx_eval <- function(ir, packed, q, device, force, quiet) {
  n <- nrow(q)
  back <- function(q) .lm_gpx_rotate(ir, packed, q, to_brms = FALSE)
  qn <- back(q)
  r <- .brmscuda_eval(ir, qn, device, force, quiet, "auto", native = TRUE)
  g <- r$grad
  off <- stats::setNames(lapply(ir$params, `[[`, "q_offset"), vapply(ir$params, `[[`, "", "name"))
  for (gp in Filter(function(x) !x$hsgp, .lm_gps(ir))) {
    zz <- off[[gp$z]] + seq_len(gp$size)
    # the rotation is linear in z: its transpose maps the gradient
    J <- vapply(seq_along(zz), function(j) {
      e <- q
      e[, zz] <- 0
      e[, zz[j]] <- 1
      rowSums(back(e)[, zz, drop = FALSE] * r$grad[, zz, drop = FALSE])
    }, numeric(n))
    g[, zz] <- J
    for (h in c(off[[paste0("sdgp_", gp$term)]] + gp$k, off[[paste0("lscale_", gp$term)]] + gp$k)) {
      eps <- 1e-4
      d <- (back(replace(q, cbind(seq_len(n), h), q[, h] + eps)) -
              back(replace(q, cbind(seq_len(n), h), q[, h] - eps))) / (2 * eps)
      g[, h] <- r$grad[, h] + rowSums(d[, zz, drop = FALSE] * r$grad[, zz, drop = FALSE])
    }
  }
  list(lp = r$lp, grad = g)
}

# Which mode applies to this IR, or NULL.
.brmscuda_linear_mode <- function(ir) {
  off <- c("mo", "rate", "se", "me", "mi",
           "mv", "nl", "mixture", "arma", "shrinkage", "runtime_ub")
  if (any(!vapply(off, function(nm) is.null(ir[[nm]]), logical(1)))) return(NULL)
  # ordinal models carry the fixed disc = 1
  cn <- if (is.null(ir$ordinal)) ir$constants else ir$constants[names(ir$constants) != "disc"]
  if (length(cn) || (length(ir$constants$disc) && !identical(as.numeric(ir$constants$disc), 1))) return(NULL)
  if (isTRUE(ir$fp32_gemv) || is.null(ir$data$Y)) return(NULL)
  fam <- ir$family$name
  if (!is.null(ir$ordinal)) {
    if (!fam %in% .LM_ORDINAL || ir$ordinal$Kcs > 0L || ir$ordinal$nthres > 32L ||
        !is.null(ir$global)) return(NULL)
  } else if (!is.null(ir$categorical)) {
    if (ir$categorical$ncat > 17L || !is.null(ir$smooth) || !is.null(ir$gp) ||
        isTRUE(ir$likelihood$has_offsets) || isTRUE(ir$has_intercept) || ir$Kc > 0L) return(NULL)
  } else if (!fam %in% names(.BRMSCUDA_CANONICAL_LINK)) return(NULL)
  if (!is.null(ir$cens_trunc)) {
    # left and right censoring of families with a closed form in single precision
    ct <- ir$cens_trunc
    if (!isTRUE(ct$has_cens) || isTRUE(ct$has_rcens) || isTRUE(ct$has_trunc) ||
        !fam %in% c("gaussian", "lognormal", "weibull", "exponential") ||
        !identical(ir$family$link, unname(.BRMSCUDA_CANONICAL_LINK[fam])) ||
        !is.null(ir$dpar2) || !is.null(ir$dpar3) ||
        (!is.null(ir$dpar1) && !fam %in% c("gaussian", "lognormal"))) return(NULL)
  }
  dps <- .lm_dpars(ir)
  if (any(vapply(dps, function(d) !is.null(d$const_int), NA))) return(NULL)
  re <- ir$re
  if (!is.null(re) && (any(re$by_t %in% TRUE) || any(re$mm_K > 0L))) return(NULL)
  for (g in ir$gp$terms) {
    # an exact GP needs a single length-scale, see .lm_gpx_plan()
    if (!isTRUE(g$is_hsgp) && (g$Dls != 1L || g$cov_code != 0L)) return(NULL)
  }
  has_dpar <- any(!vapply(dps, is.null, logical(1))) || !is.null(ir$cens_trunc)
  if (fam %in% c("gaussian", "lognormal") && ir$family$link == "identity" && !has_dpar) {
    return("gram")
  }
  "single"
}

# Columns of A in theta order. Dense columns come first, then one block of
# M * J columns per group-level term.
.lm_layout <- function(ir) {
  sm <- ir$smooth
  pos <- 0L
  take <- function(n) {
    o <- pos
    pos <<- pos + as.integer(n)
    o
  }
  out <- list(int = if (isTRUE(ir$has_intercept)) take(1L))
  out$b <- take(ir$Kc)
  if (!is.null(sm)) {
    out$bs <- take(sm$Ks)
    out$zs <- lapply(sm$terms, function(ti) lapply(ti$knots, take))
  }
  if (!is.null(ir$gp)) out$gp <- lapply(.lm_gps(ir), function(g) take(g$size))
  out$P_dense <- pos
  d <- .lm_re_dims(ir)
  out$re <- lapply(seq_len(d$T), function(t) take(d$M[t] * d$J[t]))
  out$P <- pos
  out
}

# Dense part of A for one packed dataset.
.lm_dense <- function(ir, p) {
  sm <- ir$smooth
  col <- function(o, n) p$obs_d[, o + seq_len(n), drop = FALSE]
  A <- do.call(cbind, c(
    if (isTRUE(ir$has_intercept)) list(rep(1, p$N)),
    if (ir$Kc > 0L) list(p$Xc),
    if (!is.null(sm)) c(
      if (sm$Ks > 0L) list(col(sm$xs_obs_off, sm$Ks)),
      unlist(lapply(sm$terms, function(ti) Map(col, ti$obs_offs, ti$knots)), recursive = FALSE)),
    lapply(.lm_gps(ir), function(g) {
      if (g$hsgp) return(col(g$obs_d_off, g$size))
      j <- p$obs_i[, g$obs_i_col + 1L]
      outer(j, seq_len(g$size), `==`) * (if (g$has_cgp) p$obs_d[, g$obs_d_off + 1L] else 1)
    })))
  A %||% matrix(0, p$N, 0L)
}

# ---- product bases ----
# In a multi-dimensional HSGP and in the penalised blocks of t2(), the row of
# observation n is an outer product u_n v_n'. The kernel then reads K1 + K2
# numbers per observation instead of K1 * K2, which for large bases decides the
# speed: the full matrix does not fit into the caches of a GPU, the factors do.

# Factors of an N x (K1 * K2) block (K1 runs fastest), or NULL if it is not one.
.lm_factor <- function(X, K1) {
  K2 <- ncol(X) %/% K1
  N <- nrow(X)
  a <- abs(X)
  top <- max.col(a, ties.method = "first")
  i <- (top - 1L) %% K1
  j <- (top - 1L) %/% K1
  piv <- X[cbind(seq_len(N), top)]
  zero <- piv == 0
  piv[zero] <- 1
  U <- matrix(X[cbind(rep(seq_len(N), K1), rep(seq_len(K1), each = N) + K1 * rep(j, K1))], N)
  V <- matrix(X[cbind(rep(seq_len(N), K2), rep(i, K2) + 1L + K1 * rep(seq_len(K2) - 1L, each = N))], N) / piv
  err <- abs(U[, rep(seq_len(K1), K2), drop = FALSE] * V[, rep(seq_len(K2), each = K1), drop = FALSE] - X)
  if (anyNA(err) || any(err > 1e-9 * abs(piv))) return(NULL)
  cbind(U, V)
}

# Dense blocks of the layout that factorise in this dataset.
.lm_tensor_plan <- function(ir, lay, p) {
  gps <- .lm_gps(ir)
  zs <- if (!is.null(ir$smooth)) unlist(Map(function(o, ti) Map(function(oo, k) c(oo, k), o, ti$knots),
                                            lay$zs, ir$smooth$terms), recursive = FALSE)
  blk <- c(zs, Map(function(o, g) if (g$hsgp && g$Dgp > 1L) c(o, g$size), lay$gp, gps))
  blk <- Filter(function(b) length(b) && b[2L] >= 24L, blk)
  if (!length(blk)) return(NULL)
  A <- .lm_dense(ir, p)
  out <- lapply(blk, function(b) {
    n <- as.integer(b[2L])
    d <- Filter(function(k) n %% k == 0L && 2L * (k + n %/% k) <= n, seq_len(n))
    for (k in d[order(d + n / d)]) {
      if (!is.null(.lm_factor(A[, b[1L] + seq_len(n), drop = FALSE], k))) {
        return(list(o = as.integer(b[1L]), K1 = k, K2 = n %/% k))
      }
    }
  })
  out <- unname(Filter(Negate(is.null), out))
  if (length(out)) out
}

# Dense columns that are stored in full, in theta order (0-based).
.lm_full_cols <- function(lay, tens) {
  setdiff(seq_len(lay$P_dense) - 1L,
          c(lay$int, unlist(lapply(tens, function(b) b$o + seq_len(b$K1 * b$K2) - 1L))))
}

.lm_float_bits <- function(x) {
  # + 0 turns -0 into 0, whose bit pattern would read as NA_integer_
  readBin(writeBin(as.numeric(x) + 0, raw(), size = 4L), "integer", n = length(x), size = 4L)
}

# Reference point for the dense columns: weighted least squares.
.lm_reference <- function(A, y, w) {
  # Any reference is exact, because the linear term is kept. A light ridge on
  # standardised columns keeps it small when columns are nearly collinear (GP
  # and spline bases), where least squares coefficients would be huge and
  # differences from them would lose digits.
  P <- ncol(A)
  if (!P) return(numeric(0))
  sw <- sqrt(w)
  sc <- sqrt(colSums(A^2 * w))
  sc[!(sc > 0)] <- 1
  # The intercept takes the mean of the outcome. Otherwise the ridge would share
  # it with columns that are nearly constant.
  int <- all(A[, 1L] == 1)
  m <- if (int) colSums(A * w) / sum(w) else numeric(P)
  my <- if (int) sum(w * y) / sum(w) else 0
  B <- sweep(sweep(A, 2L, m) * sw, 2L, sc, "/")
  R <- chol(crossprod(B) + diag(1e-3, P))
  b <- numeric(P)
  r <- sw * (y - my)
  # repeats remove the shrinkage of everything the data determine well
  for (i in 1:3) {
    b <- b + backsolve(R, backsolve(R, crossprod(B, r), transpose = TRUE))
    r <- sw * (y - my) - as.numeric(B %*% b)
  }
  b <- as.numeric(b) / sc
  if (int) b[1L] <- my - sum(m[-1L] * b[-1L])
  b
}

# Offset of GP i within the GP block: the frequencies of an HSGP; the largest
# distance and the table of an exact GP.
.lm_gp_off <- function(ir, i, gpx = NULL) {
  sz <- vapply(seq_along(.lm_gps(ir)), function(j) {
    g <- .lm_gps(ir)[[j]]
    x <- gpx[[j]]
    as.integer(if (g$hsgp) g$size * g$Dgp else 1L + x$nodes * x$tri)
  }, 1L)
  as.integer(sum(sz[seq_len(i - 1L)]))
}

# Everything one dataset needs at run time.
.lm_pack <- function(ir, plan, p, b = 1L) {
  lay <- plan$layout
  fam <- ir$family$name
  A <- .lm_dense(ir, p)
  N <- p$N
  y <- as.numeric(p$Y)
  w <- if (isTRUE(ir$likelihood$has_weights)) as.numeric(p$weights) else rep(1, N)
  o <- if (isTRUE(ir$likelihood$has_offsets)) as.numeric(p$offsets) else numeric(N)
  gp_aux <- unlist(Map(function(g, x) {
    if (g$hsgp) p$aux_d[g$aux_d_off + seq_len(g$size * g$Dgp)] else c(x$D[x$id[b]], x$tab[, x$id[b]])
  }, .lm_gps(ir), plan$gpx))
  rd <- .lm_re_dims(ir)
  M <- rd$M
  J <- rd$J
  s <- numeric(.LM_AUX0)
  s[1L] <- sum(w)

  if (plan$mode == "gram") {
    s[2L] <- -0.5 * log(2 * pi) * sum(w)
    if (fam == "lognormal") {
      s[2L] <- s[2L] - sum(w * log(y))
      y <- log(y)
    }
    y <- y - o
    Zs <- lapply(seq_len(rd$T), function(t) {
      Z <- matrix(p$re_Z[[t]], ncol = M[t])
      do.call(cbind, lapply(seq_len(M[t]), function(m) {
        B <- matrix(0, N, J[t])
        B[cbind(seq_len(N), p$re_J[[t]])] <- Z[, m]
        B
      }))
    })
    th0 <- c(.lm_reference(A, y, w), numeric(lay$P - lay$P_dense))
    A <- do.call(cbind, c(list(A), Zs))
    r <- y - as.numeric(A %*% th0)
    s[3L] <- sum(w * r^2)
    s0 <- 0.5 * log(max(s[3L] / s[1L], 1e-20))
    s[4L] <- s0
    s[5L] <- -s[1L] * (s0 + 0.5)
    G <- crossprod(A * w, A)
    return(list(N = 1L, Y = 0,
                aux_d = c(s, th0, as.numeric(crossprod(A, w * r)), as.numeric(G), gp_aux),
                fp32_ok = .lm_fp32_ok(abs(th0) * sqrt(diag(G)) / exp(s0))))
  }

  # single precision mode
  th0 <- numeric(lay$P_dense)
  y1 <- y
  y2 <- counts <- NULL
  tr <- if (plan$has_tr) as.numeric(p$trials)
  wu <- w  # weights of the terms that only uncensored observations have
  if (plan$has_c) {
    cc <- as.integer(p$obs_i[, ir$cens_trunc$cens_oi_col + 1L])
    wu <- w * (cc == 0L)
    s[1L] <- sum(wu)
    if (fam == "lognormal") y <- log(y)
  }
  if (.lm_is_location(ir)) {
    th0 <- .lm_reference(A, y - o, w)
    y1 <- y - o - as.numeric(A %*% th0)
    prec <- abs(th0) * sqrt(colSums(A^2 * w)) / sqrt(max(sum(w * y1^2) / sum(w), 1e-300))
  } else {
    # how precisely the data fix the intercept, relative to its size
    n_w <- sum(w)
    cv <- function(l) abs(mean(l)) * sqrt(n_w) / max(stats::sd(l), 1e-300)
    prec <- switch(fam,
      poisson = , negbinomial = abs(log(max(sum(w * y), 0.5) / n_w)) * sqrt(sum(w * y)),
      binomial = {
        ph <- (sum(w * y) + 0.5) / (sum(w * tr) + 1)
        abs(stats::qlogis(ph)) * sqrt(sum(w * tr) * ph * (1 - ph))
      },
      gamma = , exponential = , weibull = if (length(y) > 1L) cv(log(pmax(y, 1e-300))) else 0,
      beta = if (length(y) > 1L) cv(stats::qlogis(y)) else 0,
      0)
  }
  fp32_ok <- .lm_fp32_ok(prec)
  if (plan$density == "float") {
    counts_fam <- fam %in% c("poisson", "negbinomial", "geometric")
    ly <- if (counts_fam || fam %in% c("gamma", "exponential", "weibull", "beta")) log(pmax(y, 1e-300))
    s[2L] <- switch(fam,
      gaussian = -0.5 * log(2 * pi) * sum(wu),
      lognormal = -sum(wu * (0.5 * log(2 * pi) + y)),
      binomial = sum(w * (lchoose(tr, y) + ifelse(y > 0, y * log(y / tr), 0) +
                            ifelse(y < tr, (tr - y) * log1p(-y / tr), 0))),
      poisson = , negbinomial = , geometric = sum(w * (ifelse(y > 0, y * ly - y, 0) - lgamma(y + 1))),
      gamma = , exponential = , weibull = -sum(wu * ly),
      beta = -sum(w * (ly + log1p(-y))),
      0)
    if (counts_fam) y2 <- ifelse(y > 0, ly, 0)
    if (fam == "binomial") y2 <- ifelse(y > 0 & y < tr, log(pmax(y, 1) / pmax(tr - y, 1)), 0)
    if (fam %in% c("gamma", "exponential", "weibull")) y1 <- ly
    if (fam == "categorical") y1 <- match(y, vapply(ir$categorical$dpars, `[[`, 1L, "cat_idx"), nomatch = 0L)
    if (fam == "beta") {
      y1 <- ly
      y2 <- log1p(-y)
    }
    if (plan$nt) {
      # weight per category
      counts <- numeric(plan$nk)
      agg <- rowsum(w, y)
      counts[as.integer(rownames(agg))] <- agg
    }
  }
  X_d <- lapply(plan$dpars, function(k) {
    dp <- .lm_dpar(ir, k)
    cols <- c(if (dp$Kc > 0L) dp$obs_d_offset + seq_len(dp$Kc),
              if (.lm_dpar_offset(ir, k)) dp$offset_col + 1L)
    if (length(cols)) p$obs_d[, cols, drop = FALSE]
  })
  # Rows are sorted by the first grouping factor; the other terms get a
  # permutation. The likelihood does not depend on the row order.
  ord <- if (rd$T) order(p$re_J[[1L]]) else seq_len(N)
  f <- function(x) .lm_float_bits(x[ord])
  fm <- function(X) if (!is.null(X)) .lm_float_bits(X[ord, , drop = FALSE])
  starts <- vector("list", rd$T)
  re_blk <- list()
  for (t in seq_len(rd$T)) {
    j <- as.integer(p$re_J[[t]])[ord]
    starts[[t]] <- c(0L, cumsum(tabulate(j, J[t])))
    re_blk[[t]] <- c(j - 1L, if (t > 1L) order(j) - 1L, fm(matrix(p$re_Z[[t]], ncol = M[t])))
  }
  v <- c(f(y1), if (plan$has_y2) f(y2), if (plan$has_o) f(o), if (plan$has_w) f(w),
         if (plan$has_tr) f(tr), if (plan$has_c) cc[ord],
         fm(A[, .lm_full_cols(lay, plan$tens) + 1L, drop = FALSE]),
         unlist(lapply(plan$tens, function(b) {
           X <- .lm_factor(A[, b$o + seq_len(b$K1 * b$K2), drop = FALSE], b$K1)
           if (is.null(X)) stop(structure(class = c("brmscuda_no_tensor", "error", "condition"),
                                          list(message = "not a product basis", call = NULL)))
           fm(X)
         })),
         unlist(lapply(X_d, fm)), unlist(re_blk))
  stopifnot(length(v) == as.numeric(N) * plan$n_oi)
  list(N = N, Y = y[ord],
       # the writers store t(obs_i): this gives N-long columns one after another
       obs_i = t(matrix(v, nrow = plan$n_oi, ncol = N)),
       aux_d = c(s, th0, counts, gp_aux), aux_i = if (rd$T) unlist(starts),
       fp32_ok = fp32_ok)
}

# Execution IR and packed data of the fast engine, or NULL if it does not apply.
.brmscuda_linear <- function(ir, packed, tensor = TRUE) {
  ir0 <- ir
  mode <- .brmscuda_linear_mode(ir)
  if (is.null(mode)) return(NULL)
  # the thresholds take the place of the intercept
  if (!is.null(ir$ordinal)) ir$has_intercept <- FALSE
  lay <- .lm_layout(ir)
  fam <- ir$family$name
  if ((lay$P < 1L && is.null(ir$categorical)) || lay$P > .LM_MAX_P || lay$P_dense > .LM_MAX_DENSE) return(NULL)
  N_max <- max(vapply(packed, function(p) as.integer(p$N), 1L))
  y_max <- max(vapply(packed, function(p) max(abs(p$Y)), 1))
  dpars <- which(!vapply(.lm_dpars(ir), is.null, NA))
  if (mode == "gram" && lay$P > 160L) {
    if (fam == "lognormal") return(NULL)
    mode <- "single"
  }
  plan <- list(mode = mode, layout = lay, dpars = dpars, nt = as.integer(ir$ordinal$nthres %||% 0L))
  if (mode == "single") {
    if (N_max > .LM_MAX_N || as.numeric(N_max) * lay$P_dense > .LM_MAX_VALUES || y_max > 2^23) return(NULL)
    canonical <- if (plan$nt) ir$family$link == "logit" else
      identical(ir$family$link, unname(.BRMSCUDA_CANONICAL_LINK[fam]))
    plan$density <- if (!is.null(ir$categorical) || !is.null(ir$cens_trunc)) "float" else if (canonical && (plan$nt > 0L ||
      ((fam == "gaussian" && all(dpars == 1L)) ||
       (fam %in% .LM_FLOAT_FAMILIES && !length(dpars))))) "float" else "double"
    if (plan$nt && plan$density == "float") plan$nk <- plan$nt + 1L
    plan$tile <- .lm_pow2(N_max, 128L)
    plan$has_c <- !is.null(ir$cens_trunc)
    plan$has_y2 <- plan$density == "float" &&
      fam %in% c("binomial", "poisson", "negbinomial", "geometric", "beta")
    plan$has_o <- isTRUE(ir$likelihood$has_offsets) && !.lm_is_location(ir)
    plan$has_w <- isTRUE(ir$likelihood$has_weights)
    plan$has_tr <- isTRUE(ir$likelihood$has_trials)
    rd <- .lm_re_dims(ir)
    if (tensor) plan$tens <- .lm_tensor_plan(ir, lay, packed[[1L]])
    plan$n_oi <- as.integer(
      1L + plan$has_y2 + plan$has_o + plan$has_w + plan$has_tr + plan$has_c +
      length(.lm_full_cols(lay, plan$tens)) + sum(vapply(plan$tens, function(b) b$K1 + b$K2, 1L)) +
      sum(vapply(dpars, function(k) as.integer(.lm_dpar(ir, k)$Kc) + .lm_dpar_offset(ir, k), 1L)) +
      sum(rd$M) + rd$T + max(rd$T - 1L, 0L))
  }
  if (!is.null(ir$gp)) {
    plan$gpx <- .lm_gpx_plan(ir, packed)
    if (anyNA(plan$gpx)) return(NULL)
  }
  lp <- tryCatch(lapply(seq_along(packed), function(b) .lm_pack(ir, plan, packed[[b]], b)),
                 brmscuda_no_tensor = function(e) NULL)
  if (is.null(lp)) return(.brmscuda_linear(ir0, packed, tensor = FALSE))
  nodes <- unlist(lapply(plan$gpx, `[[`, "nodes"))
  if (length(nodes)) plan$gpx <- lapply(plan$gpx, function(x) x[c("nodes", "tri")]) else plan$gpx <- NULL
  plan$fp32 <- (mode == "gram" || (plan$density == "float" && N_max <= .LM_FP32_N && lay$P <= .LM_FP32_P)) &&
    all(vapply(lp, `[[`, NA, "fp32_ok")) && !identical(Sys.getenv("BRMSCUDA_FP32"), "0")
  lp <- lapply(lp, function(p) p[names(p) != "fp32_ok"])
  plan$threads <- if (ir$D <= 64L && (mode == "gram" || plan$tile <= 1024L)) 32L else 128L
  ex <- ir
  ex$Kc <- 0L
  ex$re <- NULL
  ex$likelihood$has_trials <- ex$likelihood$has_offsets <- ex$likelihood$has_weights <- FALSE
  ex$data <- lp[[1L]]
  ex$data$Xc <- matrix(0, lp[[1L]]$N, 0L)
  plan$ir <- ir
  ex$linear <- plan
  tf <- tempfile("brmscuda_key_")
  on.exit(unlink(tf))
  writeLines(as.character(c("linear", ir$structure_hash, unlist(plan[
    c("mode", "density", "tile", "nk", "has_y2", "has_o", "has_w", "has_tr", "has_c", "n_oi", "fp32", "threads")]),
    if (length(nodes)) c("gpx", nodes), if (length(plan$tens)) c("tensor", unlist(plan$tens)))), tf)
  ex$structure_hash <- substr(unname(tools::md5sum(tf)), 1L, 16L)
  list(ir = ex, packed = lp)
}

# Which engine a run used, for the fit's metadata.
.brmscuda_engine_label <- function(ir) {
  pl <- ir$linear
  if (is.null(pl)) return("general (double precision)")
  if (pl$mode == "gram") {
    return(sprintf("sufficient statistics (%s precision)", if (.lm_fp32(ir)) "single" else "double"))
  }
  if (.lm_fp32(ir)) return("linear (single precision)")
  if (pl$density == "float") "linear (single precision likelihood)"
  else "linear (single precision predictor, double precision density)"
}

# ---- code generation ---------------------------------------------------------

.brmscuda_codegen_linear_text <- function(ex) {
  plan <- ex$linear
  ir <- plan$ir
  lay <- plan$layout
  gram <- plan$mode == "gram"
  fam <- ir$family$name
  P <- lay$P
  Pd <- lay$P_dense
  num <- function(x) gsub("std::numeric_limits<double>::infinity()", "kInf", .brmscuda_fmt_num(x), fixed = TRUE)
  par <- stats::setNames(ir$params, vapply(ir$params, function(p) p$name, ""))
  off <- function(nm) as.integer(par[[nm]]$q_offset)
  rd <- .lm_re_dims(ir)
  T <- rd$T
  M <- rd$M
  J <- rd$J
  re <- ir$re
  corr <- vapply(seq_len(T), function(t) isTRUE(re$corr_t[t]), NA)
  smooths <- ir$smooth$terms
  gps <- .lm_gps(ir)
  dpk <- function(k) .lm_dpar(ir, k)

  # ---- priors ----
  tabs <- character(0)
  tab_n <- 0L
  pr_const <- 0  # sum of all prior constants, for the single precision build
  is_flat <- function(d) is.null(d) || (d$type == 0L && d$trunc == 0)
  prior_tab <- function(descs) {
    tab_n <<- tab_n + 1L
    n <- length(descs)
    lst <- function(f) paste(vapply(descs, f, ""), collapse = ", ")
    tabs <<- c(tabs,
      sprintf("__device__ int LM_PT%d[%d] = { %s };", tab_n, n,
              lst(function(d) as.character(as.integer(d$type)))),
      sprintf("__device__ double LM_PA%d[%d][4] = { %s };", tab_n, n,
              lst(function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""))),
      sprintf("__device__ double LM_PC%d[%d] = { %s };", tab_n, n,
              lst(function(d) num(d$trunc))))
    tab_n
  }

  # Hyperparameters live on thread 0: s_h value, s_dh derivative of the
  # transform, s_gq prior and Jacobian gradient, s_gh likelihood gradient.
  hyp <- list()
  add_h <- function(nm, q, p, d) {
    hyp[[length(hyp) + 1L]] <<- list(nm = nm, q = as.integer(q), p = p, d = d)
  }
  # a vector prior stores the truncation constant of the whole vector
  elem_prior <- function(d, j) {
    if (!is.null(d$per_m)) return(d$per_m[[j]])
    if (!is.null(d) && j > 1L) d$trunc <- 0
    d
  }
  glob <- list(ir$global, ir$global2, ir$global3)
  has_glob <- which(!vapply(glob, is.null, NA))
  gfree <- setdiff(has_glob, plan$dpars)
  for (k in gfree) {
    nm <- glob[[k]]$name
    add_h(paste0("g", k), off(nm), par[[nm]], ir$priors[[nm]])
  }
  for (i in seq_along(smooths)) {
    p <- par[[paste0("sds_", i)]]
    for (j in seq_len(smooths[[i]]$nb)) {
      add_h(sprintf("sds%d_%d", i, j), p$q_offset + j - 1L, p, elem_prior(smooths[[i]]$sds_prior, j))
    }
  }
  for (i in seq_along(gps)) {
    g <- gps[[i]]
    p <- par[[paste0("sdgp_", g$term)]]
    add_h(sprintf("sdgp%d", i), p$q_offset + g$k - 1L, p, g$sdgp_prior)
    p <- par[[paste0("lscale_", g$term)]]
    for (e in seq_len(g$Dls)) {
      add_h(sprintf("ls%d_%d", i, e), p$q_offset + (g$k - 1L) * g$Dls + e - 1L, p, g$lscale_priors[[e]])
    }
  }
  for (t in seq_len(T)) {
    p <- par[[paste0("sd_", t)]]
    for (m in seq_len(M[t])) {
      add_h(sprintf("sd%d_%d", t, m), p$q_offset + m - 1L, p, elem_prior(ir$priors$sd[[t]], m))
    }
  }
  for (k in plan$dpars) {
    dp <- dpk(k)
    if (isTRUE(dp$has_intercept)) {
      p <- par[[paste0("Intercept_", dp$name)]]
      add_h(paste0("di", k), p$q_offset, p, dp$priors$Intercept)
    }
  }
  if (!is.null(lay$int)) add_h("int", off("Intercept"), par[["Intercept"]], ir$priors$Intercept)
  hid <- stats::setNames(seq_along(hyp) - 1L, vapply(hyp, `[[`, "", "nm"))
  H <- function(nm) sprintf("s_h[%d]", hid[[nm]])
  GH <- function(nm) sprintf("s_gh[%d]", hid[[nm]])
  hyp_code <- unlist(lapply(seq_along(hyp), function(i) {
    h <- hyp[[i]]
    c("      {",
      "        double dx = 1.0, dj = 0.0, dp = 0.0;",
      sprintf("        const double x = constrain_scalar(%d, q[%d], %s, %s, &lp0, &dx, &dj);",
              as.integer(h$p$transform), h$q, num(h$p$lb), num(h$p$ub)),
      if (!is_flat(h$d)) {
        pr_const <<- pr_const + .lm_prior_const(h$d) + h$d$trunc
        c("#ifdef BRMSCUDA_FP32",
          sprintf("        const double pa[4] = %s;", .brmscuda_fmt_args4(h$d$args)),
          sprintf("        lp0 += prior_lpdf_noconst(%d, x, pa, &dp);", as.integer(h$d$type)),
          "#else",
          sprintf("        lp0 += prior_lpdf(%d, x, LM_PA%d[0], &dp) + %s;",
                  as.integer(h$d$type), prior_tab(list(h$d)), num(h$d$trunc)),
          "#endif")
      },
      sprintf("        s_h[%d] = x; s_dh[%d] = dx; s_gq[%d] = dp * dx + dj; s_gh[%d] = 0.0;",
              i - 1L, i - 1L, i - 1L, i - 1L),
      "      }")
  }))
  Loff <- cumsum(c(0L, ifelse(corr, M * M, 0L)))
  nL <- Loff[T + 1L]
  nt <- plan$nt
  ord <- ir$ordinal
  if (nt) {
    ot <- off("Intercept")
    opt <- if (!all(vapply(ord$int_priors, is_flat, NA))) prior_tab(ord$int_priors)
    ord_code <- c(
      if (ord$is_ordered) c(
        "      { double lj = 0.0;",
        sprintf("        brmscuda::ordinal::ordered_constrain(%d, q + %d, s_thr, &lj); lp0 += lj; }", nt, ot))
      else sprintf("      for (int k = 0; k < %d; ++k) s_thr[k] = q[%d + k];", nt, ot),
      sprintf("      for (int k = 0; k < %d; ++k) {", nt),
      "        double dp = 0.0;",
      if (!is.null(opt)) sprintf("        lp0 += prior_lpdf(LM_PT%d[k], s_thr[k], LM_PA%d[k], &dp) + LM_PC%d[k];", opt, opt, opt),
      "        s_gthr[k] = dp; s_tt[k] = (float)s_thr[k];",
      "      }")
    ord_back <- c(
      sprintf("      for (int k = 0; k < %d; ++k) s_gthr[k] += get_sum(s_ct + 4 * k);", nt),
      if (ord$is_ordered) c(
        sprintf("      for (int k = 0; k < %d; ++k) grad[%d + k] = 0.0;", nt, ot),
        sprintf("      brmscuda::ordinal::ordered_backward_qgrad(%d, q + %d, s_gthr, grad + %d);", nt, ot, ot))
      else sprintf("      for (int k = 0; k < %d; ++k) grad[%d + k] = s_gthr[k];", nt, ot))
  } else ord_code <- ord_back <- NULL
  chol_code <- unlist(lapply(which(corr), function(t) {
    eta <- as.numeric(re$corr_eta[t])
    c(sprintf("      brmscuda::recor::chol_corr_constrain_K(%d, q + %d, s_L + %d, &lp0);",
              M[t], off(paste0("L_", t)), Loff[t]),
      sprintf("      lp0 += %s;", num(.brmscuda_do_lkj_constant(eta, M[t]))),
      sprintf("      for (int i = 1; i < %d; ++i) lp0 += (%d - i + %s) * log(s_L[%d + i * %d + i]);",
              M[t], M[t] - 1L, num(2 * eta - 2), Loff[t], M[t]))
  }))
  gp_off <- function(i) .lm_gp_off(ir, i, plan$gpx)
  gpx_var <- function(v, i) sprintf("s_x%s%d", v, i)
  gp_setup <- unlist(lapply(seq_along(gps), function(i) {
    g <- gps[[i]]
    if (!g$hsgp) return(sprintf(
      "      if (!gp_root_setup(%s, %s, aux_gp[%d], %s, %s, %d, %s)) s_flag = 0;",
      H(sprintf("sdgp%d", i)), H(sprintf("ls%d_1", i)), gp_off(i), num(.LM_GPX_U0),
      num(.LM_GPX_H), plan$gpx[[i]]$nodes, gpx_var("w", i)))
    sprintf(paste0("      if (!brmscuda::gp::hsgp_forward_setup_fast(%d, %d, %d, %s, %s, &%s, ",
                   "s_gpset + %d, s_gpset + %d, s_gpset + %d)) s_flag = 0;"),
            as.integer(g$cov_code), g$Dgp, g$Dls, num(.brmscuda_spd_base(g$cov_code, g$Dgp)),
            H(sprintf("sdgp%d", i)), H(sprintf("ls%d_1", i)), 3L * i - 3L, 3L * i - 2L, 3L * i - 1L)
  }))

  # ---- coefficients ----
  vec_par <- function(descs, tr, lb, ub, q0, n, dst, dxs) {
    k <- if (all(vapply(descs, is_flat, NA))) 0L else prior_tab(descs)
    if (k) pr_const <<- pr_const + sum(vapply(descs, function(d) .lm_prior_const(d) + d$trunc, 0))
    same <- length(unique(lapply(descs, function(d) list(as.integer(d$type), as.numeric(d$args))))) == 1L
    c(sprintf("    for (int j = tid; j < %d; j += nthreads) {", as.integer(n)),
      "      double dx = 1.0, dj = 0.0, dp = 0.0;",
      sprintf("      const double x = constrain_scalar(%d, q[%d + j], %s, %s, &loc_lp, &dx, &dj);",
              as.integer(tr), as.integer(q0), num(lb), num(ub)),
      if (k) c("#ifdef BRMSCUDA_FP32",
        if (same) c(sprintf("      const double pa[4] = %s;", .brmscuda_fmt_args4(descs[[1L]]$args)),
                    sprintf("      loc_lp += prior_lpdf_noconst(%d, x, pa, &dp);", as.integer(descs[[1L]]$type)))
        else sprintf("      loc_lp += prior_lpdf_noconst(LM_PT%d[j], x, LM_PA%d[j], &dp);", k, k),
        "#else",
        sprintf("      loc_lp += prior_lpdf(LM_PT%d[j], x, LM_PA%d[j], &dp) + LM_PC%d[j];", k, k, k),
        "#endif"),
      sprintf("      %s = x; grad[%d + j] = dp * dx + dj;", dst, as.integer(q0)),
      if (tr != 0L) sprintf("      %s = dx;", dxs),
      "    }")
  }
  has_bs <- !is.null(ir$smooth) && ir$smooth$Ks > 0L
  el <- c(
    if (!is.null(lay$int)) sprintf("    if (tid == 0) s_th[%d] = %s;", lay$int, H("int")),
    if (ir$Kc > 0L) vec_par(ir$priors$b$descs, par$b$transform, par$b$lb, par$b$ub, off("b"),
                            ir$Kc, sprintf("s_th[%d + j]", lay$b), "s_dxb[j]"),
    if (has_bs) vec_par(ir$smooth$priors$bs, par$bs$transform, par$bs$lb, par$bs$ub, off("bs"),
                        ir$smooth$Ks, sprintf("s_th[%d + j]", lay$bs), "s_dxbs[j]"))
  for (i in seq_along(smooths)) for (j in seq_len(smooths[[i]]$nb)) {
    el <- c(el,
      sprintf("    for (int k = tid; k < %d; k += nthreads) {", as.integer(smooths[[i]]$knots[j])),
      sprintf("      const double z = q[%d + k];", off(sprintf("zs_%d_%d", i, j))),
      sprintf("      s_th[%d + k] = %s * z;", lay$zs[[i]][[j]], H(sprintf("sds%d_%d", i, j))),
      "      loc_lp -= 0.5 * z * z + kZ;",
      "    }")
  }
  gp_ss <- function(i) lay$gp[[i]] - lay$gp[[1L]]
  for (i in seq_along(gps)) {
    g <- gps[[i]]
    if (!g$hsgp) {
      v <- function(nm) gpx_var(nm, i)
      el <- c(el,
        sprintf("    gp_root_table(aux_gp + %d, %d, %s, %s, %s, tid, nthreads);", gp_off(i) + 1L,
                plan$gpx[[i]]$tri, v("w"), v("s"), v("d")),
        sprintf("    for (int m = tid; m < %d; m += nthreads) {", g$size),
        sprintf("      const double z = q[%d + m];", off(g$z)),
        sprintf("      %s[m] = z; loc_lp -= 0.5 * z * z + kZ;", v("z")),
        "    }",
        "    LM_SYNC();",
        sprintf("    for (int m = tid; m < %d; m += nthreads) {", g$size),
        "      double f = 0.0, df = 0.0;",
        sprintf("      gp_root_row(%d, m, %s, %s, %s, &f, &df);", g$size, v("s"), v("d"), v("z")),
        sprintf("      s_th[%d + m] = %s * f; %s[m] = df;", lay$gp[[i]], H(sprintf("sdgp%d", i)), v("t")),
        sprintf("      %s[m] = f;", v("f")),
        "    }")
      next
    }
    el <- c(el,
      sprintf("    for (int m = tid; m < %d; m += nthreads) {", g$size),
      "      double ss = 0.0, r = 0.0;",
      sprintf("      const double z = q[%d + m];", off(g$z)),
      sprintf(paste0("      brmscuda::gp::hsgp_forward_elem_fast(%d, %d, %d, aux_gp + %d + m * %d, &%s, ",
                     "s_gpset[%d], s_gpset[%d], s_gpset[%d], z, &ss, &r);"),
              as.integer(g$cov_code), g$Dgp, g$Dls, gp_off(i), g$Dgp,
              H(sprintf("ls%d_1", i)), 3L * i - 3L, 3L * i - 2L, 3L * i - 1L),
      sprintf("      s_th[%d + m] = r; s_ss[%d + m] = ss;", lay$gp[[i]], gp_ss(i)),
      "      loc_lp -= 0.5 * z * z + kZ;",
      "    }")
  }
  for (t in seq_len(T)) {
    q0 <- off(paste0("z_", t))
    h0 <- hid[[sprintf("sd%d_1", t)]]
    el <- c(el,
      sprintf("    for (int e = tid; e < %d; e += nthreads) {", M[t] * J[t]),
      sprintf("      const double z = q[%d + e];", q0),
      "      loc_lp -= 0.5 * z * z + kZ;",
      sprintf("      const int m = e / %d;", J[t]),
      if (!corr[t]) sprintf("      s_th[%d + e] = s_h[%d + m] * z;", lay$re[[t]], h0)
      else c(
        sprintf("      const int l = e %% %d;", J[t]),
        "      double r = 0.0;",
        sprintf("      for (int k = 0; k <= m; ++k) r += s_L[%d + m * %d + k] * q[%d + l * %d + k];",
                Loff[t], M[t], q0, M[t]),
        sprintf("      s_th[%d + e] = s_h[%d + m] * r;", lay$re[[t]], h0)),
      "    }")
  }
  for (k in plan$dpars) {
    dp <- dpk(k)
    if (dp$Kc > 0L) {
      el <- c(el, vec_par(dp$priors$b$descs, dp$b_transform, dp$b_lb, dp$b_ub,
                          off(paste0("b_", dp$name)), dp$Kc,
                          sprintf("s_bd%d[j]", k), sprintf("s_dxd%d[j]", k)))
    }
  }

  # ---- likelihood: s_g = d ll / d theta, s_gh for the family parameters ----
  lik <- if (gram) .lm_lik_gram(P, H("g1"), GH("g1")) else
    .lm_lik_single(ir, plan, H, GH, gfree, has_glob, hid)

  # ---- chain rule back to q ----
  red <- 0L
  red_put <- red_get <- decl <- back <- character(0)
  add_red <- function(var, dst) {
    decl <<- c(decl, sprintf("    double %s = 0.0;", var))
    red_put <<- c(red_put, sprintf("    put_sum(%s, s_rh + %d);", var, 4L * red))
    red_get <<- c(red_get, sprintf("      %s += get_sum(s_rh + %d);", dst, 4L * red))
    red <<- red + 1L
  }
  dxm <- function(tr, v) if (tr != 0L) paste0(" * ", v) else ""
  put <- function(...) back <<- c(back, ...)
  if (!is.null(lay$int)) put(sprintf("    if (tid == 0) %s += s_g[%d];", GH("int"), lay$int))
  if (ir$Kc > 0L) {
    put(sprintf("    for (int j = tid; j < %d; j += nthreads) grad[%d + j] += s_g[%d + j]%s;",
                as.integer(ir$Kc), off("b"), lay$b, dxm(par$b$transform, "s_dxb[j]")))
  }
  if (has_bs) {
    put(sprintf("    for (int j = tid; j < %d; j += nthreads) grad[%d + j] += s_g[%d + j]%s;",
                as.integer(ir$smooth$Ks), off("bs"), lay$bs, dxm(par$bs$transform, "s_dxbs[j]")))
  }
  for (i in seq_along(smooths)) for (j in seq_len(smooths[[i]]$nb)) {
    nm <- sprintf("sds%d_%d", i, j)
    q0 <- off(sprintf("zs_%d_%d", i, j))
    add_red(paste0("r_", nm), GH(nm))
    put(sprintf("    for (int k = tid; k < %d; k += nthreads) {", as.integer(smooths[[i]]$knots[j])),
        sprintf("      const double z = q[%d + k], g = s_g[%d + k];", q0, lay$zs[[i]][[j]]),
        sprintf("      grad[%d + k] = g * %s - z; r_%s += g * z;", q0, H(nm), nm),
        "    }")
  }
  for (i in seq_along(gps)) {
    g <- gps[[i]]
    q0 <- off(g$z)
    Dg <- g$Dgp
    ls <- seq_len(g$Dls)
    add_red(sprintf("r_sdgp%d", i), GH(sprintf("sdgp%d", i)))
    for (e in ls) add_red(sprintf("r_ls%d_%d", i, e), GH(sprintf("ls%d_%d", i, e)))
    if (!g$hsgp) {
      v <- function(nm) gpx_var(nm, i)
      put(sprintf("    for (int m = tid; m < %d; m += nthreads) {", g$size),
          sprintf("      const double g = s_g[%d + m];", lay$gp[[i]]),
          "      double v = 0.0;",
          sprintf("      gp_root_row1(%d, m, %s, s_g + %d, &v);", g$size, v("s"), lay$gp[[i]]),
          sprintf("      grad[%d + m] = %s * v - %s[m];", q0, H(sprintf("sdgp%d", i)), v("z")),
          sprintf("      r_sdgp%d += g * %s[m]; r_ls%d_1 += g * %s[m] * %s;", i, v("f"), i, v("t"),
                  H(sprintf("sdgp%d", i))),
          "    }")
      next
    }
    cm <- c(1, 3, 5)[match(g$cov_code, c(0L, 1L, 2L), nomatch = 1L)]
    put("    {",
        sprintf("      double gl[%d] = {0.0};", g$Dls),
        sprintf("      const double isd = 1.0 / %s, il0 = 1.0 / %s;",
                H(sprintf("sdgp%d", i)), H(sprintf("ls%d_1", i))),
        sprintf("      for (int m = tid; m < %d; m += nthreads) {", g$size),
        sprintf("        const double g = s_g[%d + m];", lay$gp[[i]]),
        sprintf("        grad[%d + m] = g * s_ss[%d + m] - q[%d + m];", q0, gp_ss(i), q0),
        sprintf(paste0("        brmscuda::gp::hsgp_backward_elem_fast(%d, %d, %d, %s, %s, isd, il0, ",
                       "aux_gp + %d + m * %d, &%s, s_th[%d + m], g, &r_sdgp%d, gl);"),
                as.integer(g$cov_code), Dg, g$Dls, num(cm), num(-0.5 * (Dg + cm)),
                gp_off(i), Dg, H(sprintf("ls%d_1", i)), lay$gp[[i]], i),
        "      }",
        sprintf("      r_ls%d_%d = gl[%d];", i, ls, ls - 1L),
        "    }")
  }
  for (t in seq_len(T)) {
    q0 <- off(paste0("z_", t))
    mt <- M[t]
    ms <- seq_len(mt)
    h0 <- hid[[sprintf("sd%d_1", t)]]
    b0 <- lay$re[[t]] + (ms - 1L) * J[t]
    for (m in ms) add_red(sprintf("r_sd%d_%d", t, m), GH(sprintf("sd%d_%d", t, m)))
    put(sprintf("    for (int l = tid; l < %d; l += nthreads) {", J[t]))
    if (!corr[t]) {
      zq <- q0 + (ms - 1L) * J[t]
      put(sprintf(paste0("      { const double z = q[%d + l], g = s_g[%d + l]; ",
                         "grad[%d + l] = g * s_h[%d] - z; r_sd%d_%d += g * z; }"),
                  zq, b0, zq, h0 + ms - 1L, t, ms))
    } else {
      put(sprintf("      const double z%d = q[%d + l * %d]; double gz%d = 0.0;", ms, q0 + ms - 1L, mt, ms))
      for (m in ms) {
        ks <- seq_len(m)
        l_ix <- Loff[t] + (m - 1L) * mt + ks - 1L
        for (k in ks) add_red(sprintf("r_L%d_%d_%d", t, m, k), sprintf("s_gL[%d]", l_ix[k]))
        put(sprintf("      { const double gs = s_g[%d + l] * s_h[%d]; double r = 0.0;", b0[m], h0 + m - 1L),
            sprintf("        r += s_L[%d] * z%d; gz%d += gs * s_L[%d]; r_L%d_%d_%d += gs * z%d;",
                    l_ix, ks, ks, l_ix, t, m, ks, ks),
            sprintf("        r_sd%d_%d += s_g[%d + l] * r; }", t, m, b0[m]))
      }
      put(sprintf("      grad[%d + l * %d] = gz%d - z%d;", q0 + ms - 1L, mt, ms, ms))
    }
    put("    }")
  }
  for (k in plan$dpars) {
    dp <- dpk(k)
    if (dp$Kc > 0L) {
      put(sprintf("    for (int j = tid; j < %d; j += nthreads) grad[%d + j] += get_sum(s_cd%d + 4 * j)%s;",
                  as.integer(dp$Kc), off(paste0("b_", dp$name)), k,
                  dxm(dp$b_transform, sprintf("s_dxd%d[j]", k))))
    }
  }
  hi <- seq_along(hyp) - 1L
  hq <- vapply(hyp, function(h) h$q, 1L)
  fin <- c(
    "    put_sum(loc_lp, s_red);",
    "    LM_SYNC();",
    "    if (tid == 0) {",
    "      s_red[0] = lp0 + get_sum(s_red);",
    red_get, ord_back,
    sprintf("      grad[%d] = s_gq[%d] + s_gh[%d] * s_dh[%d];", hq, hi, hi, hi),
    unlist(lapply(which(corr), function(t) {
      q0 <- off(paste0("L_", t))
      c(sprintf("      for (int i = 0; i < %d; ++i) grad[%d + i] = 0.0;", (M[t] * (M[t] - 1L)) %/% 2L, q0),
        sprintf("      brmscuda::recor::chol_corr_backward_K(%d, q + %d, s_L + %d, s_gL + %d, %s, grad + %d);",
                M[t], q0, Loff[t], Loff[t], num(as.numeric(re$corr_eta[t])), q0))
    })),
    "    }",
    "    LM_SYNC();",
    "    const double lp = s_red[0];",
    "    LM_SYNC();",
    "    return lp;")

  sh <- function(type, nm, n) if (n > 0L) sprintf("    LM_SHARED %s %s[%d];", type, nm, as.integer(n))
  gp_aux0 <- if (gram) .LM_AUX0 + 2L * P + P * P else .LM_AUX0 + Pd + (plan$nk %||% 0L)
  n_z <- sum(M * J) + sum(vapply(smooths, function(s) sum(s$knots), 0)) +
    sum(vapply(gps, function(g) as.numeric(g$size), 0))
  h <- toupper(ex$structure_hash)
  c("// Generated by brmscuda codegen (linear engine) -- DO NOT EDIT.",
    sprintf("// structure hash: %s | %s(%s) | mode %s %s | D=%d P=%d", ex$structure_hash, fam,
            ir$family$link, plan$mode, plan$density %||% "double", as.integer(ir$D), P),
    sprintf("#ifndef BRMSCUDA_MODEL_%s_H_", h),
    sprintf("#define BRMSCUDA_MODEL_%s_H_", h),
    "#include \"brmscuda_engine.cuh\"",
    "#include \"brmscuda_dpar.cuh\"",
    "#include \"brmscuda_linear.cuh\"",
    if (any(corr)) "#include \"brmscuda_re_cor.cuh\"",
    if (length(gps)) "#include \"brmscuda_gp.cuh\"",
    if (nt) "#include \"brmscuda_ordinal.cuh\"",
    if (identical(plan$density, "double")) c(
      "#include \"brmscuda_families.cuh\"", "#include \"brmscuda_families_extra.cuh\"",
      "#include \"brmscuda_zihurdle.cuh\"", "#include \"brmscuda_links.cuh\""),
    "namespace brmscuda_model {",
    "using namespace brmscuda::engine;",
    "using namespace brmscuda::linear;",
    sprintf("constexpr int D = %d;", as.integer(ir$D)),
    "constexpr int KC = 0;",
    "constexpr int K = 0;",
    "#ifdef BRMSCUDA_FP32",
    "constexpr double kZ = 0.0;  // constants are in Model::lp_const",
    "#else",
    "constexpr double kZ = 0.91893853320467274178;  // log(2 pi) / 2",
    "#endif",
    tabs,
    "struct Model {",
    "  static constexpr int kD = D;",
    "#ifdef BRMSCUDA_FP32",
    "  __device__ static io_double lp_const(const brmscuda::engine::EngineData& data) {",
    sprintf("    return (io_double)data.aux_d[1]%s + (io_double)(%s);",
            if (gram) " + (io_double)data.aux_d[4]" else "",
            sprintf("%.17gL", pr_const - 0.5 * log(2 * pi) * n_z)),
    "  }",
    "#endif",
    "  __device__ static double logp_grad(",
    "      const brmscuda::engine::EngineData& data, const double* q,",
    "      double* grad, double* s_red_unused) {",
    "    const int tid = BRMSCUDA_M_TID;",
    "    const int nthreads = BRMSCUDA_M_NTHREADS;",
    "    (void)s_red_unused;",
    sh("double", "s_red", max(32L, 20L + 4L * length(plan$dpars))),
    unlist(lapply(c("s_h", "s_dh", "s_gq", "s_gh"), function(nm) sh("double", nm, max(length(hyp), 1L)))),
    sh("double", "s_th", P), sh("double", "s_g", P),
    if (ir$Kc > 0L && par$b$transform != 0L) sh("double", "s_dxb", ir$Kc),
    if (has_bs && par$bs$transform != 0L) sh("double", "s_dxbs", ir$smooth$Ks),
    sh("double", "s_L", nL), sh("double", "s_gL", nL),
    if (length(gps)) c(sh("double", "s_gpset", 3L * length(gps)),
                       sh("double", "s_ss", Pd - lay$gp[[1L]]), "    LM_SHARED int s_flag;"),
    unlist(lapply(seq_along(gps), function(i) if (!gps[[i]]$hsgp) c(
      sh("double", gpx_var("w", i), 2L * .LM_GPX_P + 1L),
      sh("double", gpx_var("s", i), plan$gpx[[i]]$tri), sh("double", gpx_var("d", i), plan$gpx[[i]]$tri),
      unlist(lapply(c("z", "t", "f"), function(nm) sh("double", gpx_var(nm, i), gps[[i]]$size)))))),
    sh("double", "s_rh", 4L * red),
    sh("double", "s_thr", nt), sh("double", "s_gthr", nt), sh("double", "s_ct", 4L * nt),
    sh("float", "s_tt", nt),
    if (!gram) c(
      sh("float", "s_tf", P), sh("float", "s_de", plan$tile),
      sh("double", "s_cs", 4L * (Pd - !is.null(lay$int))),
      unlist(lapply(plan$dpars, function(k) c(
        sh("float", sprintf("s_dd%d", k), plan$tile),
        sh("double", sprintf("s_bd%d", k), dpk(k)$Kc),
        sh("double", sprintf("s_cd%d", k), 4L * dpk(k)$Kc),
        if (dpk(k)$b_transform != 0L) sh("double", sprintf("s_dxd%d", k), dpk(k)$Kc))))),
    "    double lp0 = 0.0, loc_lp = 0.0;",
    if (length(gps)) sprintf("    const double* aux_gp = data.aux_d + %d;", as.integer(gp_aux0)),
    "    // ---- hyperparameters (thread 0)",
    "    if (tid == 0) {",
    hyp_code, ord_code, chol_code,
    if (length(gps)) c("      s_flag = 1;", gp_setup),
    if (nL > 0L) sprintf("      for (int i = 0; i < %d; ++i) s_gL[i] = 0.0;", nL),
    "    }",
    "    LM_SYNC();",
    if (length(gps)) c(
      "    if (s_flag == 0) {",
      "      if (tid == 0) for (int i = 0; i < D; ++i) grad[i] = 0.0;",
      "      LM_SYNC();",
      "      return -kInf;",
      "    }"),
    "    // ---- coefficients and their priors",
    el,
    "    LM_SYNC();",
    "    // ---- likelihood",
    lik,
    "    // ---- chain rule",
    decl, back, red_put, fin,
    "  }",
    "};",
    "}  // namespace brmscuda_model",
    "#endif")
}

.lm_lik_gram <- function(P, sigma, g_sigma) c(
  "    // sum of squares and its gradient from A'A, relative to a reference fit",
  sprintf("    const double* th0 = data.aux_d + %d;", .LM_AUX0),
  sprintf("    const double* g0 = th0 + %d;", P),
  sprintf("    const double* G = g0 + %d;", P),
  "    double loc_ssr = 0.0;",
  sprintf("    for (int m = tid; m < %d; m += nthreads) {", P),
  sprintf("      const double* row = G + (size_t)m * %d;", P),
  "      double v = 0.0;",
  sprintf("      for (int k = 0; k < %d; ++k) v += row[k] * (s_th[k] - th0[k]);", P),
  "      s_g[m] = g0[m] - v;",
  "      loc_ssr += (s_th[m] - th0[m]) * (v - 2.0 * g0[m]);",
  "    }",
  "    put_sum(loc_ssr, s_red);",
  "    LM_SYNC();",
  sprintf("    const double sig = %s;", sigma),
  "    const double is2 = (sig > 0.0 && sig < kInf) ? 1.0 / (sig * sig) : 0.0;",
  "#ifdef BRMSCUDA_FP32",
  "    // relative to sigma at its optimum for the reference fit: aux_d[3] = log(s0)",
  "    if (tid == 0) {",
  "      if (is2 > 0.0) {",
  "        const double u = log(sig) - data.aux_d[3], e = expm1(-2.0 * u);",
  "        const double dq = get_sum(s_red) * is2;",
  "        lp0 -= data.aux_d[0] * (u + 0.5 * e) + 0.5 * dq;",
  sprintf("        %s = (data.aux_d[0] * e + dq) / sig;", g_sigma),
  "      } else lp0 = -kInf;",
  "    }",
  "#else",
  "    if (tid == 0) {",
  "      const double ssr = data.aux_d[2] + get_sum(s_red);",
  "      if (is2 > 0.0) {",
  "        lp0 += data.aux_d[1] - data.aux_d[0] * log(sig) - 0.5 * ssr * is2;",
  sprintf("        %s = (ssr * is2 - data.aux_d[0]) / sig;", g_sigma),
  "      } else lp0 = -kInf;",
  "    }",
  "#endif",
  sprintf("    for (int m = tid; m < %d; m += nthreads) s_g[m] *= is2;", P),
  "    LM_SYNC();")

.lm_lik_single <- function(ir, plan, H, GH, gfree, has_glob, hid) {
  lay <- plan$layout
  fam <- ir$family$name
  Pd <- lay$P_dense
  rd <- .lm_re_dims(ir)
  T <- rd$T
  M <- rd$M
  J <- rd$J
  dps <- plan$dpars
  dpk <- function(k) .lm_dpar(ir, k)
  fl <- plan$density == "float"
  pos <- 0L
  nxt <- function(n = 1L) {
    o <- pos
    pos <<- pos + as.integer(n)
    o
  }
  o_y <- nxt()
  o_y2 <- if (plan$has_y2) nxt()
  o_o <- if (plan$has_o) nxt()
  o_w <- if (plan$has_w) nxt()
  o_t <- if (plan$has_tr) nxt()
  o_c <- if (plan$has_c) nxt()
  c0 <- as.integer(!is.null(lay$int))
  n_col <- Pd - c0
  # runs of consecutive coefficients whose columns are stored in full
  full <- .lm_full_cols(lay, plan$tens)
  o_A <- nxt(length(full))
  runs <- lapply(split(seq_along(full), cumsum(c(1L, diff(full) != 1L))[seq_along(full)]), function(i)
    list(col = o_A + i[1L] - 1L, th = full[i[1L]], n = length(i)))
  tens <- lapply(plan$tens, function(b) c(b, col = nxt(b$K1 + b$K2)))
  o_D <- list()
  for (k in dps) o_D[[k]] <- nxt(dpk(k)$Kc + .lm_dpar_offset(ir, k))
  o_J <- o_P <- o_Z <- integer(T)
  for (t in seq_len(T)) {
    o_J[t] <- nxt()
    if (t > 1L) o_P[t] <- nxt()
    o_Z[t] <- nxt(M[t])
  }
  stopifnot(pos == plan$n_oi)
  ai <- cumsum(c(0L, J + 1L))
  fcol <- function(o) sprintf("F[(size_t)%d * N + n]", o)
  gv <- function(k) paste0("x_g", ifelse(k > 1L, k, ""))
  dgv <- function(k) paste0("dg", ifelse(k > 1L, k, ""))
  gt <- if (fl) "float" else "double"
  G1 <- if (1L %in% gfree) H("g1")
  W <- "data.aux_d[0]"

  # terms that depend on the family parameter only
  glob_code <- if (fl) switch(fam,
    # lgamma terms in their Stirling form, see stirling_restf()
    student = c(
      sprintf("      { const double s = %s, v = %s, h = 0.5 * v, l = log1p(1.0 / v);", H("g1"), H("g2")),
      "        double d0, d1;",
      "        const double r0 = stirling_rest(h, &d0), r1 = stirling_rest(h + 0.5, &d1);",
      sprintf("        lp0 += %s * ((h * l - 0.5) + (r1 - r0) - 0.91893853320467274178 - log(s));", W),
      sprintf("        %s = -%s / s;", GH("g1"), W),
      sprintf("        %s = %s * 0.5 * ((l - 1.0 / (v + 1.0)) + (d1 - d0)); }", GH("g2"), W)),
    gamma = c(
      sprintf("      { const double a = %s;", G1),
      "        double d;",
      "        const double r = stirling_rest(a, &d);",
      sprintf("        lp0 += %s * (0.5 * log(a) - 0.91893853320467274178 - r);", W),
      sprintf("        %s = %s * (0.5 / a - d); }", GH("g1"), W)),
    exponential = if (!plan$has_c) sprintf("      lp0 -= %s;", W),
    weibull = sprintf("      lp0 += %s * log(%s); %s = %s / %s;", W, G1, GH("g1"), W, G1),
    beta = c(
      sprintf("      { const double p = %s;", G1),
      "        double d;",
      "        const double r = stirling_rest(p, &d);",
      sprintf("        lp0 += %s * (0.5 * log(p) - 0.91893853320467274178 + r);", W),
      sprintf("        %s = %s * (0.5 / p + d); }", GH("g1"), W)))
  nt <- plan$nt
  if (fl && fam == "cumulative" && nt > 1L) {
    # log(1 - exp(-(t[k] - t[k - 1]))) for the observations between two thresholds
    glob_code <- c(
      sprintf("      { const double* cnt = data.aux_d + %d;", .LM_AUX0 + Pd),
      sprintf("        for (int k = 1; k < %d; ++k) if (cnt[k] > 0.0) {", nt),
      "          const double dt = s_thr[k] - s_thr[k - 1];",
      "          const double dl = cnt[k] / expm1(dt);",
      "          lp0 += cnt[k] * log(-expm1(-dt));",
      "          s_gthr[k] += dl; s_gthr[k - 1] -= dl;",
      "        } }")
  }
  if (!is.null(ir$categorical)) has_glob <- dps
  call <- if (plan$has_c) switch(fam,
    gaussian = , lognormal = "gaussian_cens_ll(cc, y, eta, x_g, &deta, &dg)",
    exponential = "weibull_cens_ll(cc, y, eta, 1.0f, 0.0f, 0.0f, &deta, &dum)",
    weibull = "weibull_cens_ll(cc, y, eta, x_g, c_lgk, c_dlgk, &deta, &dg)"
  ) else if (fl) switch(fam,
    gaussian = "gaussian_ll(y, eta, x_g, &deta, &dg)",
    student = "student_ll(y, eta, c_is, x_g2, &deta, &dg, &dg2)",
    bernoulli = "bernoulli_ll(y, eta, &deta)",
    binomial = "binomial_ll(y, tr, y2, eta, &deta)",
    poisson = "poisson_ll(y, y2, eta, &deta)",
    negbinomial = "negbinomial_ll(y, y2, eta, x_g, c_r, c_dr, &deta, &dg)",
    geometric = "negbinomial_ll(y, y2, eta, 1.0f, c_r, c_dr, &deta, &dum)",
    gamma = "gamma_ll(y, eta, x_g, &deta, &dg)",
    exponential = "gamma_ll(y, eta, 1.0f, &deta, &dum)",
    weibull = "weibull_ll(y, eta, x_g, c_lgk, c_dlgk, &deta, &dg)",
    beta = "beta_ll(y, y2, eta, x_g, &deta, &dg)")
  pre <- if (fl) switch(fam,
    student = sprintf("    const float c_is = (float)(1.0 / %s);", G1),
    negbinomial = , geometric = sprintf("    float c_dr; const float c_r = stirling_restf(%s, &c_dr);",
                                        if (is.null(G1)) "1.0f" else paste0("(float)", G1)),
    weibull = c(
      sprintf("    const double k_w = %s;", G1),
      "    const float c_lgk = (float)eng_lgamma(1.0 + 1.0 / k_w);",
      "    const float c_dlgk = (float)(-eng_digamma(1.0 + 1.0 / k_w) / (k_w * k_w));"))
  ow <- if (plan$has_w) fcol(o_w) else "1.0f"
  body <- if (nt && fl) {
    fn <- switch(fam, cumulative = sprintf("cumulative_ll(yi, eta_f, %d, s_tt, ", nt),
                 acat = sprintf("acat_ll<%d>(yi, eta_f, s_tt, ", nt),
                 sprintf("sratio_ll(yi, eta_f, %d, s_tt, ", nt))
    c("      const int yi = (int)y;",
      sprintf("      ll = %s%s, loc_t, &deta);", fn, ow))
  } else if (nt) c(
    sprintf("      { double dt[%d];", nt),
    sprintf("        ll = brmscuda::ordinal::%s_lpmf(%d, (int)y, (double)eta_f, %d, s_thr, &deta, dt);",
            fam, as.integer(ir$ordinal$link_code), nt),
    sprintf("        for (int k = 0; k < %d; ++k) loc_t[k] += (float)dt[k] * %s; }", nt, ow)
  ) else if (!is.null(ir$categorical)) c(
    sprintf("      { const float ec[%d] = { %s }; float dc[%d];", length(dps), paste(gv(dps), collapse = ", "), length(dps)),
    sprintf("        ll = categorical_ll<%d>((int)y, ec, dc);", length(dps)),
    sprintf("        %s = dc[%d];", dgv(dps), seq_along(dps) - 1L),
    "      }"
  ) else if (fl) c(
    if (plan$has_c) sprintf("      const int cc = data.obs_i[(size_t)%d * N + n];", o_c),
    "      const float eta = eta_f;",
    "      float dum = 0.0f; (void)dum;",
    sprintf("      ll = %s;", call)
  ) else {
    tx <- .brmscuda_lik_lines(ir)
    tx <- gsub("(double)data.trials[n]", "tr", tx, fixed = TRUE)
    tx <- gsub("data.Y[n]", "yd", tx, fixed = TRUE)
    c("      {",
      sprintf("        const double yd = %s;", if (.lm_is_location(ir)) "(double)y" else "data.Y[n]"),
      "        const double eta = (double)eta_f;",
      paste0("  ", tx),
      "      }")
  }
  # families whose density takes the logit itself
  raw_logit <- function(k) identical(dpk(k)$link, "logit") &&
    fam %in% .BRMSCUDA_RAW_LOGIT_DPAR[[min(k, 3L)]]
  slot_g <- 8L + 4L * (seq_along(gfree) - 1L)
  slot_d <- 20L + 4L * (seq_along(dps) - 1L)
  di <- vapply(dps, function(k) isTRUE(dpk(k)$has_intercept), NA)

  # group-level coefficients of term t that belong to predictor k
  tg <- lapply(seq_len(T), .lm_re_target, ir = ir)
  re_add <- function(t, k, to) {
    m <- which(tg[[t]] == k) - 1L
    sprintf("      %s += F[(size_t)%d * N + n] * s_tf[%d + l%d];", rep(to, length(m)), o_Z[t] + m,
            lay$re[[t]] + m * J[t], t)
  }

  c("    const float* F = reinterpret_cast<const float*>(data.obs_i);",
    "    const int N = data.N;",
    "    // coefficients relative to the reference point, in single precision",
    if (Pd > 0L) sprintf("    for (int m = tid; m < %d; m += nthreads) s_tf[m] = (float)(s_th[m] - data.aux_d[%d + m]);", Pd, .LM_AUX0),
    if (lay$P > Pd) sprintf("    for (int m = %d + tid; m < %d; m += nthreads) s_tf[m] = (float)s_th[m];", Pd, lay$P),
    "    if (tid == 0) {",
    "#ifndef BRMSCUDA_FP32",
    "      lp0 += data.aux_d[1];",
    "#endif",
    glob_code,
    "    }",
    "    LM_SYNC();",
    sprintf("    const %s x_gc%d = (%s)%s;", gt, gfree, gt, vapply(paste0("g", gfree)[seq_along(gfree)], H, "")),
    pre,
    "    float loc_ll = 0.0f, loc_int = 0.0f;",
    if (nt) sprintf("    float loc_t[%d]; for (int k = 0; k < %d; ++k) loc_t[k] = 0.0f;", nt, nt),
    sprintf("    float loc_g%d = 0.0f;", gfree),
    sprintf("    float loc_di%d = 0.0f;", dps),
    "    for (int n = tid; n < N; n += nthreads) {",
    sprintf("      float eta_f = %s;", if (c0) sprintf("s_tf[%d]", lay$int) else "0.0f"),
    unlist(lapply(runs, function(r) sprintf(
      "      for (int j = 0; j < %d; ++j) eta_f += F[(size_t)(%d + j) * N + n] * s_tf[%d + j];", r$n, r$col, r$th))),
    unlist(lapply(tens, function(b) c(
      sprintf("      { float u[%d];", b$K1),
      "        #pragma unroll",
      sprintf("        for (int i = 0; i < %d; ++i) u[i] = F[(size_t)(%d + i) * N + n];", b$K1, b$col),
      sprintf("        for (int j = 0; j < %d; ++j) {", b$K2),
      sprintf("          const float* t = s_tf + %d + j * %d;", b$o, b$K1),
      "          float a = 0.0f;",
      "          #pragma unroll",
      sprintf("          for (int i = 0; i < %d; ++i) a += u[i] * t[i];", b$K1),
      sprintf("          eta_f += F[(size_t)(%d + j) * N + n] * a;", b$col + b$K1),
      "        } }")), use.names = FALSE),
    if (plan$has_o) sprintf("      eta_f += %s;", fcol(o_o)),
    unlist(lapply(seq_len(T), function(t) {
      l <- sprintf("      const int l%d = data.obs_i[(size_t)%d * N + n];", t, o_J[t])
      if (all(tg[[t]] == 0L)) return(c(l,
        sprintf("      for (int m = 0; m < %d; ++m) eta_f += F[(size_t)(%d + m) * N + n] * s_tf[%d + m * %d + l%d];",
                M[t], o_Z[t], lay$re[[t]], J[t], t)))
      c(l, re_add(t, 0L, "eta_f"))
    })),
    sprintf("      const float y = %s; (void)y;", fcol(o_y)),
    if (plan$has_y2) sprintf("      const float y2 = %s;", fcol(o_y2)),
    if (plan$has_tr) sprintf("      const %s tr = (%s)%s;", gt, gt, fcol(o_t)),
    unlist(lapply(seq_along(dps), function(i) {
      k <- dps[i]
      dp <- dpk(k)
      c(sprintf("      float ed%d = %s;", k, if (di[i]) sprintf("(float)%s", H(paste0("di", k))) else "0.0f"),
        if (dp$Kc > 0L) sprintf("      for (int j = 0; j < %d; ++j) ed%d += F[(size_t)(%d + j) * N + n] * (float)s_bd%d[j];",
                                as.integer(dp$Kc), k, o_D[[k]], k),
        if (.lm_dpar_offset(ir, k)) sprintf("      ed%d += %s;", k, fcol(o_D[[k]] + as.integer(dp$Kc))),
        unlist(lapply(seq_len(T), re_add, k = k, to = paste0("ed", k))),
        if (fl) sprintf("      float dl%d = 1.0f; const float %s = dpar_linkf(%d, ed%d, &dl%d);",
                        k, gv(k), as.integer(dp$link_code), k, k)
        else if (raw_logit(k)) sprintf("      const double dl%d = 1.0; const double %s = (double)ed%d;", k, gv(k), k)
        else sprintf("      double dl%d = 1.0; const double %s = brmscuda::dpar::dpar_inv_link(%d, (double)ed%d, &dl%d);",
                     k, gv(k), as.integer(dp$link_code), k, k))
    })),
    sprintf("      const %s %s = x_gc%d;", gt, gv(gfree), gfree),
    sprintf("      %s ll = 0, deta = 0;", gt),
    sprintf("      %s %s = 0;", gt, dgv(has_glob)),
    body,
    if (plan$has_w) c(
      sprintf("      { const float w = %s; ll *= w; deta *= w;", fcol(o_w)),
      sprintf("        %s *= w;", dgv(has_glob)),
      "      }"),
    "      loc_ll += (float)ll; loc_int += (float)deta; s_de[n] = (float)deta;",
    sprintf("      loc_g%d += (float)%s;", gfree, dgv(gfree)),
    sprintf("      { const float v = (float)(%s * dl%d); loc_di%d += v; s_dd%d[n] = v; }", dgv(dps), dps, dps, dps),
    "    }",
    "    put_sum(loc_ll, s_red);",
    "    put_sum(loc_int, s_red + 4);",
    sprintf("    put_sum(loc_g%d, s_red + %d);", gfree, slot_g),
    sprintf("    put_sum(loc_di%d, s_red + %d);", dps, slot_d),
    if (nt) sprintf("    for (int k = 0; k < %d; ++k) put_sum(loc_t[k], s_ct + 4 * k);", nt),
    "    LM_SYNC();",
    "    if (tid == 0) {",
    "      lp0 += get_sum(s_red);",
    if (c0) sprintf("      s_g[%d] = get_sum(s_red + 4);", lay$int),
    sprintf("      %s += get_sum(s_red + %d);", vapply(paste0("g", gfree)[seq_along(gfree)], GH, ""), slot_g),
    sprintf("      %s += get_sum(s_red + %d);", vapply(paste0("di", dps[di])[seq_along(dps[di])], GH, ""), slot_d[di]),
    "    }",
    unlist(lapply(runs, function(r) c(
      sprintf("    for (int j = 0; j < %d; ++j) {", r$n),
      sprintf("      const float* col = F + (size_t)(%d + j) * N;", r$col),
      "      float a = 0.0f;",
      "      for (int n = tid; n < N; n += nthreads) a += col[n] * s_de[n];",
      if (r$th == c0) "      put_sum(a, s_cs + 4 * j);" else
        sprintf("      put_sum(a, s_cs + 4 * (%d + j));", r$th - c0),
      "    }"))),
    unlist(lapply(tens, function(b) c(
      sprintf("    for (int j = 0; j < %d; ++j) {", b$K2),
      sprintf("      const float* v = F + (size_t)(%d + j) * N;", b$col + b$K1),
      sprintf("      float a[%d];", b$K1),
      "      #pragma unroll",
      sprintf("      for (int i = 0; i < %d; ++i) a[i] = 0.0f;", b$K1),
      "      for (int n = tid; n < N; n += nthreads) {",
      "        const float d = v[n] * s_de[n];",
      "        #pragma unroll",
      sprintf("        for (int i = 0; i < %d; ++i) a[i] += F[(size_t)(%d + i) * N + n] * d;", b$K1, b$col),
      "      }",
      "      #pragma unroll",
      sprintf("      for (int i = 0; i < %d; ++i) put_sum(a[i], s_cs + 4 * (%d + j * %d + i));", b$K1, b$o - c0, b$K1),
      "    }")), use.names = FALSE),
    unlist(lapply(dps, function(k) if (dpk(k)$Kc > 0L) c(
      sprintf("    for (int j = 0; j < %d; ++j) {", as.integer(dpk(k)$Kc)),
      sprintf("      const float* col = F + (size_t)(%d + j) * N;", o_D[[k]]),
      "      float a = 0.0f;",
      sprintf("      for (int n = tid; n < N; n += nthreads) a += col[n] * s_dd%d[n];", k),
      sprintf("      put_sum(a, s_cd%d + 4 * j);", k),
      "    }"))),
    unlist(lapply(seq_len(T), function(t) c(
      sprintf("    for (int e = tid; e < %d; e += nthreads) {", M[t] * J[t]),
      sprintf("      const int m = e / %d, l = e %% %d;", J[t], J[t]),
      sprintf("      const int i1 = data.aux_i[%d + l + 1];", ai[t]),
      sprintf("      const float* zc = F + (size_t)(%d + m) * N;", o_Z[t]),
      if (any(tg[[t]] > 0L)) {
        v <- ifelse(tg[[t]] == 0L, "s_de", paste0("s_dd", tg[[t]]))
        sprintf("      const float* dv = %s;",
                Reduce(function(rest, m) sprintf("m == %d ? %s : %s", m - 1L, v[m], rest),
                       rev(seq_len(M[t] - 1L)), v[M[t]]))
      },
      "      float a = 0.0f;",
      sprintf("      for (int i = data.aux_i[%d + l]; i < i1; ++i) {", ai[t]),
      if (t > 1L) sprintf("        const int n = data.obs_i[(size_t)%d * N + i];", o_P[t])
      else "        const int n = i;",
      if (any(tg[[t]] > 0L)) "        a += zc[n] * dv[n];" else "        a += zc[n] * s_de[n];",
      "      }",
      sprintf("      s_g[%d + e] = (double)a;", lay$re[[t]]),
      "    }"))),
    "    LM_SYNC();",
    if (n_col > 0L) sprintf("    for (int j = tid; j < %d; j += nthreads) s_g[%d + j] = get_sum(s_cs + 4 * j);", n_col, c0),
    "    LM_SYNC();")
}

# Threads per chain. A chain does little per step, and further warps mostly add
# waiting, so one warp per chain gives the best throughput for small models.
# Larger ones (D > 64 or N > 1024 per-observation work) gain from four.
.lm_threads <- function(ir) {
  e <- Sys.getenv("BRMSCUDA_THREADS")
  if (nzchar(e)) {
    if (!e %in% c("32", "64", "128")) stop("BRMSCUDA_THREADS must be 32, 64 or 128, not '", e, "'", call. = FALSE)
    return(as.integer(e))
  }
  n <- ir$linear$threads %||% 128L
  # one warp per chain: 32 threads, or a 64-lane wave on AMD
  if (n == 32L && .brmscuda_backend() == "hip") 64L else n
}

# Does the GPU build of this model run in single precision throughout?
.lm_fp32 <- function(ir) {
  isTRUE(ir$linear$fp32)
}

# Single precision resolves a coefficient to about 6e-8 of its size. That is
# enough while this is below 1/1000 of a posterior standard deviation, so
# |estimate| / sd may be up to 1.6e4. Beyond that (say a mean of 1e6 with a
# residual sd of 1) the model is built in double precision.
.lm_fp32_ok <- function(ratio) {
  !length(ratio) || (!anyNA(ratio) && max(ratio) < 1.6e4)
}

# Single precision version of C++ source text. io_double is left alone.
.brmscuda_fp32_text <- function(x) {
  x <- gsub("\\bdouble\\b", "float", x, perl = TRUE)
  x <- gsub("1e-300", "1e-30", x, fixed = TRUE)
  x <- gsub("typedef float io_double", "typedef double io_double", x, fixed = TRUE)
  gsub("(?<![\\w.])((?:\\d+\\.\\d*(?:[eE][-+]?\\d+)?)|(?:\\d+[eE][-+]?\\d+))(?![\\w.])", "\\1f", x, perl = TRUE)
}

.brmscuda_fp32_dir <- function(dir) {
  for (f in list.files(dir, pattern = "[.]cuh$", full.names = TRUE)) {
    writeLines(.brmscuda_fp32_text(readLines(f, warn = FALSE)), f)
  }
}

# Normalising constant of a prior, which prior_lpdf_noconst() leaves out.
.lm_prior_const <- function(d) {
  a <- as.numeric(d$args)
  switch(as.character(as.integer(d$type)),
    "1" = -log(a[2L]) - 0.5 * log(2 * pi),
    "2" = lgamma((a[1L] + 1) / 2) - lgamma(a[1L] / 2) - 0.5 * log(a[1L] * pi) - log(a[3L]),
    "3" = -log(a[2L]) - log(pi),
    "4" = -log(2 * a[2L]),
    "5" = log(a[1L]),
    "6" = , "8" = a[1L] * log(a[2L]) - lgamma(a[1L]),
    "9" = -log(a[2L]) - 0.5 * log(2 * pi),
    "10" = lgamma(a[1L] + a[2L]) - lgamma(a[1L]) - lgamma(a[2L]),
    "11" = -log(a[2L]),
    0)
}
