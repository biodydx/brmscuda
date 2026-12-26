# The mapped engine: batches of common Bernoulli-logit models --------------------
#
# Models whose predictor is a sum of population-level effects and penalised smooths,
# or one two-dimensional Hilbert-space GP (any kernel), are sampled in coordinates in which their
# posterior is close to N(0, I). The change of variables comes from a Laplace fit of
# each dataset on the CPU. It is exact, so the posterior is that of the general
# engine, which fits all other models, but NUTS needs a fraction of the steps.
#
# This file decides which models are eligible, writes their source code, packs the
# datasets and calls the library (inst/cuda/engine/brmscuda_map_*), which runs in
# this R process. The draws stay on the GPU until the result is garbage collected.

# ---- eligible models -----------------------------------------------------------

# Fields of the IR this engine knows; any other belongs to a feature it lacks.
.MAP_FIELDS <- c("ir_version", "brms_version", "supported", "family", "params", "D", "K", "Kc",
                 "has_intercept", "coef_names", "colnames_X", "priors", "likelihood", "smooth",
                 "gp", "data", "structure_hash")

# What the generated code needs to know about a model, or NULL if this engine cannot
# fit it. The kinds are "dense" (any columns), "tensor" (one t2() of two covariates,
# whose rows are products), "gp" (squared exponential kernel with one length-scale) and
# "hsgp" (GP with another kernel or a length-scale per covariate).
.map_plan <- function(ir) {
  lk <- ir$likelihood
  if (!all(names(ir)[!vapply(ir, is.null, NA)] %in% .MAP_FIELDS) ||
      !all(names(ir$priors) %in% c("Intercept", "b")) || !isTRUE(ir$has_intercept) ||
      !identical(ir$family$name, "bernoulli") || !identical(ir$family$link, "logit") ||
      isTRUE(lk$has_trials) || isTRUE(lk$has_offsets) || isTRUE(lk$has_weights)) return(NULL)
  par <- stats::setNames(ir$params, vapply(ir$params, `[[`, "", "name"))
  is_log <- vapply(par, function(p) p$transform == 1L && p$lb == 0 && p$ub == Inf, NA)
  is_plain <- vapply(par, function(p) p$transform == 0L, NA)
  if (!all(ifelse(grepl("^(sds|sdgp|lscale)_", names(par)), is_log, is_plain))) return(NULL)
  off <- function(n) as.integer(par[[n]]$q_offset)
  ok <- function(d, types) is.null(d$per_m) && isTRUE(as.integer(d$type) %in% types)

  sm <- ir$smooth
  Ks <- as.integer(sm$Ks %||% 0L)
  Kc <- as.integer(ir$Kc)
  fixed <- unname(c(list(ir$priors$Intercept), if (Kc) ir$priors$b$descs, if (Ks) sm$priors$bs))
  out_fixed <- c(off("Intercept"), if (Kc) off("b") + seq_len(Kc) - 1L, if (Ks) off("bs") + seq_len(Ks) - 1L)
  if (length(fixed) != length(out_fixed) || !all(vapply(fixed, ok, NA, c(0:4, 11L)))) return(NULL)
  const <- function(priors, z) {
    sum(vapply(priors, function(d) .lm_prior_const(d) + d$trunc, 0)) - 0.5 * log(2 * pi) * z
  }
  plan <- list(D = as.integer(ir$D), fixed = fixed, out_fixed = out_fixed, P = length(fixed))

  if (!is.null(ir$gp)) {
    g <- ir$gp$terms[[1L]]
    pr <- c(g$sdgp_priors[1L], g$lscale_priors)
    if (!is.null(sm) || Kc || ir$gp$G != 1L || g$Kgp != 1L || g$Dgp != 2L || !g$Dls %in% 1:2 || length(pr) != 1L + g$Dls ||
        !isTRUE(g$is_hsgp) || !g$cov_code %in% 0:3 || !all(vapply(pr, ok, NA, c(1:6, 8L, 9L, 11L)))) return(NULL)
    fr <- lapply(1:2, function(j) unique(g$subs[[1L]]$slambda[, j]))
    k <- length(fr[[1L]])
    if (length(fr[[2L]]) != k || k * k != g$NBgp || k < 3L || k > 64L) return(NULL)
    simple <- g$cov_code == 0L && g$Dls == 1L
    nu2 <- c(0L, 3L, 5L, 1L)[g$cov_code + 1L]
    plan <- c(plan, list(
      kind = if (simple) "gp" else "hsgp", K = k, scales = pr, const = const(c(fixed, pr), k * k),
      out = c(OUT_B = out_fixed, OUT_SD = off("sdgp_1"), OUT_LS = off("lscale_1"), OUT_Z = off("zgp_1"))))
    nodes <- function(range, step) as.integer(ceiling(diff(range) / step - 1e-6)) + 1L
    if (simple) {
      basis <- .map_gp_basis(fr)
      if (is.null(basis)) return(NULL)
      plan <- c(plan, basis)
      plan$range <- .map_log_range(pr[[2L]], fr)
      plan$nodes <- nodes(plan$range, 0.0625)
      return(plan)
    }
    # the tables have one dimension per length-scale: two get a coarser grid
    plan$LS <- as.integer(g$Dls)
    plan$nu2 <- nu2
    plan$log_c0 <- 0.5 * log(.brmscuda_spd_base(g$cov_code, 2L))
    plan$range <- if (plan$LS == 1L) list(.map_log_range(pr[[2L]], fr)) else Map(.map_log_range, pr[-1L], fr, 1e-7)
    plan$nodes <- pmax(8L, vapply(plan$range, nodes, 1L, if (plan$LS == 1L) 0.125 else 0.3))
    # one block of products if it fits, or else four smaller ones
    basis <- .map_gp_products(fr, nu2)
    if (!is.null(basis)) {
      one <- c(plan, basis)
      if (.map_output_bytes(one) <= .map_max_bytes() && .map_block_bytes(one, 1L) <= .map_max_bytes()) return(one)
    }
    for (tol in c(1e-3, 3e-3)) {
      basis <- .map_gp_split(fr, nu2, tol)
      if (is.null(basis)) next
      four <- c(plan, basis)
      aux <- 4L * .map_aux_floats(four)   # the only part whose size is known at the launch
      if (.map_output_bytes(four) <= .map_total_bytes() && .map_block_bytes(four, 1L) <= .map_total_bytes() &&
          .map_block_bytes(four, 1L) - aux <= .map_max_bytes() && .map_table_bytes(four) <= 32e6) return(four)
    }
    return(NULL)
  }

  # one scale per penalised block
  scales <- unlist(lapply(seq_along(sm$terms), function(i) {
    ti <- sm$terms[[i]]
    lapply(seq_len(ti$nb), function(j) {
      d <- ti$sds_prior
      if (j > 1L) d$trunc <- 0   # the constant of the whole vector
      list(prior = d, size = as.integer(ti$knots[j]), at = off(sprintf("zs_%d_%d", i, j)),
           out = off(paste0("sds_", i)) + j - 1L)
    })
  }), recursive = FALSE)
  size <- vapply(scales, `[[`, 1L, "size")
  priors <- lapply(scales, `[[`, "prior")
  M <- sum(size)
  if (!all(vapply(priors, ok, NA, c(1:6, 8L, 9L, 11L))) || length(size) > 8L || plan$P > 16L) return(NULL)
  plan <- c(plan, list(
    M = M, Q = length(size), size = size, scales = priors, const = const(c(fixed, priors), M),
    out_scale = vapply(scales, `[[`, 1L, "out"),
    out_smooth = unlist(lapply(scales, function(s) s$at + seq_len(s$size) - 1L))))

  if (length(sm$terms) == 1L && !Kc && Ks == 3L && length(size) == 3L && !any(size[2:3] %% 2L)) {
    R1 <- size[2L] %/% 2L
    R2 <- size[3L] %/% 2L
    J <- .map_tiles(R1 + 2L, R2 + 2L)
    if (size[1L] == R1 * R2 && R1 >= 2L && R2 >= 2L && !is.null(J) &&
        !is.null(.lm_factor(sm$terms[[1L]]$Zs[[1L]], R1))) {
      return(c(plan, list(kind = "tensor", K1 = R1 + 2L, K2 = R2 + 2L, J = J)))
    }
  }
  if (M + plan$P < 2L || M + plan$P > 65L) return(NULL)
  c(plan, list(kind = "dense"))
}

# Lanes of a warp (BRMSCUDA_WARP of the source files).
.map_warp <- function() if (.brmscuda_backend() == "hip") 64L else 32L

# Tiles J of the K2 columns that share the work of a warp, by an estimate of the
# instructions; more than 40 values per thread do not fit into its registers.
.map_tiles <- function(K1, K2, divides = FALSE) {
  J <- c(1L, 2L, 4L, 8L, 16L)
  if (divides) J <- J[K2 %% J == 0L]
  per <- (K2 + J - 1L) %/% J
  J <- J[K1 * per <= 64L]
  if (!length(J)) return(NULL)
  per <- (K2 + J - 1L) %/% J
  J[which.min(J * per * ifelse(K1 * per > 40L, 1.3, 1))]
}

# The reduced basis of a GP: R orthonormal columns stand for the sines of a covariate,
# and count[j] says how many columns of the first covariate have a sampled product with
# column j of the second. The products left out have up to 0.3% of the amplitude of the
# GP. This is for a length-scale of 0.1 and covariates that fill the whole range they
# can have after scaling, 1; it is less for longer ones. NULL if it takes too many.
.map_gp_basis <- function(freq, tol = 3e-3) {
  x <- seq(-0.5, 0.5, length.out = 101L)
  d2 <- lapply(freq, function(f) {
    X <- sin(outer(x + pi / (2 * f[1L]), f)) * rep(exp(-0.0025 * f^2), each = length(x))
    svd(X, 0L, 0L)$d^2
  })
  size <- outer(d2[[1L]], d2[[2L]]) / (sum(d2[[1L]]) * sum(d2[[2L]]))
  s <- sort(size, decreasing = TRUE)
  count <- colSums(size >= s[which(sum(s) - cumsum(s) <= tol^2)[1L]])
  R <- max(count, sum(count > 0), 3)
  while (R <= min(16L, length(freq[[1L]]))) {
    J <- .map_tiles(R, R, TRUE)
    if (!is.null(J)) return(list(R = as.integer(R), count = as.integer(count[seq_len(R)]), J = J))
    R <- R + 1
  }
  NULL
}

# The same for any kernel (nu2 = 2 nu, or 0 for the squared exponential one), whose
# spectral density is no product over the covariates: R columns for each covariate and P
# products of them. The host picks the products for each dataset. The limit is 0.1% of
# the amplitude here: with a Matern kernel the part left out does not vanish for longer
# length-scales.
.map_gp_products <- function(freq, nu2, tol = 1e-3) {
  q <- outer(freq[[1L]]^2, freq[[2L]]^2, `+`) * 0.01
  s <- if (nu2 == 0L) exp(-(q - q[1L]) / 2) else ((nu2 + q) / (nu2 + q[1L]))^(-1 - nu2 / 2)
  x <- seq(-0.5, 0.5, length.out = 101L)
  size <- lapply(1:2, function(j) {   # squares of the sines in the principal axes
    X <- sin(outer(x + pi / (2 * freq[[j]][1L]), freq[[j]]))
    w <- sqrt(if (j == 1L) rowSums(s) else colSums(s))
    crossprod(svd(X * rep(w, each = length(x)), nv = 0L)$u, X)^2
  })
  va <- size[[1L]] %*% s %*% t(size[[2L]])
  o <- sort(va, decreasing = TRUE)
  P <- max(which(sum(o) - cumsum(o) <= tol^2 * sum(o))[1L], 3L)
  R <- max(which(va >= o[P], arr.ind = TRUE), 3L)
  while (R <= min(16L, length(freq[[1L]]))) {
    J <- .map_tiles(R, R, TRUE)
    if (!is.null(J)) return(list(R = as.integer(R), products = as.integer(P), J = J))
    R <- R + 1
  }
  NULL
}

# The same in four blocks, for more products than one block can have. The sines are even
# or odd about the centre of the box, where brms puts the mean of a covariate, and the
# amplitudes of products of different parity are independent a priori: with R / 2 even
# and R / 2 odd columns per covariate the covariance of the products is block diagonal.
# Every block gets the same even number of products. RV: columns of the second covariate
# with the empty ones that make them divisible by the tiles.
.map_gp_split <- function(freq, nu2, tol = 1e-3) {
  k <- length(freq[[1L]])
  q <- outer(freq[[1L]]^2, freq[[2L]]^2, `+`) * 0.01
  s <- if (nu2 == 0L) exp(-(q - q[1L]) / 2) else ((nu2 + q) / (nu2 + q[1L]))^(-1 - nu2 / 2)
  x <- seq(-0.5, 0.5, length.out = 101L)
  odd <- seq_len(k) %% 2L == 0L
  X <- lapply(freq, function(f) sin(outer(x + pi / (2 * f[1L]), f)))
  size <- lapply(1:2, function(j) {   # squares of the sines in the even and in the odd axes
    w <- sqrt(if (j == 1L) rowSums(s) else colSums(s))
    lapply(list(!odd, odd), function(i) {
      A <- X[[j]][, i, drop = FALSE]
      out <- matrix(0, min(12L, sum(i)), k)
      out[, i] <- crossprod(svd(A * rep(w[i], each = length(x)), nv = 0L)$u[, seq_len(nrow(out)), drop = FALSE], A)^2
      out
    })
  })
  va <- lapply(1:4, function(b) size[[1L]][[(b - 1L) %% 2L + 1L]] %*% s %*% t(size[[2L]][[(b - 1L) %/% 2L + 1L]]))
  all <- sum(outer(colSums(X[[1L]]^2), colSums(X[[2L]]^2)) * s)
  o <- sort(unlist(va), decreasing = TRUE)
  P <- which(all - cumsum(o) <= tol^2 * all)[1L]
  if (is.na(P)) return(NULL)
  keep <- lapply(va, function(v) which(v >= o[P], arr.ind = TRUE))
  PB <- (max(vapply(keep, nrow, 1L)) + 1L) %/% 2L * 2L
  R <- 2L * max(unlist(keep), ceiling(sqrt(PB)), 2)
  while (R <= min(24L, k)) {
    for (J in c(1L, 2L, 4L, 8L, 16L)) {   # as .map_tiles(), with empty columns
      RV <- (R + J - 1L) %/% J * J
      if (R * RV / J > 64) next
      cost <- RV * if (R * RV / J > 40) 1.3 else 1
      if (!exists("best", inherits = FALSE) || cost < best$cost) best <- list(cost = cost, J = J, RV = as.integer(RV))
    }
    if (exists("best", inherits = FALSE)) {
      return(list(R = as.integer(R), products = 4L * PB, blocks = 4L, RV = best$RV, J = best$J))
    }
    R <- R + 2
  }
  NULL
}

# Range of log l for the tables of a GP. Outside, the tables are constant: the prior
# has no mass there (p), or the spectral density is flat over the frequencies in
# use (short l), or the GP is zero (long l).
.map_log_range <- function(d, freq, p = 1e-9) {
  a <- as.numeric(d$args)
  q <- switch(as.character(d$type),
    "1" = c(0, stats::qnorm(p * stats::pnorm(0, a[1L], a[2L], FALSE), a[1L], a[2L], FALSE)),
    "5" = stats::qexp(p, a[1L], c(TRUE, FALSE)),
    "6" = c(stats::qgamma(p, a[1L], a[2L]), stats::qgamma(p, a[1L], a[2L], lower.tail = FALSE)),
    "8" = 1 / c(stats::qgamma(p, a[1L], a[2L], lower.tail = FALSE), stats::qgamma(p, a[1L], a[2L])),
    "9" = exp(a[1L] + c(-1, 1) * round(stats::qnorm(p, lower.tail = FALSE), 2) * a[2L]),
    c(0, Inf))
  f <- range(unlist(freq))
  c(max(log(q[1L]), log(0.05 / f[2L])), min(log(q[2L]), log(12.6 / f[1L])))
}

# ---- generated source ----------------------------------------------------------

.map_num <- function(x) {
  s <- sprintf("%.17g", x)
  ifelse(grepl("[.e]", s), s, paste0(s, ".0"))
}

# Expression for the i-th element of v (from 0), where v is constant (step = 0) or
# counts up (step = 1) in runs.
.map_index <- function(v, step) {
  if (!length(v)) return("0")
  r <- rle(as.integer(v) - step * (seq_along(v) - 1L))
  val <- if (step) sprintf("i + %d", r$values) else as.character(r$values)
  n <- length(val)
  if (n == 1L) return(val)
  paste0(paste0("i < ", cumsum(r$lengths)[-n], " ? ", val[-n], " : ", collapse = ""), val[n])
}

.map_prior_call <- function(d) {
  a <- c(as.numeric(d$args), 0, 0, 0)[1:3]
  sprintf("prior<T>(%d, x, T(%s), T(%s), T(%s), d)", as.integer(d$type), .map_num(a[1L]), .map_num(a[2L]), .map_num(a[3L]))
}
.map_prior_fun <- function(name, priors) {
  r <- rle(vapply(priors, .map_prior_call, ""))
  n <- length(r$values)
  c(sprintf("  template <class T> MAP_HD static T %s(int i, T x, T& d) {", name),
    if (n > 1L) sprintf("    if (i < %d) return %s;", cumsum(r$lengths)[-n], r$values[-n]),
    if (n) sprintf("    return %s;", r$values[n]) else "    d = T(0); return T(0);",
    "  }")
}

# Location and scale of a normal distribution close to a prior; scale 0 = flat.
.map_prior_scale <- function(d) {
  a <- as.numeric(d$args)
  switch(as.character(d$type),
    "0" = c(0, 0), "1" = a[1:2], "2" = c(a[2L], a[3L] * sqrt(a[1L] / (a[1L] + 1))),
    "3" = c(a[1L], a[2L] / sqrt(2)), "4" = , "11" = c(a[1L], a[2L] * sqrt(2)))
}

# Largest shared memory of a block: 48 KB, or 64 KB on AMD.
.map_max_bytes <- function() if (.brmscuda_backend() == "hip") 65536L else 48000L

# The same with arrays whose size is known only at the launch.
.map_total_bytes <- function() if (.brmscuda_backend() == "hip") 64000L else 90000L

# Constants of a dataset for a "hsgp" model in shared memory, see AUX.
.map_aux_floats <- function(plan) 8L + 2L * ((plan$products + 3L) %/% 4L * 4L) + (1L + plan$LS) * 384L

# Tables of a dataset for a "hsgp" model with four blocks, see NODE.
.map_table_bytes <- function(plan) {
  B <- plan$products %/% 4L
  4 * prod(plan$nodes) * (if (plan$LS == 2L) 4 else 2) * (4 * B * (B + 1) + 8 * B)
}

# Shared memory output() of a "hsgp" model needs, in bytes; see WORK.
.map_output_bytes <- function(plan) {
  P <- plan$products
  R <- plan$R
  K <- plan$K
  if (!is.null(plan$blocks)) {
    B <- P %/% 4L
    h <- (K + 1L) %/% 2L
    A <- B * (B + 1L) %/% 2L
    M <- max(R %/% 2L * (R %/% 2L + 1L) %/% 2L * h, R * K)
    return(8 * (A + M + P + 2L * R * h + R^2 + K^2) + 4 * (2L * plan$RV * (R + 3L) %/% 4L * 4L + 2L * P + 4L + P + 68L) + 256)
  }
  L <- (P + 1L) %/% 2L * (P + P %% 2L + 1L)
  doubles <- P * (P + 1L) %/% 2L + R * (R + 1L) %/% 2L * K + 3L * R * K + R^2 + P
  8 * doubles + 4 * (L + 2 * K^2 + 2 * R * (R + 3L) + 2 * P + 2 * (P + 68L)) + 256
}

# Bytes of shared memory a block needs without the design; see Shared and run_chain().
.map_block_bytes <- function(plan, per_block) {
  warp <- .map_warp()
  up <- function(n, m) (n + m - 1L) %/% m * m
  chain <- function(D, shared) {
    K <- up(D, warp) %/% warp
    warp * K * (if (K > 4L) 3L else 1L) + shared + 56L
  }
  floats <- if (plan$kind == "gp") {
    L <- sum(plan$count)
    ld <- up(plan$R, 4L)
    per_block * chain(L + 3L, 11L * plan$R * ld + 4L) + 4L + up(L, 4L) + plan$R * ld + 768L
  } else if (plan$kind == "hsgp") {
    N <- up(plan$products, 2L)
    L <- if (is.null(plan$blocks)) N %/% 2L * (N + 1L) else 1L
    per_block * chain(plan$products + 2L + plan$LS, L + 2L * (plan$RV %||% plan$R) * up(plan$R, 4L) + 2L * N + 4L) +
      .map_aux_floats(plan)
  } else {
    nt <- .map_row(plan)$nt
    E <- plan$P + plan$M
    per_block * chain(E + plan$Q, 2L * up(nt + 4L, 4L) + up(plan$Q, 4L)) +
      (if (plan$kind == "dense") up(plan$P, 4L) + sum(plan$size^2) else 16L) + E * up(plan$P + 2L, 4L) + plan$Q * 384L
  }
  4 * floats
}

# Floats per row of the design, and the length of T: the numbers of struct Shape.
.map_row <- function(plan) {
  up4 <- function(n) (n + 3L) %/% 4L * 4L
  k <- switch(plan$kind, dense = c(plan$M + plan$P - 1L, 0L, 1L), tensor = c(plan$K1, plan$K2, plan$J),
              gp = , hsgp = c(plan$R, plan$RV %||% plan$R, plan$J))
  jt <- (k[2L] + k[3L] - 1L) %/% k[3L]
  tile <- if (jt %% 4L == 3L && k[3L] > 1L) jt + 1L else jt
  list(floats = up4(k[1L] + 1L) + up4(k[3L] * tile), groups = .map_warp() %/% k[3L], nt = k[1L] * max(1L, k[3L] * jt))
}

# How a model with datasets of up to `n` rows is laid out: chains per block, blocks
# per processor of the GPU, whether the design is copied to the shared memory of the
# block, and the rows the likelihood takes at a time. The copy pays if there is room
# for it in all the blocks that a processor could run.
.map_layout <- function(plan, chains, n) {
  if (.brmscuda_backend() == "hip") return(.map_layout_hip(plan, chains))
  per_block <- min(chains, 4L)
  while (per_block > 1L && .map_block_bytes(plan, per_block) > .map_max_bytes()) per_block <- per_block - 1L
  warps <- switch(plan$kind,
    dense = if (plan$M + plan$P <= 9L) 24L else 12L,
    tensor = if (max(plan$K1, plan$K2) <= 10L) 12L else 9L,
    gp = , hsgp = if (plan$R <= 8L) 9L else 6L)
  blocks <- max(1L, warps %/% per_block)
  row <- .map_row(plan)
  shared <- blocks * (.map_block_bytes(plan, per_block) + 4 * row$floats * ceiling(n / (2 * row$groups)) * 2 * row$groups) < 1e5
  list(chains = per_block, blocks = blocks, shared = shared, rows = switch(plan$kind,
    dense = if (plan$M + plan$P <= 33L) 2L else 1L,
    tensor = if (shared) 2L else 3L,
    gp = , hsgp = if (!is.null(plan$blocks)) 3L else if (shared && plan$R <= 8L) 2L else 1L))
}

# The same for AMD, measured on an MI50. A compute unit runs only four of these large
# threads at a time (one per SIMD), so chains that share a block wait for each other
# and gain nothing, except in the smallest models; copies of the design do not pay.
.map_layout_hip <- function(plan, chains) {
  small <- plan$kind == "dense" && plan$M + plan$P <= 9L
  list(chains = if (small) min(chains, 4L) else 1L, blocks = 1L, shared = FALSE, rows = switch(plan$kind,
    dense = if (plan$M + plan$P <= 33L) 2L else 1L,
    tensor = if (max(plan$K1, plan$K2) <= 10L) 2L else 4L,
    gp = , hsgp = if (plan$R > 6L && plan$R <= 8L) 2L else 1L))
}

# Milliseconds of work a GPU gets at a time. Short launches keep a desktop that runs
# on the same card usable, but leave it partly idle at the end of each of them. ROCm
# computes on queues of their own, so there a launch may take as long as it needs.
.map_launch_ms <- function(cuda = 800) getOption("brmscuda.launch_ms", if (.brmscuda_backend() == "hip") 1e6 else cuda)

# Source file of a model, for a layout from .map_layout().
.map_source <- function(plan, layout) {
  ints <- function(...) {
    v <- c(...)
    paste0("  static constexpr int ", paste(names(v), v, sep = " = ", collapse = ", "), ";")
  }
  fun <- function(name, v, step) sprintf("  MAP_HD static constexpr int %s(int i) { return %s; }", name, .map_index(v, step))
  one <- function(name, d) sprintf("  template <class T> MAP_HD static T %s(T x, T& d) { return %s; }", name, .map_prior_call(d))
  scale <- vapply(plan$fixed, function(d) paste(.map_num(.map_prior_scale(d)), collapse = ", "), "")
  begin <- cumsum(c(0L, plan$size))[seq_along(plan$size)]
  body <- switch(plan$kind,
    gp = c(
      ints(R = plan$R, KB = plan$K, J = plan$J, V_COLS = plan$R, NODES = plan$nodes, plan$out),
      fun("count", plan$count, 0L),
      sprintf("  static constexpr double LO = %s, HI = %s;", .map_num(plan$range[1L]), .map_num(plan$range[2L])),
      one("prior_sd", plan$scales[[1L]]), one("prior_ls", plan$scales[[2L]])),
    hsgp = c(
      ints(R = plan$R, KB = plan$K, J = plan$J, V_COLS = plan$R, RV = plan$RV %||% plan$R, P = plan$products, BL = plan$blocks %||% 1L, LS = plan$LS, NU2 = plan$nu2,
           NODES1 = plan$nodes[1L], NODES2 = c(plan$nodes, 1L)[2L], plan$out),
      sprintf("  static constexpr double LO%d = %s, HI%d = %s;", 1:2, .map_num(vapply(plan$range[c(1L, plan$LS)], `[`, 0, 1L)),
              1:2, .map_num(vapply(plan$range[c(1L, plan$LS)], `[`, 0, 2L))),
      sprintf("  static constexpr double LOG_C0 = %s;", .map_num(plan$log_c0)),
      one("prior_sd", plan$scales[[1L]]), .map_prior_fun("prior_ls", plan$scales[-1L])),
    c(ints(c(P = plan$P, M = plan$M, Q = plan$Q),
           if (plan$kind == "tensor") c(K1 = plan$K1, K2 = plan$K2, J = plan$J, V_COLS = plan$K2)
           else c(V_COLS = 0L, NV = sum(plan$size^2))),
      .map_prior_fun("prior_s", plan$scales),
      fun("block_size", plan$size, 0L),
      if (plan$kind == "dense") c(
        fun("block", rep(seq_along(plan$size) - 1L, plan$size), 0L),
        fun("block_at", begin, 0L),
        fun("block_v", cumsum(c(0L, plan$size^2))[seq_along(plan$size)], 0L)),
      fun("out_fixed", plan$out_fixed, 1L),
      fun("out_scale", plan$out_scale, 1L),
      fun("out_smooth", plan$out_smooth, 1L)))
  c("// generated by brmscuda (R/mapped.R)",
    sprintf('#include "brmscuda_map_%s.cuh"', if (plan$kind %in% c("gp", "hsgp")) plan$kind else "linear"),
    "namespace brmscuda_map {",
    "struct Config {",
    ints(CHAINS = layout$chains, MINB = layout$blocks, OBS = layout$rows, D = plan$D),
    sprintf("  static constexpr bool SHARED_DESIGN = %s;", if (layout$shared) "true" else "false"),
    sprintf("  static constexpr double LP_CONST = %s;   // log density of the priors at their modes", .map_num(plan$const)),
    .map_prior_fun("prior_b", plan$fixed),
    "  static void prior_scale(int i, double& location, double& scale) {",
    sprintf("    static const double v[][2] = {%s};", paste0("{", scale, "}", collapse = ", ")),
    "    location = v[i][0]; scale = v[i][1];",
    "  }",
    body,
    "};",
    sprintf("using Model = %s;", switch(plan$kind, dense = "LinearModel<Dense<Config>>",
                                        tensor = "LinearModel<Tensor<Config>>", gp = "GpModel<Config>", hsgp = "HsgpModel<Config>")),
    "}  // namespace brmscuda_map",
    '#include "brmscuda_map_run.cuh"')
}

# ---- library -------------------------------------------------------------------

.map_files <- function() {
  list.files(.brmscuda_engine_src_dir(), pattern = "^brmscuda_(map_|host)", full.names = TRUE)
}

.map_dll <- function(text, test = FALSE) {
  files <- .map_files()
  archs <- .detect_sm_archs()
  final <- file.path(brmscuda_cache_dir(), paste0(
    "brmscuda_map_", .brmscuda_key(text, files, extra = c(paste0("sm_", archs), if (test) "test", .brmscuda_hip_key())), .Platform$dynlib.ext))
  if (!file.exists(final)) {
    message("brmscuda: compiling this model (once, takes about a minute)...")
    dir <- .brmscuda_scratch_dir("build")
    on.exit(unlink(dir, recursive = TRUE), add = TRUE)
    file.copy(files, dir)
    src <- file.path(dir, "brmscuda_map_model.cu")
    writeLines(text, src)
    dll <- file.path(dir, basename(final))
    # without contraction to fma the results do not depend on the GPU
    .brmscuda_nvcc_dll(src, dll, archs, more = file.path(dir, "brmscuda_map_host.cpp"),
                       flags = c("-fmad=false", if (test) "-DBRMSCUDA_MAP_TEST"))
    .brmscuda_publish(dll, final)
  }
  final
}

# The library of a model for datasets of up to `n` rows: addresses of its functions.
.map_library <- function(plan, chains, n, test = FALSE) {
  text <- .map_source(plan, .map_layout(plan, chains, n))
  .brmscuda_library(paste0("map_", rlang::hash(list(text, test))), "brmscuda_map_",
                    c("fit", "draws", "predict", "groups", "free", if (test) "density"), .map_dll(text, test))
}

# Calls a function of the library, which fills the vectors it is given for results:
# they must be new ones. The last two arguments are the status and the message.
.map_call <- function(address, ...) {
  status <- integer(1L)
  msg <- raw(512L)
  .Call(address, ..., status, msg)
  if (status != 0L) stop(rawToChar(msg[msg != as.raw(0L)]), call. = FALSE)
  invisible(NULL)
}

.map_threads <- function() as.integer(getOption("brmscuda.fit_threads", 0L))

# ---- context: everything that is the same for all batches of a model -----------

# An environment with the model, its plan and the packing function, or NULL if the
# model is not eligible. It is kept for the next batch unless a default prior depends
# on the data.
.map_context <- function(formula, family, prior, data1) {
  f <- if (inherits(formula, "brmsformula")) formula$formula else formula
  fam <- (if (inherits(formula, "brmsformula")) formula$family) %||% family
  if (is.function(fam)) fam <- fam()
  if (!inherits(f, "formula") ||
      !identical(tolower(if (is.character(fam)) fam[1L] else fam$family), "bernoulli")) return(NULL)
  v <- all.vars(f)
  used <- intersect(v, names(data1))
  column <- function(x) list(class(x), typeof(x), dim(x)[-1L], levels(x), attr(x, "contrasts"))
  key <- paste0("map_context_", rlang::hash(list(
    lapply(c(list(f), if (inherits(formula, "brmsformula")) formula$pforms), deparse), attributes(f)[c("nl", "loop", "center", "decomp", "sparse")],
    mget(setdiff(v, used), envir = environment(f) %||% globalenv(), inherits = TRUE, ifnotfound = list(NULL)),
    if (is.character(fam)) fam else fam[c("family", "link")], if (!is.null(prior)) as.data.frame(prior),
    lapply(data1[used], column), getOption("contrasts"))))
  cx <- .BRMSCUDA_ENV[[key]]
  if (is.null(cx)) {
    cx <- .map_new_context(formula, family, prior, data1)
    if (is.environment(cx)) cx$key <- key
    pr <- if (is.environment(cx)) cx$ctx$skel1$prior
    if (!any(pr$class == "lscale" & pr$source == "default" & nzchar(pr$prior))) .BRMSCUDA_ENV[[key]] <- cx
  }
  if (is.environment(cx) && !isFALSE(cx$verified)) cx
}

# FALSE = the model is not eligible; NULL = the check failed, perhaps only for these data
.map_new_context <- function(formula, family, prior, data1) {
  chk <- tryCatch(brmscuda_check(formula = formula, data = data1, family = family, prior = prior), error = function(e) NULL)
  if (is.null(chk)) return(NULL)
  plan <- if (isTRUE(chk$supported)) .map_plan(chk$ir)
  if (is.null(plan)) return(FALSE)
  skel <- .brms_empty(formula, data = data1, family = family, prior = prior)
  ctx <- .batch_context(formula, family, prior, chk$ir, skel, data1, FALSE)
  if (!.batch_linear_epred_ok(ctx)) return(FALSE)
  terms <- tryCatch(.map_terms(ctx, data1), error = function(e) NULL)
  same <- function(terms) {
    p <- tryCatch(.map_pack_terms(terms, data1), error = function(e) NULL)
    !is.null(p) && .batch_pack_diff(.map_as_packed(p, plan), ctx$p1[c("N", "Xc", "Y", "obs_d", "aux_d")]) <= 1e-11
  }
  if (!is.null(terms) && plan$kind == "tensor" && .map_is_ps(terms$smooths[[1L]])) terms$margins <- TRUE
  if (isTRUE(terms$margins) && !same(terms)) terms$margins <- NULL
  if (!is.null(terms) && !isTRUE(terms$margins) && !same(terms)) terms <- NULL
  if (is.null(terms) && plan$kind %in% c("gp", "hsgp")) return(FALSE)
  cx <- new.env(parent = emptyenv())
  cx$ctx <- ctx
  cx$plan <- plan
  cx$terms <- terms
  cx
}

# ---- data ----------------------------------------------------------------------

# The parts of a formula whose covariates are numeric columns of the data: names of
# the response, the population-level covariates, the smooths, the GP. NULL if the
# formula has other parts; the packing functions of the general engine do those.
.map_terms <- function(ctx, data1) {
  f <- ctx$skel1$formula$formula
  mu <- brms::brmsterms(ctx$skel1$formula)$dpars$mu
  fe <- attr(stats::terms(mu$fe), "term.labels")
  smooths <- if (!is.null(mu$sm)) {
    env <- new.env(parent = environment(f) %||% globalenv())
    env$s <- mgcv::s
    env$t2 <- mgcv::t2
    lapply(attr(stats::terms(mu$sm), "term.labels"), function(x) eval(str2lang(x), env))
  }
  gp <- if (!is.null(mu$gp)) .hsgp_spec(mu$gp)
  x <- unique(c(fe, unlist(lapply(smooths, `[[`, "term")), gp$vars))
  if (!is.symbol(f[[2L]]) || (!is.null(mu$gp) && is.null(gp)) || !all(x %in% names(data1)) ||
      !all(vapply(data1[x], function(v) is.numeric(v) && is.null(dim(v)), NA)) ||
      any(vapply(smooths, function(s) !identical(s$by, "NA"), NA))) return(NULL)
  list(y = as.character(f[[2L]]), x = x, fe = fe, smooths = smooths, gp = gp)
}

# Null-space columns of all smooths, then the penalised ones.
.map_join <- function(X, bases) {
  part <- function(null) Map(function(x, b) x[, (b$col_group == 0L) == null, drop = FALSE], X, bases)
  unname(do.call(cbind, c(part(TRUE), part(FALSE))))
}

# One dataset: N, Y, Xc and means_X as in the general engine, the columns of the
# smooths or the sines of both covariates of the GP (Z), their squared frequencies
# (aux), and what the design of new rows needs (basis). For .map_margins() see there.
.map_pack_terms <- function(terms, db) {
  if (!all(c(terms$y, terms$x) %in% names(db))) return(NULL)
  db <- as.list(db)[c(terms$y, terms$x)]
  if (any(vapply(db, anyNA, NA))) {
    keep <- stats::complete.cases(as.data.frame(db))
    db <- lapply(db, `[`, keep)
    warning("Rows containing NAs were excluded from the model.", call. = FALSE)
  }
  if (!.batch_plain_response(db[[1L]], "bernoulli") || !all(vapply(db[-1L], is.numeric, NA))) return(NULL)
  x <- lapply(db[-1L], as.double)
  if (!all(vapply(x, function(v) all(is.finite(v)), NA))) return(NULL)
  p <- list(N = length(db[[1L]]), Y = as.double(db[[1L]]), means_X = numeric(0))
  if (length(terms$fe)) {
    X <- unname(do.call(cbind, x[terms$fe]))
    p$means_X <- colMeans(X)
    p$Xc <- X - rep(p$means_X, each = p$N)
  }
  if (isTRUE(terms$margins)) return(c(p, .map_margins(x, terms$smooths[[1L]])))
  if (length(terms$smooths)) {
    p$basis <- lapply(terms$smooths, function(s) build_smooth_basis_train(x, s))
    p$Z <- .map_join(lapply(p$basis, `[[`, "X_all"), p$basis)
  }
  if (!is.null(terms$gp)) {
    p$basis <- .hsgp_frame(do.call(cbind, x[terms$gp$vars]), terms$gp)
    p$Z <- cbind(.hsgp_sines(p$basis, 1L, x[[terms$gp$vars[1L]]]), .hsgp_sines(p$basis, 2L, x[[terms$gp$vars[2L]]]))
    p$aux <- unlist(p$basis$freq)^2
  }
  p
}

# The same dataset in the layout of the general engine, for a comparison.
.map_as_packed <- function(p, plan) {
  if (plan$kind %in% c("gp", "hsgp")) {
    k <- seq_len(plan$K)
    i <- rep(k, plan$K)
    j <- rep(k, each = plan$K)
    p$Z <- p$Z[, i, drop = FALSE] * p$Z[, plan$K + j, drop = FALSE]
    p$aux <- as.vector(rbind(sqrt(p$aux)[i], sqrt(p$aux)[plan$K + j]))
  } else if (!is.null(p$margins)) {
    R1 <- plan$K1 - 2L
    R2 <- plan$K2 - 2L
    u <- p$Z[, seq_len(plan$K1), drop = FALSE]
    v <- p$Z[, plan$K1 + seq_len(plan$K2), drop = FALSE]
    pairs <- function(i, j) u[, i, drop = FALSE] * v[, j, drop = FALSE]
    r1 <- seq_len(R1)
    r2 <- seq_len(R2)
    p$Z <- cbind(pairs(R1 + c(1L, 2L, 1L, 2L), R2 + c(1L, 1L, 2L, 2L)) %*% t(matrix(p$aux, 3L)),
                 pairs(rep(r1, R2), rep(r2, each = R1)), pairs(rep(r1, 2L), R2 + rep(1:2, each = R1)),
                 pairs(R1 + rep(1:2, R2), rep(r2, each = 2L)))
    p$aux <- NULL
  }
  list(N = p$N, Xc = p$Xc %||% matrix(numeric(0), p$N, 0L), Y = p$Y, obs_d = p$Z, aux_d = p$aux)
}

# Is a smooth t2(x1, x2, bs = "ps") without options that .map_margins() does not know?
.map_is_ps <- function(s) {
  m <- s$margin
  inherits(s, "t2.smooth.spec") && length(m) == 2L && !isTRUE(s$full) && is.null(s$ord) &&
    all(vapply(m, function(m) inherits(m, "ps.smooth.spec") && length(m$term) == 1L && all(m$p.order %in% c(2, NA)), NA))
}

# The basis of such a smooth from its margins: Z = the columns u of the second and v
# of the first covariate, whose products are the columns brms uses, except for its
# unpenalised ones, which are the products of the null spaces times A (aux, by rows).
# This is mgcv's nat.param(type = 3) for each margin and the scaling and constraint
# of smoothCon(). .map_new_context() compares it with mgcv.
.map_margins <- function(x, s) {
  one <- function(j) {
    m <- s$margin[[j]]
    z <- x[[m$term]]
    k <- as.integer(m$bs.dim)
    key <- paste0("map_ps_", k)
    er <- .BRMSCUDA_ENV[[key]]
    if (is.null(er)) er <- .BRMSCUDA_ENV[[key]] <- eigen(crossprod(diff(diag(k), differences = 2L)), symmetric = TRUE)
    n <- length(z)
    lim <- range(z)
    lim <- lim + c(-0.001, 0.001) * (lim[2L] - lim[1L])
    d <- (lim[2L] - lim[1L]) / (k - 3L)
    b <- list(knots = seq(lim[1L] - 3 * d, lim[2L] + 3 * d, length.out = k + 4L), P = er$vectors)
    r <- seq_len(k - 2L)
    null <- c(k - 1L, k)
    X <- .map_margin_rows(b, z)
    e <- c(sqrt(er$values[r]), 1, 1)
    norm <- colSums(X^2) / e^2
    e[null] <- sqrt(norm[null] / mean(norm[r]))
    X <- X / rep(e, each = n)
    b$P <- b$P / rep(e, each = k)
    X0 <- X[, null, drop = FALSE]
    turn <- eigen(crossprod(X0 - rep(colMeans(X0), each = n)), symmetric = TRUE)$vectors
    b$P[, rev(null)] <- b$P[, null] %*% turn
    X[, rev(null)] <- X0 %*% turn
    f <- 1 / sqrt(mean(X[, r]^2))
    b$P <- b$P * f
    list(X = X * f, b = b)
  }
  m1 <- one(1L)
  m2 <- one(2L)
  K1 <- ncol(m2$X)
  K2 <- ncol(m1$X)
  h <- as.vector(crossprod(m2$X[, K1 - 1:0], m1$X[, K2 - 1:0]))   # the sums of the unpenalised products are 0 in brms
  h <- h / (if (h[1L] < 0) -sqrt(sum(h^2)) else sqrt(sum(h^2)))
  h[1L] <- h[1L] + 1
  A <- (diag(4L) - tcrossprod(h) / h[1L])[, -1L]
  f <- 1 / max(rowSums(abs(m1$X)) * rowSums(abs(m2$X)))
  m1$b$P <- m1$b$P * sqrt(f)
  m2$b$P <- m2$b$P * sqrt(f)
  list(Z = cbind(m2$X, m1$X) * sqrt(f), aux = as.vector(t(A)) / f, margins = list(m2$b, m1$b))
}

# Rows of a margin for the values z of its covariate: cubic B-splines, linear
# outside of the range of the data, times P.
.map_margin_rows <- function(b, z) {
  n <- length(b$knots)
  lim <- b$knots[c(4L, n - 3L)]
  B <- function(z, d) splines::splineDesign(b$knots, z, 4L, d)
  low <- z < lim[1L]
  high <- z > lim[2L]
  if (!any(low) && !any(high)) return(B(z, 0L) %*% b$P)
  end <- B(rep(lim, each = 2L), c(0L, 1L, 0L, 1L))
  X <- matrix(0, length(z), n - 4L)
  mid <- !low & !high
  if (any(mid)) X[mid, ] <- B(z[mid], 0L)
  if (any(low)) X[low, ] <- cbind(1, z[low] - lim[1L]) %*% end[1:2, ]
  if (any(high)) X[high, ] <- cbind(1, z[high] - lim[2L]) %*% end[3:4, ]
  X %*% b$P
}

.map_pack <- function(cx, db, b) {
  p <- if (!is.null(cx$terms)) .map_pack_terms(cx$terms, db)
  if (is.null(p) && !cx$plan$kind %in% c("gp", "hsgp")) {
    q <- (if (!is.null(cx$ctx$fast)) cx$ctx$fast(db)) %||% .batch_pack_slow(cx$ctx, db, b)
    p <- list(N = q$N, Y = q$Y, means_X = q$means_X, Xc = if (ncol(q$Xc)) q$Xc, Z = q$obs_d)
  }
  p
}

# ---- sampling ------------------------------------------------------------------

# Handle of a fit: its library and number. The draws are freed with the handle.
.map_handle <- function(lib, id, S) {
  h <- new.env(parent = emptyenv())
  h$lib <- lib
  h$id <- id
  h$S <- S
  .BRMSCUDA_ENV$n_fits <- (.BRMSCUDA_ENV$n_fits %||% 0L) + 1L
  reg.finalizer(h, .map_free)
  h
}
.map_free <- function(h) {
  if (is.null(h$id)) return(invisible(NULL))
  .Call(h$lib$free, h$id)
  h$id <- NULL
  .BRMSCUDA_ENV$n_fits <- .BRMSCUDA_ENV$n_fits - 1L
  # the memory goes to the library's reserve, which nobody uses after a change of model
  last <- .BRMSCUDA_ENV$last_library
  if (is.null(last) || !identical(.BRMSCUDA_ENV[[last]]$free, h$lib$free)) .Call(h$lib$free, 0L)
  invisible(NULL)
}

# R does not know that a dropped fit still holds GPU memory, which other processes
# may need, so it is told to look before the next one starts.
.map_collect <- function() if (isTRUE(.BRMSCUDA_ENV$n_fits > 0L)) invisible(gc(FALSE))

.map_sample <- function(lib, packed, chains, warmup, draws, thin, adapt_delta, max_treedepth, seeds, devices, weights) {
  .map_collect()
  B <- length(packed)
  part <- function(name) if (is.null(packed[[1L]][[name]])) list() else lapply(packed, `[[`, name)
  id <- integer(1L)
  diag <- matrix(NA_real_, B, 4L)
  info <- double(2L + length(devices))
  .map_call(lib$fit, as.integer(c(chains, warmup, draws, thin, max_treedepth, .map_threads(), 1L)),
            as.double(c(adapt_delta, .map_launch_ms())),
            lapply(packed, `[[`, "Y"), part("Xc"), part("Z"), part("aux"), as.integer(seeds), as.integer(devices),
            as.double(weights), id, diag, info)
  list(handle = .map_handle(lib, id, chains * draws), diag = diag, fit_ms = info[1L], unmapped = info[2L], gpu_ms = info[-(1:2)])
}

# Natural (unconstrained) draws `use` of the datasets `ids`, with lp__ and the
# statistics of the sampler.
.map_draws <- function(h, D, ids, use = seq_len(h$S)) {
  n <- length(ids) * length(use)
  q <- matrix(NA_real_, n, D)
  s <- matrix(NA_real_, n, 7L)
  .map_call(h$lib$draws, h$id, as.integer(ids - 1L), as.integer(use - 1L), .map_threads(), q, s)
  colnames(s) <- c("lp", "stepsize", "energy", "accept", "divergent", "treedepth", "n_leapfrog")
  list(q = q, stats = s)
}

# brm_cuda_batch() for an eligible model; NULL if a dataset does not fit in.
.map_batch <- function(cx, data_list, newdata_list, theta, chains, warmup, draws, thin, adapt_delta,
                       max_treedepth, seeds, devices, device_weights, return_weights, return_draws) {
  B <- length(data_list)
  packed <- vector("list", B)
  for (b in seq_len(B)) {
    p <- .map_pack(cx, data_list[[b]], b)
    if (is.null(p) || p$N < 1L || !identical(ncol(p$Z), cx$cols %||% ncol(p$Z))) return(NULL)
    cx$cols <- ncol(p$Z)
    packed[[b]] <- p
  }
  N <- vapply(packed, function(p) as.integer(p$N), 1L)
  lib <- .map_library(cx$plan, chains, max(N))
  if (is.null(device_weights)) device_weights <- .brmscuda_device_weights(devices)
  fit <- .map_sample(lib, packed, chains, warmup, draws, thin, adapt_delta, max_treedepth, seeds, devices, device_weights)
  h <- fit$handle
  good <- which(fit$diag[, 4L] == 0)
  ir <- cx$ctx$ir1
  ir$data <- NULL   # of the dataset the context was made with

  pred <- NULL
  if (!is.null(newdata_list)) {
    pred <- vector("list", B)
    rows <- vapply(newdata_list, NROW, 1L)
    ids <- good[rows[good] > 0L]
    if (length(ids) && !.map_verify(cx, h, packed, data_list, newdata_list, ids[1L])) return(NULL)
    pred[ids] <- .map_evaluate(h, .map_requests(cx, packed, data_list, newdata_list, ids), ids, theta)
  }
  all_draws <- if (return_draws || isTRUE(return_weights)) .map_draws(h, ir$D, seq_len(B))$q
  natural <- function(b) .brmscuda_constrain_draws(ir, all_draws[(b - 1L) * h$S + seq_len(h$S), , drop = FALSE])
  keep <- list()
  if (isTRUE(return_weights)) {
    full <- .batch_pack_all(cx$ctx, data_list, first = FALSE)
    keep$weights <- vector("list", B)
    keep$weights[good] <- lapply(good, function(b) .batch_weights(ir, natural(b), full[[b]]))
    keep$predictor <- list(ctx = cx$ctx, packed = full, data_list = data_list, devices = devices)
  } else if (identical(return_weights, "gpu")) {
    keep$predictor <- list(cx = cx, handle = h, packed = packed, data_list = data_list, good = good)
  } else {
    .map_free(h)
  }
  structure(list(
    B = B, formula = cx$ctx$skel1$formula, family = cx$ctx$skel1$family,
    diagnostics = tibble::tibble(
      dataset_id = seq_len(B), N = N, max_rhat = ifelse(is.na(fit$diag[, 1L]), NaN, fit$diag[, 1L]),
      n_divergent = as.integer(fit$diag[, 2L]), mean_leapfrogs = fit$diag[, 3L], init_fail = as.integer(fit$diag[, 4L])),
    predictions = pred, weights = keep$weights, predictor = keep$predictor,
    draws = if (return_draws) lapply(seq_len(B), natural), draws_q = if (return_draws) all_draws,
    means_X_list = lapply(packed, `[[`, "means_X"), ir = ir, gpu_ms = fit$gpu_ms, devices = devices, backend = "cuda"),
    class = "brmscuda_batch")
}

# ---- predictions ---------------------------------------------------------------

# The values of both covariates of a grid, and whether the second one runs fastest;
# NULL if the rows are not a grid.
.map_grid <- function(x1, x2) {
  n <- length(x1)
  fast <- function(x1, x2) {
    g1 <- match(TRUE, x2 != x2[1L], nomatch = n + 1L) - 1L
    if (g1 < 2L || g1 == n || g1 > 512L || n %/% g1 > 512L || n %% g1) return(NULL)
    a <- x1[seq_len(g1)]
    b <- x2[seq.int(1L, n, g1)]
    if (all(x1 == a) && all(x2 == rep(b, each = g1))) list(a, b)
  }
  g <- fast(x1, x2)
  if (!is.null(g)) return(list(a = g[[1L]], b = g[[2L]], second = FALSE))
  g <- fast(x2, x1)
  if (!is.null(g)) list(a = g[[2L]], b = g[[1L]], second = TRUE)
}

# New rows of a dataset in the cheapest form the library takes: kind 0 = rows of the
# design, 1 = covariates of a thin-plate spline, 2 = both axes of a product grid. For
# a grid, dims[3] says if the rows run along the second axis of the library first,
# which is that of the first covariate for a t2().
.map_new_rows <- function(cx, p, nd, rows_only = FALSE) {
  t <- cx$terms
  x <- lapply(as.list(nd)[t$x], as.double)
  n <- NROW(nd)
  if (!all(lengths(x) == n) || !all(vapply(x, function(v) all(is.finite(v)), NA))) return(NULL)
  rows <- function(Z, centre = NULL) list(kind = 0L, Z = Z, a1 = centre, dims = c(n, 0L, 0L))
  if (!length(t$smooths) && is.null(t$gp)) return(rows(unname(x[t$fe]), p$means_X))
  if (!is.null(t$gp)) {
    v <- x[t$gp$vars]
    g <- if (!rows_only) .map_grid(v[[1L]], v[[2L]])
    if (is.null(g)) return(rows(cbind(.hsgp_sines(p$basis, 1L, v[[1L]]), .hsgp_sines(p$basis, 2L, v[[2L]]))))
    return(list(kind = 2L, Z = .hsgp_sines(p$basis, 1L, g$a), a1 = .hsgp_sines(p$basis, 2L, g$b),
                dims = c(length(g$a), length(g$b), g$second)))
  }
  s <- t$smooths[[1L]]
  if (!is.null(p$margins)) {
    v <- x[s$term]
    g <- if (!rows_only) .map_grid(v[[1L]], v[[2L]])
    if (is.null(g)) return(rows(cbind(.map_margin_rows(p$margins[[1L]], v[[2L]]), .map_margin_rows(p$margins[[2L]], v[[1L]]))))
    return(list(kind = 2L, Z = .map_margin_rows(p$margins[[1L]], g$b), a1 = .map_margin_rows(p$margins[[2L]], g$a),
                dims = c(length(g$b), length(g$a), !g$second)))
  }
  if (length(t$smooths) == 1L && !length(t$fe) && length(s$term) == 2L && !rows_only) {
    v <- x[s$term]
    if (cx$plan$kind == "tensor" && !is.null(g <- .map_grid(v[[1L]], v[[2L]]))) {
      # the points (a*, b) and (a, b*), and two corners as a check; the basis of the
      # second covariate varies fastest in the columns of a t2()
      k <- c(length(g$b), length(g$a))
      at <- rbind(c(0L, k[2L] - 1L), c(k[1L] - 1L, 0L))
      mid <- (k + 1L) %/% 2L
      ax <- list(c(rep(g$a[mid[2L]], k[1L]), g$a, g$a[at[, 2L] + 1L]), c(g$b, rep(g$b[mid[1L]], k[2L]), g$b[at[, 1L] + 1L]))
      return(list(kind = 2L, Z = unname(build_smooth_basis_new(stats::setNames(ax, s$term), p$basis[[1L]])),
                  a2 = as.integer(t(at)), dims = c(k, !g$second)))
    }
    tp <- if (inherits(p$basis[[1L]]$sm, "tprs.smooth")) .map_thin_plate(p$basis[[1L]])
    if (!is.null(tp)) return(c(list(kind = 1L, Z = unname(v), dims = c(n, 0L, 0L)), tp))
  }
  X <- lapply(p$basis, function(b) {
    v <- x[b$vars]
    u <- if (length(v) == 1L) unique(v[[1L]])
    if (is.null(u) || 2L * length(u) > n) return(build_smooth_basis_new(v, b))
    build_smooth_basis_new(stats::setNames(list(u), b$vars), b)[match(v[[1L]], u), , drop = FALSE]
  })
  rows(cbind(if (length(t$fe)) do.call(cbind, x[t$fe]) - rep(p$means_X, each = n), .map_join(X, p$basis)))
}

# The basis of a two-dimensional thin-plate smooth as radial functions around the
# knots, 1, x1 and x2 (a1 = centre, a2 = knots) times coefficients (a3).
.map_thin_plate <- function(b) {
  sm <- b$sm
  if (sm$dim != 2L || !sm$p.order[1L] %in% c(0, 2) || isTRUE(sm$drop.null > 0)) return(NULL)
  # all steps after the basis itself are linear: their matrix is what they make of I
  class(b$sm) <- "brmscuda_columns"
  L <- build_smooth_basis_new(stats::setNames(rep(list(numeric(ncol(sm$UZ))), 2L), sm$term), b)
  list(a1 = as.double(sm$shift), a2 = as.double(sm$Xu), a3 = as.double(sm$UZ %*% L))
}
#' @exportS3Method mgcv::Predict.matrix
Predict.matrix.brmscuda_columns <- function(object, data) diag(ncol(object$UZ))

# Requests for the datasets `ids`, one per dataset.
.map_requests <- function(cx, packed, data_list, newdata_list, ids, rows_only = FALSE) {
  req <- vector("list", length(ids))
  if (!is.null(cx$terms)) req <- lapply(ids, function(b) .map_new_rows(cx, packed[[b]], newdata_list[[b]], rows_only))
  rest <- which(vapply(req, is.null, NA))
  if (length(rest)) {
    ctx <- cx$ctx
    ctx$template <- NULL
    ctx$cols <- .batch_columns(ctx$ir1)
    Z <- .batch_designs(ctx, packed, data_list, newdata_list)(ids[rest])
    req[rest] <- lapply(seq_along(rest), function(i) {
      n <- NROW(newdata_list[[ids[rest[i]]]])
      list(kind = 0L, dims = c(n, 0L, 0L), Z = matrix(readBin(Z[[i]], "numeric", n * ctx$cols$n, size = 4L), n)[, -1L, drop = FALSE])
    })
  }
  req
}

# Means and exceedance probabilities of the expected value over the draws `use` (all)
# for the requests `req`, one per dataset in `ids`.
.map_evaluate <- function(h, req, ids, theta, use = NULL) {
  out <- vector("list", length(ids))
  kind <- vapply(req, `[[`, 1L, "kind")
  for (k in unique(kind)) {
    i <- which(kind == k)
    part <- function(name) lapply(req[i], function(r) r[[name]] %||% numeric(0))
    dims <- vapply(req[i], function(r) as.integer(r$dims), integer(3L))
    n <- if (k == 2L) dims[1L, ] * dims[2L, ] else dims[1L, ]
    mean <- lapply(n, function(m) rep(NA_real_, m))
    exceed <- lapply(n, function(m) rep(NA_real_, m))
    .map_call(h$lib$predict, h$id, k, as.integer(ids[i] - 1L), as.integer(use - 1L), as.double(theta), .map_threads(),
              part("Z"), part("a1"), part("a2"), part("a3"), dims, mean, exceed)
    out[i] <- Map(function(m, e) {
      if (anyNA(m)) e[is.na(m)] <- NA_real_
      tibble::new_tibble(list(epred_mean = m, pr_exceed = e), nrow = length(m))
    }, mean, exceed)
  }
  out
}

# Compares three draws of dataset b with brms, once per model.
.map_verify <- function(cx, h, packed, data_list, newdata_list, b) {
  if (isTRUE(cx$verified)) return(TRUE)
  # once per model and version of the packages: an empty file tells later sessions
  versions <- vapply(c("brmscuda", "brms", "mgcv"), function(x) as.character(utils::packageVersion(x)), "")
  mark <- file.path(brmscuda_cache_dir(),
                    paste0("brmscuda_map_", .brmscuda_key(cx$key, .map_files(), extra = versions), ".checked"))
  if (file.exists(mark)) return(cx$verified <- TRUE)
  use <- unique(as.integer(round(seq(1, h$S, length.out = 3L))))
  nd <- newdata_list[[b]]
  rows <- unique(as.integer(round(seq(1, nrow(nd), length.out = 50L))))
  mine <- .map_evaluate(h, .map_requests(cx, packed, data_list, newdata_list, b), b, 0, use)[[1L]]$epred_mean[rows]
  d <- .map_draws(h, cx$ctx$ir1$D, b, use)
  ctx <- cx$ctx
  ctx$chains <- 1L
  ctx$template <- .brmscuda_stanfit_template(ctx$ir1, list(chains = 1L, draws = length(use), warmup = 1L, thin = 1L,
                                                           adapt_delta = 0.8, max_treedepth = 10L))
  job <- list(data = data_list[[b]], sample = c(list(draws_q = d$q), as.list(as.data.frame(d$stats))))
  ref <- colMeans(brms::posterior_epred(.batch_brmsfit(ctx, job, 2L), newdata = nd[rows, , drop = FALSE]))
  cx$verified <- isTRUE(max(abs(mine - ref)) <= 1e-4)
  if (cx$verified) file.create(mark, showWarnings = FALSE)
  else warning("brmscuda: predictions of the fast engine differ from brms; using the general engine.", call. = FALSE)
  cx$verified
}

# cuda_batch_epred() for draws that are still on the GPU.
.map_epred <- function(object, newdata_list, theta, groups, lev, draws) {
  p <- object$predictor
  h <- p$handle
  if (is.null(h$id)) stop("The draws of this fit are no longer on the GPU.", call. = FALSE)
  out <- vector("list", object$B)
  rows <- if (is.null(newdata_list)) vapply(p$packed, function(x) as.integer(x$N), 1L) else vapply(newdata_list, NROW, 1L)
  ids <- p$good[rows[p$good] > 0L]
  if (!length(ids)) return(out)
  req <- if (is.null(newdata_list)) {
    lapply(p$packed[ids], function(x) list(kind = 0L, Z = cbind(x$Xc, x$Z), dims = c(x$N, 0L, 0L)))
  } else {
    .map_requests(p$cx, p$packed, p$data_list, newdata_list, ids, !is.null(groups))
  }
  if (is.null(groups)) {
    out[ids] <- .map_evaluate(h, req, ids, theta, draws)
    return(out)
  }
  S <- length(draws %||% seq_len(h$S))
  out[ids] <- lapply(ids, function(b) matrix(NA_real_, S, length(lev), dimnames = list(NULL, lev)))
  code <- lapply(groups[ids], function(g) { k <- match(as.character(g), lev) - 1L; k[is.na(k)] <- -1L; k })
  .map_call(h$lib$groups, h$id, as.integer(ids - 1L), as.integer(draws - 1L), .map_threads(), lapply(req, `[[`, "Z"),
            lapply(req, function(r) r$a1 %||% numeric(0)), code, length(lev), out[ids])
  out
}
