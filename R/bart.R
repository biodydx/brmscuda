# BART for many datasets at once -------------------------------------------------
#
# Up to two predictor columns and 2048 rows are fitted by brmscuda_bart2.cu, which is
# compiled for the number of rows, everything else by brmscuda_bart.cu (both in
# inst/cuda/engine). The model and the moves are the same.

#' Bayesian additive regression trees on the GPU
#'
#' Fits the sum-of-trees model of Chipman, George and McCulloch (2010) to one or
#' many datasets at the same time: continuous outcomes with normal errors, or
#' binary outcomes with a probit link (Albert and Chib, 1993). Every chain of
#' every dataset runs in parallel, so this pays off for simulation studies.
#'
#' The priors and their defaults are those of the \pkg{dbarts} package: a node at
#' depth `d` splits with probability `base * (1 + d)^(-power)`; leaf values are
#' normal with standard deviation `0.5 / (k * sqrt(ntree))` on the scale of an
#' outcome with range 1 (`3 / (k * sqrt(ntree))` on the probit scale); and
#' `sigma^2` has a scaled inverse chi-squared prior that puts probability
#' `sigquant` below the residual variance of a linear regression. Trees have at
#' most four levels of splits. The default prior gives deeper trees a
#' probability of about 0.001.
#'
#' Predictors are cut at `numcut` equally spaced points between their minimum and
#' maximum; values up to a cut point go left.
#' Factors become one 0/1 column per level (one column for two levels).
#'
#' @param formula A formula such as `y ~ x1 + x2` or `y ~ .`. Only the variables
#'   matter: BART finds interactions and non-linear effects itself.
#' @param data A data frame, or a list of data frames with the same variables.
#' @param family `gaussian()` or `bernoulli("probit")`; `binomial("probit")` is
#'   also understood. A binary outcome is 0/1, logical, or a two-level factor.
#' @param newdata Optional data frame to predict for, used for every dataset, or
#'   a list with one data frame per dataset. All must have the same number of rows.
#' @param ntree,k,power,base,sigdf,sigquant,numcut Prior settings, see Details.
#' @param min_leaf Smallest number of observations in a leaf.
#' @param chains,iter,warmup,thin MCMC settings, as in [brms::brm()].
#' @param theta Optional threshold: `pr_exceed` is the posterior probability that
#'   the expected outcome is at least `theta`.
#' @param return_draws If `TRUE`, also return all posterior draws of the expected
#'   outcome. This needs a lot of memory for large batches. `"gpu"` keeps them on the
#'   GPU for [cuda_batch_epred()]; this needs a model with at most two predictor
#'   columns and 2048 rows per dataset.
#' @param seeds One seed (dataset `b` uses `seeds + b - 1`), or one per dataset.
#' @param devices GPUs to use (default: all). See [cuda_devices()].
#' @param device_weights Optional relative device speeds.
#' @return An object of class `brmscuda_bart`, a list with
#'   \describe{
#'     \item{fitted}{per dataset, a data frame with the posterior mean
#'       (`epred_mean`), standard deviation (`epred_sd`), split R-hat (`rhat`)
#'       and, with `theta`, `pr_exceed` of the expected outcome of each row}
#'     \item{predictions}{the same for `newdata`, or `NULL`}
#'     \item{sigma}{draws of the residual standard deviation, one matrix
#'       (draws x datasets), or `NULL` for binary outcomes}
#'     \item{diagnostics}{per dataset: size, largest R-hat, acceptance rate of the
#'       tree moves, mean number of leaves per tree}
#'     \item{draws, draws_new}{with `return_draws`, per dataset a matrix (draws x rows)}
#'     \item{gpu_ms}{time on the GPUs in milliseconds}
#'   }
#' @references Chipman, George and McCulloch (2010), Annals of Applied Statistics
#'   4(1), 266-298. Albert and Chib (1993), JASA 88(422), 669-679.
#' @examples
#' \dontrun{
#' sim <- function(i) {
#'   d <- data.frame(x1 = runif(300), x2 = runif(300))
#'   d$y <- sin(6 * d$x1) + (d$x2 > 0.5) + rnorm(300, 0, 0.3)
#'   d
#' }
#' fit <- bart_cuda(y ~ x1 + x2, lapply(1:500, sim))
#' fit$diagnostics
#' }
#' @export
bart_cuda <- function(
    formula, data, family = stats::gaussian(), newdata = NULL,
    ntree = 200L, k = 2, power = 2, base = 0.95, sigdf = 3, sigquant = 0.9,
    numcut = 100L, min_leaf = 1L,
    chains = 4L, iter = 1000L, warmup = floor(iter / 2), thin = 1L,
    theta = NULL, return_draws = FALSE, seeds = NA,
    devices = NULL, device_weights = NULL
) {
  dl <- if (is.data.frame(data)) list(data) else data
  if (!is.list(dl) || !length(dl) || !all(vapply(dl, is.data.frame, NA))) {
    stop("bart_cuda(): 'data' must be a data frame or a list of data frames", call. = FALSE)
  }
  dl <- lapply(dl, .plain_data)
  B <- length(dl)
  if (is.character(family)) family <- get(family, mode = "function")
  if (is.function(family)) family <- family()
  probit <- family$family %in% c("bernoulli", "binomial")
  if (!(probit && family$link == "probit") &&
      !(family$family == "gaussian" && family$link == "identity")) {
    stop("bart_cuda(): 'family' must be gaussian() or bernoulli(\"probit\")", call. = FALSE)
  }
  int1 <- function(x, nm, lo = 1L, hi = .Machine$integer.max) {
    if (!is.numeric(x) || length(x) != 1L || is.na(x) || x != round(x) || x < lo || x > hi) {
      stop("bart_cuda(): '", nm, "' must be a whole number from ", lo, " to ", hi, call. = FALSE)
    }
    as.integer(x)
  }
  pos1 <- function(x, nm, hi = Inf) {
    if (!is.numeric(x) || length(x) != 1L || is.na(x) || x <= 0 || x >= hi) {
      stop("bart_cuda(): '", nm, "' must be a number above 0",
           if (is.finite(hi)) paste(" and below", hi), call. = FALSE)
    }
    as.numeric(x)
  }
  ntree <- int1(ntree, "ntree", 1L, 5000L)
  numcut <- int1(numcut, "numcut", 1L, 254L)
  min_leaf <- int1(min_leaf, "min_leaf")
  chains <- int1(chains, "chains")
  thin <- int1(thin, "thin")
  iter <- int1(iter, "iter")
  warmup <- int1(warmup, "warmup", 0L)
  n_post <- (iter - warmup) %/% thin
  if (n_post < 1L) stop("bart_cuda(): no draws left after warmup and thinning", call. = FALSE)
  k <- pos1(k, "k")
  power <- pos1(power, "power")
  base <- pos1(base, "base", 1)
  sigdf <- pos1(sigdf, "sigdf")
  sigquant <- pos1(sigquant, "sigquant", 1)
  if (!is.null(theta)) {
    if (!is.numeric(theta) || length(theta) != 1L || is.na(theta) || (probit && (theta <= 0 || theta >= 1))) {
      stop("bart_cuda(): 'theta' must be one number", if (probit) " between 0 and 1", call. = FALSE)
    }
  }

  des <- .bart_design(formula, dl, newdata, probit)
  N <- des$N
  if (max(N) > 12000L) stop("bart_cuda(): at most 12000 rows per dataset are supported", call. = FALSE)
  if (des$P > 64L) stop("bart_cuda(): at most 64 predictor columns are supported (got ", des$P, ")", call. = FALSE)
  NM <- max(N)
  P <- des$P
  G <- des$G

  if (probit) {
    loc <- numeric(B)
    scl <- s2 <- rep(1, B)
    lambda <- numeric(B)
    leaf_sd <- 3 / (k * sqrt(ntree))
    y <- des$y
  } else {
    loc <- scl <- s2 <- numeric(B)
    y <- vector("list", B)
    for (b in seq_len(B)) {
      yb <- des$y[[b]]
      r <- range(yb)
      if (r[1L] == r[2L]) stop("bart_cuda(): the outcome of dataset ", b, " is constant", call. = FALSE)
      loc[b] <- mean(r)
      scl[b] <- r[2L] - r[1L]
      y[[b]] <- (yb - loc[b]) / scl[b]
      # residual variance of a linear regression, as in dbarts
      f <- stats::.lm.fit(cbind(1, des$X[[b]]), y[[b]])
      df <- N[b] - f$rank
      s2[b] <- if (df > 0L) sum(f$residuals^2) / df else 0
      if (s2[b] < 1e-12) s2[b] <- stats::var(y[[b]])
    }
    lambda <- s2 * stats::qchisq(1 - sigquant, sigdf) / sigdf
    leaf_sd <- 0.5 / (k * sqrt(ntree))
  }
  pad <- function(l, m) {
    # one column per variable, padded to the longest dataset
    if (all(N == NM)) return(unlist(l, use.names = FALSE))
    unlist(lapply(l, function(x) {
      x <- as.matrix(x)
      rbind(x, matrix(0, NM - nrow(x), ncol(x)))
    }), use.names = FALSE)
  }
  thr <- if (is.null(theta)) numeric(B) else if (probit) rep(stats::qnorm(theta), B) else (theta - loc) / scl
  devs <- .batch_devices(devices)
  w <- if (is.null(device_weights)) .brmscuda_device_weights(devs) else as.numeric(device_weights)
  if (length(w) != length(devs) || anyNA(w) || any(w <= 0)) {
    stop("bart_cuda(): 'device_weights' must be positive, one per device", call. = FALSE)
  }
  if (B == 1L && length(devs) > 1L) {
    i <- which.max(w)
    devs <- devs[i]
    w <- w[i]
  }
  W <- NM + G
  S <- as.numeric(chains) * n_post
  on_gpu <- identical(return_draws, "gpu")
  n_draw <- if (isTRUE(return_draws)) S * W * B else 0
  if (n_draw > .Machine$integer.max) {
    stop("bart_cuda(): too many draws to return at once; use 'thin', fewer datasets, ",
         "or return_draws = FALSE", call. = FALSE)
  }
  rows <- .bart_rows_per_lane(NM, P)
  if (on_gpu && is.null(rows)) {
    stop("bart_cuda(): return_draws = \"gpu\" needs at most two predictor columns and ",
         "2048 rows per dataset", call. = FALSE)
  }
  num <- as.double(c(leaf_sd, sigdf, base, power))
  seeds <- .brmscuda_dataset_seeds(seeds, B)
  handle <- NULL
  if (is.null(rows)) {
    r <- do.call(".C", list(
      .brmscuda_bart_symbol(),
      as.integer(c(B, chains, NM, G, P, ntree, probit, warmup, n_post, thin, min_leaf,
                   !is.null(theta), isTRUE(return_draws), numcut, length(devs))),
      num, as.integer(N), as.double(pad(des$X, P)),
      as.double(unlist(rep_len(des$XG, if (G) B else 0L), use.names = FALSE) %||% 0), as.double(pad(y, 1L)),
      as.double(loc), as.double(scl), as.double(lambda), as.double(s2), as.double(thr),
      seeds, as.integer(devs), as.double(w),
      mean = double(W * B), sd = double(W * B), exc = double(W * B), rhat = double(W * B),
      sigma = double(S * B), draws = double(max(n_draw, 1)), info = double(2 * B),
      ms = double(1L + length(devs)), status = integer(1L), msg = strrep(" ", 255L)))
    if (r$status != 0L) stop("bart_cuda(): ", trimws(r$msg), call. = FALSE)
  } else {
    lib <- .bart_library(rows, probit)
    .map_collect()
    r <- list(mean = double(W * B), sd = double(W * B), exc = double(W * B), rhat = double(W * B),
              sigma = double(S * B), info = double(2 * B), draws = double(n_draw),
              ms = double(1L + length(devs)))
    id <- integer(1L)
    by_column <- function(l) lapply(seq_len(P), function(j) rep_len(lapply(l, function(x) x[, j]), B))
    .map_call(lib$fit,
              as.integer(c(chains, NM, G, ntree, numcut, warmup, n_post, thin, min_leaf, !is.null(theta), on_gpu,
                           max(which(chains %% 1:8 == 0L)))),
              c(num, as.double(.map_launch_ms(300))),
              as.integer(N), by_column(des$X), if (G) by_column(des$XG) else list(), as.double(pad(y, 1L)),
              as.double(loc), as.double(scl), as.double(lambda), as.double(s2), as.double(thr),
              seeds, as.integer(devs), as.double(w),
              r$mean, r$sd, r$exc, r$rhat, r$sigma, r$info, r$draws, r$ms, id)
    if (on_gpu) handle <- .map_handle(lib, id, S)
  }

  dim(r$mean) <- dim(r$sd) <- dim(r$exc) <- dim(r$rhat) <- c(W, B)
  tab <- function(i, b) {
    d <- list(epred_mean = r$mean[i, b], epred_sd = r$sd[i, b])
    if (!is.null(theta)) d$pr_exceed <- r$exc[i, b]
    d$rhat <- r$rhat[i, b]
    structure(d, class = "data.frame", row.names = .set_row_names(length(i)))
  }
  gi <- NM + seq_len(G)
  dr <- if (isTRUE(return_draws)) array(r$draws, c(W, S, B))
  structure(list(
    B = B, formula = formula, family = family,
    fitted = lapply(seq_len(B), function(b) tab(seq_len(N[b]), b)),
    predictions = if (G) lapply(seq_len(B), function(b) tab(gi, b)),
    sigma = if (!probit) matrix(r$sigma, S, B),
    diagnostics = tibble::tibble(
      dataset_id = seq_len(B), N = N,
      max_rhat = suppressWarnings(apply(r$rhat, 2L, max, na.rm = TRUE)),
      accept = r$info[2L * seq_len(B) - 1L], mean_leaves = r$info[2L * seq_len(B)]),
    draws = if (!is.null(dr)) lapply(seq_len(B), function(b) t(matrix(dr[seq_len(N[b]), , b], N[b]))),
    draws_new = if (!is.null(dr) && G) lapply(seq_len(B), function(b) t(matrix(dr[gi, , b], G))),
    chains = chains, gpu_ms = r$ms[-1L], total_ms = r$ms[1L], devices = devs,
    predictor = if (on_gpu) list(handle = handle, columns = des$columns, theta = theta)
  ), class = "brmscuda_bart")
}

#' @export
print.brmscuda_bart <- function(x, ...) {
  d <- x$diagnostics
  cat("BART on the GPU: ", x$B, " dataset(s), ", x$family$family, " outcome, ",
      x$chains, " chains\n", sep = "")
  cat("Largest R-hat of a fitted value: median ", format(stats::median(d$max_rhat), digits = 3),
      ", maximum ", format(max(d$max_rhat), digits = 3), "\n", sep = "")
  cat("GPU time: ", format(max(x$gpu_ms) / 1000, digits = 3), " s\n", sep = "")
  invisible(x)
}

# Outcome and predictor columns of every dataset.
.bart_design <- function(formula, dl, newdata, probit) {
  bad <- function(...) stop("bart_cuda(): ", ..., call. = FALSE)
  if (!inherits(formula, "formula") || length(formula) != 3L) {
    bad("'formula' must be a formula with an outcome, such as y ~ x1 + x2")
  }
  B <- length(dl)
  tt <- stats::terms(formula, data = dl[[1L]])
  if (!is.null(attr(tt, "offset"))) bad("offsets are not supported")
  rhs <- vapply(as.list(attr(tt, "variables"))[-(1:2)], function(e) paste(deparse(e, 500L), collapse = " "), "")
  if (!length(rhs)) bad("the formula has no predictors")
  if (any(grepl("[|]", rhs))) bad("group-level terms are not supported; add the grouping factor as a predictor")
  yv <- as.list(attr(tt, "variables"))[[2L]]
  ex <- lapply(rhs, function(z) str2lang(z))
  plain <- vapply(ex, is.symbol, NA)
  env <- environment(formula) %||% parent.frame()
  get1 <- function(d, e) .bart_value(d, e, env)
  lev <- lapply(ex, function(e) {
    v <- get1(dl[[1L]], e)
    if (is.character(v)) sort(unique(unlist(lapply(dl, function(d) unique(get1(d, e)))))) else if (is.factor(v)) levels(v)
  })
  cols <- .bart_columns(ex, rhs, lev, env)
  X <- lapply(seq_len(B), function(b) cols(dl[[b]], paste("dataset", b)))
  P <- ncol(X[[1L]])
  if (any(vapply(X, ncol, 1L) != P)) bad("the datasets have different numbers of predictor columns")
  y1 <- get1(dl[[1L]], yv)
  y_lev <- if (is.factor(y1)) levels(y1)
  if (probit && !is.null(y_lev) && length(y_lev) != 2L) bad("a binary outcome needs exactly two levels")
  y <- lapply(seq_len(B), function(b) {
    v <- get1(dl[[b]], yv)
    if (!is.null(y_lev)) {
      if (!probit) bad("the outcome is not numeric")
      v <- match(as.character(v), y_lev) - 1
    }
    if (!is.numeric(v) && !is.logical(v)) bad("the outcome is not numeric")
    v <- as.double(v)
    if (length(v) != nrow(dl[[b]]) || length(v) < 2L) bad("dataset ", b, " needs at least two rows")
    if (!all(is.finite(v))) bad("the outcome of dataset ", b, " has missing or infinite values")
    if (probit && !all(v == 0 | v == 1)) bad("a binary outcome must be 0 or 1 (dataset ", b, ")")
    v
  })
  G <- 0L
  XG <- NULL
  if (!is.null(newdata)) {
    one <- is.data.frame(newdata)
    nl <- if (one) list(newdata) else newdata
    if (!one && length(nl) != B) bad("'newdata' needs one data frame per dataset")
    G <- unique(vapply(nl, nrow, 1L))
    if (length(G) != 1L || G < 1L) bad("all 'newdata' must have the same number of rows, at least one")
    XG <- lapply(nl, cols, lab = "'newdata'")   # one matrix if all datasets share it
  }
  list(X = X, y = y, N = vapply(y, length, 1L), P = P, G = as.integer(G), XG = XG, columns = cols)
}

.bart_value <- function(d, e, env) {
  if (is.symbol(e) && !is.null(d[[as.character(e)]])) d[[as.character(e)]] else eval(e, d, env)
}

# Function that turns a data frame into the matrix of predictor columns.
.bart_columns <- function(ex, rhs, lev, env) {
  force(list(ex, rhs, lev, env))
  function(d, lab) {
    bad <- function(...) stop("bart_cuda(): ", ..., call. = FALSE)
    n <- nrow(d)
    m <- lapply(seq_along(ex), function(i) {
      v <- .bart_value(d, ex[[i]], env)
      if (NROW(v) != n) bad("'", rhs[i], "' has the wrong length in ", lab)
      if (anyNA(v)) bad("missing values in '", rhs[i], "' of ", lab)
      if (is.null(lev[[i]])) {
        if (is.factor(v) || is.character(v)) bad("'", rhs[i], "' is not numeric in ", lab)
        if (is.matrix(v)) storage.mode(v) <- "double" else v <- as.double(v)
        if (!all(is.finite(v))) bad("values of '", rhs[i], "' in ", lab, " are not finite")
        return(v)
      }
      j <- match(as.character(v), lev[[i]])
      if (anyNA(j)) bad("'", rhs[i], "' has a level in ", lab, " that dataset 1 does not have")
      if (length(lev[[i]]) <= 2L) return(as.double(j == 2L))
      outer(j, seq_along(lev[[i]]), "==") + 0
    })
    if (length(m) == 1L) as.matrix(m[[1L]]) else do.call(cbind, m)
  }
}

# Rows per lane the fast engine is compiled for, or NULL if it does not take the model.
.bart_rows_per_lane <- function(n, P) {
  k <- c(4L, 6L, 8L, 10L, 12L, 16L, 20L, 24L, 32L, 48L, 64L)
  if (P <= 2L && n <= 2048L && getOption("brmscuda.bart_fast", TRUE)) k[32L * k >= n][1L]
}

.bart_library <- function(rows, probit) {
  .brmscuda_library(
    paste("bart", rows, probit, sep = "_"), "brmscuda_bart2_", c("fit", "predict", "groups", "free"),
    .brmscuda_cached_dll("brmscuda_bart2.cu", "BART for this number of rows", "brmscuda_host.cuh",
                         c("-fmad=false", paste0("-DBART_K=", rows), paste0("-DBART_PROBIT=", as.integer(probit)),
                           # fewer registers let more chains run at once, which is worth some spilling
                           if (.brmscuda_backend() == "hip") paste0("-DBART_VGPR=", getOption("brmscuda.bart_vgpr", if (rows <= 24L) 128L else 248L))
                           else paste0("-maxrregcount=", if (rows <= 16L) 72L else 128L))))
}

# cuda_batch_epred() for BART.
.bart_epred <- function(object, newdata_list, theta, groups, lev, draws) {
  p <- object$predictor
  h <- p$handle
  if (is.null(h$id)) stop("The draws of this fit are no longer on the GPU.", call. = FALSE)
  B <- object$B
  if (!is.null(groups)) {
    if (!is.null(newdata_list)) stop("Group averages of a BART fit are for the rows it was fitted to.", call. = FALSE)
    use <- draws %||% seq_len(h$S)
    out <- lapply(seq_len(B), function(b) matrix(NA_real_, length(use), length(lev), dimnames = list(NULL, lev)))
    code <- lapply(groups, function(g) { k <- match(as.character(g), lev) - 1L; k[is.na(k)] <- -1L; k })
    .map_call(h$lib$groups, h$id, as.integer(use - 1L), code, length(lev), out)
    return(out)
  }
  if (!is.null(draws)) stop("Predictions of a BART fit are for all draws; `draws` needs `groups`.", call. = FALSE)
  if (!is.null(theta) && !identical(as.numeric(theta), as.numeric(p$theta))) {
    stop("Predictions of a BART fit use the `theta` it was fitted with.", call. = FALSE)
  }
  tab <- function(m, e) tibble::new_tibble(c(list(epred_mean = m), if (!is.null(p$theta)) list(pr_exceed = e)), nrow = length(m))
  if (is.null(newdata_list)) return(lapply(object$fitted, function(f) tab(f$epred_mean, f$pr_exceed)))
  has <- which(vapply(newdata_list, NROW, 1L) > 0L)
  out <- vector("list", B)
  if (!length(has)) return(out)
  X <- lapply(newdata_list[has], p$columns, lab = "`newdata_list`")
  by_column <- lapply(seq_len(ncol(X[[1L]])), function(j) {
    x <- rep(list(numeric(0)), B)
    x[has] <- lapply(X, function(m) m[, j])
    x
  })
  mean <- lapply(by_column[[1L]], function(x) rep(NA_real_, length(x)))
  exceed <- lapply(mean, `+`, 0)
  .map_call(h$lib$predict, h$id, by_column, mean, exceed)
  out[has] <- Map(tab, mean[has], exceed[has])
  out
}

.brmscuda_bart_symbol <- function() {
  if (is.null(.BRMSCUDA_ENV$bart_symbol)) {
    dll <- dyn.load(.brmscuda_cached_dll("brmscuda_bart.cu", "the BART engine"))
    .BRMSCUDA_ENV$bart_symbol <- getNativeSymbolInfo("brmscuda_bart_run", dll)$address
  }
  .BRMSCUDA_ENV$bart_symbol
}
