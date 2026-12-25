# Predictions of a batch: mean and exceedance probability of the expected value --
#
# For models whose predictor is linear in known functions of the new data (fixed
# effects, s(), t2(), HSGPs), mu = invlink(W Z'): W are the draws of the weights,
# Z is the design of the new rows. The products run on the GPUs
# (inst/cuda/engine/brmscuda_predict.cu); small ones run in R.

.BATCH_LINKS <- c(identity = 0L, logit = 1L, log = 2L, probit = 3L, cloglog = 4L,
                  inverse = 5L, sqrt = 6L)

# TRUE for models whose expected value is invlink(W Z'); everything else goes
# through brms.
.batch_linear_epred_ok <- function(ctx) {
  ir1 <- ctx$ir1
  parts <- c("re", "mo", "ordinal", "categorical", "rate", "cens_trunc", "me", "mi",
             "mv", "nl", "mixture", "arma", "shrinkage")
  if (any(!vapply(ir1[parts], is.null, logical(1)))) return(FALSE)
  if (isTRUE(ir1$likelihood$has_offsets)) return(FALSE)
  if (!ir1$family$name %in% c("gaussian", "student", "bernoulli", "poisson",
                              "negbinomial", "geometric", "gamma", "exponential",
                              "weibull", "beta")) return(FALSE)
  if (!ir1$family$link %in% names(.BATCH_LINKS)) return(FALSE)
  if (is.null(ir1$smooth) && is.null(ir1$gp)) {
    # design functions that do not depend on the other rows
    rhs <- ctx$skel1$formula$formula[[3L]]
    safe <- c("+", "-", "*", ":", "^", "(", "I", "exp", "log", "sqrt", "abs", "/")
    return(all(setdiff(all.names(rhs), all.vars(rhs)) %in% safe))
  }
  if (ctx$use_ir || is.null(ctx$basis)) return(FALSE)
  all(vapply(ir1$gp$terms, function(g) isTRUE(g$is_hsgp) && g$Kgp == 1L, NA))
}

# Draws of the weights, S x P, in the column order of .lm_dense().
.batch_weights <- function(ir, X, p) {
  S <- nrow(X[[1L]])
  b0 <- if (isTRUE(ir$has_intercept)) {
    cst <- ir$constants[["Intercept"]]
    list(if (is.null(cst)) X$Intercept[, 1L] else rep(as.numeric(cst), S))
  }
  sm <- ir$smooth
  zs <- unlist(lapply(seq_along(sm$terms), function(i) lapply(seq_len(sm$terms[[i]]$nb), function(j)
    X[[sprintf("zs_%d_%d", i, j)]] * X[[paste0("sds_", i)]][, j])), recursive = FALSE)
  gp <- lapply(.lm_gps(ir), function(g) {
    w2 <- matrix(p$aux_d[g$aux_d_off + seq_len(g$size * g$Dgp)], g$Dgp)^2
    l <- X[[paste0("lscale_", g$term)]]
    if (ncol(l) == 1L && g$Dgp > 1L) l <- l[, rep(1L, g$Dgp), drop = FALSE]
    r <- l^2 %*% w2
    nu <- c(0, 3, 5, 1)[g$cov_code + 1L]
    sq <- if (nu == 0) exp(-0.25 * r) else (nu + r)^(-(g$Dgp + nu) / 4)
    X[[g$z]] * sq * (X[[paste0("sdgp_", g$term)]][, 1L] *
      sqrt(.brmscuda_spd_base(g$cov_code, g$Dgp) * apply(l, 1L, prod)))
  })
  W <- do.call(cbind, unname(c(b0, if (ir$Kc > 0L) list(X$b),
                               if (!is.null(sm) && sm$Ks > 0L) list(X$bs), zs, gp)))
  W %||% matrix(0, S, 0L)
}

# Design of new rows, as standata() output, for the weights above. The
# covariates are centred at the means of the training data.
.batch_design <- function(ir, sd, means_X) {
  sd$Y <- numeric(nrow(sd$X))
  p <- .batch_pack_sd(ir, sd, 1L)
  if (isTRUE(ir$has_intercept) && ir$Kc > 0L) {
    p$Xc <- sd$X[, -1L, drop = FALSE] - rep(means_X, each = nrow(sd$X))
  }
  .lm_dense(ir, p)
}

.batch_new_standata <- function(sk, nd) {
  suppressWarnings(suppressMessages(brms::standata(sk, newdata = nd, check_response = FALSE)))
}

.as_float <- function(Z) writeBin(as.numeric(Z), raw(), size = 4L)

# Columns of the design as the kernel reads them. Large product blocks (see
# .lm_tensor_plan()) are sent as their factors: column p is c1[p] * c2[p].
.batch_columns <- function(ir, p1 = NULL) {
  lay <- .lm_layout(ir)
  P <- lay$P_dense
  tens <- if (!is.null(p1)) .lm_tensor_plan(ir, lay, p1)
  full <- setdiff(seq_len(P), unlist(lapply(tens, function(b) b$o + seq_len(b$K1 * b$K2))))
  c1 <- c2 <- rep(-1L, P)
  c1[full] <- seq_along(full) - 1L
  n <- length(full)
  for (b in tens) {
    k <- b$o + seq_len(b$K1 * b$K2)
    c1[k] <- n + rep(seq_len(b$K1) - 1L, b$K2)
    c2[k] <- n + b$K1 + rep(seq_len(b$K2) - 1L, each = b$K1)
    n <- n + b$K1 + b$K2
  }
  list(c1 = c1, c2 = c2, n = as.integer(n), full = full, tens = tens)
}

# Single precision design in this form; NULL if a block is not a product.
.batch_compress <- function(A, cols) {
  if (!length(cols$tens)) return(.as_float(A))
  f <- lapply(cols$tens, function(b) .lm_factor(A[, b$o + seq_len(b$K1 * b$K2), drop = FALSE], b$K1))
  if (any(vapply(f, is.null, NA))) return(NULL)
  .as_float(do.call(cbind, c(list(A[, cols$full, drop = FALSE]), f)))
}

# One dataset of a model with a data-dependent basis; runs on the workers.
.batch_design_one <- function(ctx, job, b) {
  bs <- ctx$basis(job$data)
  sd <- ctx$new_standata(bs, job$newdata)
  if (is.null(sd)) {
    sk <- ctx$skel1
    sk[c("data", "basis")] <- bs[1:2]
    sd <- .batch_new_standata(sk, job$newdata)
  }
  .batch_compress(.batch_design(ctx$ir1, sd, job$means_X), ctx$cols)
}

.brmscuda_predict_symbol <- function() {
  if (is.null(.BRMSCUDA_ENV$predict_symbol)) {
    dll <- dyn.load(.brmscuda_cached_dll("brmscuda_predict.cu", "the prediction kernel"))
    .BRMSCUDA_ENV$predict_symbol <- getNativeSymbolInfo("brmscuda_predict_run", dll)$address
  }
  .BRMSCUDA_ENV$predict_symbol
}

# W: list of S x P matrices; Z: list of designs from .batch_compress().
.batch_expand <- function(z, cols, G) {
  z <- matrix(readBin(z, "numeric", G * cols$n, size = 4L), G, cols$n)
  z[, cols$c1 + 1L, drop = FALSE] * cbind(1, z)[, cols$c2 + 2L, drop = FALSE]
}

.batch_predict <- function(W, Z, cols, G, link, theta, devices) {
  B <- length(W)
  S <- nrow(W[[1L]])
  P <- ncol(W[[1L]])
  out <- if (P == 0L || as.numeric(S) * P * sum(G) < getOption("brmscuda.gpu_predict_min", 3e8)) {
    lapply(seq_len(B), function(b) {
      z <- .batch_expand(Z[[b]], cols, G[b])
      ep <- .batch_inv_link(link, tcrossprod(W[[b]], z))
      list(colMeans(ep), colMeans(ep >= theta))
    })
  } else {
    n <- sum(G)
    r <- do.call(".C", list(
      .brmscuda_predict_symbol(), as.integer(c(B, S, P, .BATCH_LINKS[[link]], length(devices), cols$n)),
      cols$c1, cols$c2,
      as.double(theta), as.integer(G), as.double(unlist(W, use.names = FALSE)),
      unlist(Z, use.names = FALSE), as.integer(devices),
      as.double(.brmscuda_device_weights(devices)), mean = double(n), exc = double(n),
      status = 0L, msg = strrep(" ", 255L), NAOK = TRUE))
    if (r$status != 0L) stop("brmscuda: prediction failed: ", trimws(r$msg), call. = FALSE)
    at <- cumsum(c(0, G))
    lapply(seq_len(B), function(b) list(r$mean[at[b] + seq_len(G[b])], r$exc[at[b] + seq_len(G[b])]))
  }
  lapply(out, function(o) tibble::tibble(epred_mean = o[[1L]], pr_exceed = o[[2L]]))
}

# Can the rows of all new data be put into one data frame?
.batch_same_columns <- function(nl) {
  sig <- function(d) lapply(d, function(x) list(class(x), levels(x), dim(x)[-1L]))
  s1 <- sig(nl[[1L]])
  all(vapply(nl, function(d) identical(sig(d), s1), NA))
}

# The fixed-effects design through model.matrix(), for numeric covariates; NULL
# unless it reproduces standata() on the first rows of `nd`.
.batch_model_matrix <- function(ctx, nd, std) {
  tryCatch({
    rhs <- ctx$skel1$formula$formula
    tm <- stats::delete.response(stats::terms(rhs))
    v <- all.vars(tm)
    fun <- function(d) {
      if (!all(vapply(d[v], function(x) is.numeric(x) && !anyNA(x), NA))) stop("not numeric")
      stats::model.matrix(tm, d)
    }
    d1 <- utils::head(nd, 50L)
    if (isTRUE(all.equal(unname(fun(d1)), unname(std(d1)), tolerance = 1e-14, check.attributes = FALSE)) &&
        all(vapply(ctx$skel1$data[v], is.numeric, NA))) fun
  }, error = function(e) NULL)
}

# Function of dataset ids that returns their designs, in the columns `ctx$cols`;
# an element is NULL if a block that should be a product is not one.
.batch_designs <- function(ctx, packed, data_list, newdata_list, shared_nd = FALSE) {
  ir1 <- ctx$ir1
  if (!is.null(ir1$smooth) || !is.null(ir1$gp)) {
    used <- function(d) d[intersect(names(d), union(ctx$vars, names(ctx$skel1$data)))]
    job <- function(b) list(data = used(data_list[[b]]), newdata = used(newdata_list[[b]]),
                            means_X = packed[[b]]$means_X)
    return(function(ids) .batch_lapply(ids, lapply(ids, job), .batch_design_one, ctx))
  }
  # one call for all rows: standata() is slow
  G <- vapply(newdata_list, NROW, 1L)
  has <- if (shared_nd) 1L else which(G > 0L)
  nd <- newdata_list[has]
  std <- function(d) .batch_new_standata(ctx$skel1, d)$X
  X <- vector("list", length(newdata_list))
  X[has] <- if (length(nd) < 2L || !.batch_same_columns(nd)) lapply(nd, std) else {
    mm <- .batch_model_matrix(ctx, nd[[1L]], std)
    all_nd <- do.call(rbind, unname(nd))
    a <- (if (!is.null(mm)) tryCatch(mm(all_nd), error = function(e) NULL)) %||% std(all_nd)
    at <- cumsum(c(0L, G[has]))
    lapply(seq_along(nd), function(i) a[at[i] + seq_len(G[has[i]]), , drop = FALSE])
  }
  function(ids) lapply(ids, function(b) .as_float({
    x <- X[[if (shared_nd) 1L else b]]
    if (isTRUE(ir1$has_intercept)) {
      x <- cbind(1, x[, -1L, drop = FALSE] - rep(as.numeric(packed[[b]]$means_X), each = nrow(x)))
    }
    x
  }))
}

# Datasets in groups whose weights and designs fit into memory together.
.batch_parts <- function(ids, S, P, G, n) {
  size <- cumsum(8 * S * P + 4 * as.numeric(G) * n)
  unname(split(ids, size %/% getOption("brmscuda.predict_chunk", 1e9)))
}

# Predictions of all datasets in `ids`, or NULL if the check against brms fails.
# draws_of(b) gives the constrained draws, check(b, rows) brms's expected values
# of the given draws. With `keep`, the draws of the weights are returned too.
.batch_linear_epred <- function(ctx, ids, packed, data_list, newdata_list, shared_nd, theta,
                                devices, S, draws_of, check, keep = FALSE) {
  ir1 <- ctx$ir1
  out <- list(predictions = vector("list", length(packed)))
  if (keep) out$weights <- out$predictions
  if (!length(ids)) return(out)
  ctx$template <- NULL
  link <- ir1$family$link
  w_of <- function(b) .batch_weights(ir1, draws_of(b), packed[[b]])
  if (is.null(newdata_list)) {
    out$predictions <- NULL
    out$weights[ids] <- lapply(ids, w_of)
    return(out)
  }
  G <- vapply(newdata_list, nrow, 1L)
  P <- .lm_layout(ir1)$P_dense
  ctx$cols <- .batch_columns(ir1)

  if (!is.null(ir1$smooth) || !is.null(ir1$gp)) {
    b <- ids[1L]
    rows <- unique(as.integer(round(seq(1, S, length.out = 3L))))
    z1 <- function() .batch_designs(ctx, packed, data_list, newdata_list)(b)[[1L]]
    full <- ctx$cols
    ctx$cols <- .batch_columns(ir1, packed[[1L]])
    Z <- z1()
    if (is.null(Z)) {
      ctx$cols <- full
      Z <- z1()
    }
    mine <- .batch_inv_link(link, tcrossprod(w_of(b)[rows, , drop = FALSE], .batch_expand(Z, ctx$cols, G[b])))
    ref <- check(b, rows)
    if (!identical(dim(mine), dim(ref)) || !isTRUE(max(abs(mine - ref)) <= 1e-4 * max(1, abs(ref)))) return(NULL)
  }

  z_of <- .batch_designs(ctx, packed, data_list, newdata_list, shared_nd)
  for (ii in .batch_parts(ids, S, P, G[ids], ctx$cols$n)) {
    Z <- z_of(ii)
    if (any(vapply(Z, is.null, NA))) return(NULL)
    W <- lapply(ii, w_of)
    if (keep) out$weights[ii] <- W
    out$predictions[ii] <- .batch_predict(W, Z, ctx$cols, G[ii], link, theta, devices)
  }
  out
}

#' Predictions and group averages from a fitted batch
#'
#' Computes posterior expected values for new rows of every dataset of a batch,
#' on the GPUs. With `groups` it returns, for every posterior draw, the average
#' expected value over the rows of a group, such as the response rate of the
#' patients inside and outside a selected subgroup.
#'
#' The model must be one that [brm_cuda_batch()] can predict on the GPU:
#' population-level terms, `s()`, `t2()` and HSGPs without group-level terms or
#' offsets. For [bart_cuda()] fits, `groups` are for the rows of the fit, and
#' predictions are averages over all draws, with the `theta` of the fit.
#'
#' @param object Result of [brm_cuda_batch()] with `return_weights = TRUE` or `"gpu"`,
#'   or of [bart_cuda()] with `return_draws = "gpu"`.
#' @param newdata_list List with one `data.frame` per dataset, or `NULL` for the
#'   rows each dataset was fitted to. Elements may be `NULL` to skip a dataset.
#' @param theta Threshold for `pr_exceed = Pr(epred >= theta | y)`.
#' @param groups Optional list with one vector per dataset that gives the group
#'   of every row. Rows with `NA` belong to no group.
#' @param devices CUDA device ids; by default the ones used for fitting. Draws that
#'   were left on a GPU are used there.
#' @param draws Optional indices of the posterior draws to use; by default all.
#' @return Without `groups`, a list with one data frame per dataset, with columns
#'   `epred_mean` and `pr_exceed`. With `groups`, a list with one matrix per
#'   dataset, draws in rows and groups in columns; groups without rows are `NA`.
#'   Datasets that were skipped or have no valid draws are `NULL`.
#' @examples
#' \dontrun{
#' fit <- brm_cuda_batch(y ~ s(x), data_list, return_weights = "gpu")
#' inside <- lapply(data_list, function(d) d$x > 0)
#' avg <- cuda_batch_epred(fit, groups = inside)
#' mean(avg[[1]][, "TRUE"] - avg[[1]][, "FALSE"] > 0)
#' }
#' @export
cuda_batch_epred <- function(object, newdata_list = NULL, theta = 0, groups = NULL, devices = NULL,
                             draws = NULL) {
  bart <- inherits(object, "brmscuda_bart")
  p <- if (bart || inherits(object, "brmscuda_batch")) object$predictor
  if (is.null(p)) {
    stop("`object` must be a brm_cuda_batch() result with `return_weights` of a model ",
         "that can be predicted on the GPU, or a bart_cuda() result with `return_draws = \"gpu\"`.",
         call. = FALSE)
  }
  B <- object$B
  if (is.data.frame(newdata_list)) newdata_list <- rep(list(newdata_list), B)
  if (!is.null(newdata_list) && length(newdata_list) != B) {
    stop("`newdata_list` must have one element per dataset (", B, ").", call. = FALSE)
  }
  rows <- if (!is.null(newdata_list)) vapply(newdata_list, NROW, 1L) else
    if (bart) object$diagnostics$N else vapply(p$packed, function(x) as.integer(x$N), 1L)
  lev <- NULL
  if (!is.null(groups)) {
    if (!is.list(groups) || length(groups) != B || any(lengths(groups) != rows)) {
      stop("`groups` must have one vector per dataset, with one value per row.", call. = FALSE)
    }
    lev <- lapply(groups, function(g) if (is.factor(g)) levels(g) else sort(unique(g)))
    lev <- as.character(if (all(vapply(groups, is.factor, NA))) unique(unlist(lev)) else sort(unique(unlist(lev))))
    if (!length(lev)) stop("`groups` contains no group.", call. = FALSE)
  }
  W <- object$weights
  if (is.array(W)) {
    W <- lapply(seq_len(B), function(b) {
      w <- matrix(W[, , b], dim(W)[1L])
      if (!anyNA(w)) w
    })
  }
  S <- p$handle$S %||% nrow(Filter(Negate(is.null), W)[[1L]])
  if (!is.null(draws)) {
    if (!is.numeric(draws) || !length(draws) || anyNA(draws) || any(draws < 1 | draws > S)) {
      stop("`draws` must be numbers between 1 and ", S, ".", call. = FALSE)
    }
    draws <- as.integer(draws)
    W <- lapply(W, function(w) if (!is.null(w)) w[draws, , drop = FALSE])
  }
  if (bart) return(.bart_epred(object, newdata_list, if (!missing(theta)) theta, groups, lev, draws))
  if (!is.null(p$handle)) return(.map_epred(object, newdata_list, theta, groups, lev, draws))

  ir <- p$ctx$ir1
  link <- ir$family$link
  devices <- if (is.null(devices)) p$devices else .check_devices_exist(devices)
  ids <- which(!vapply(W, is.null, NA) & rows > 0L)
  out <- vector("list", B)
  if (!length(ids)) return(out)
  S <- nrow(W[[ids[1L]]])
  P <- ncol(W[[ids[1L]]])
  ctx <- p$ctx
  full <- .batch_columns(ir)

  run <- function(cols) {
    ctx$cols <- cols
    z_of <- if (is.null(newdata_list)) {
      function(ii) lapply(p$packed[ii], function(x) .batch_compress(.lm_dense(ir, x), cols))
    } else .batch_designs(ctx, p$packed, p$data_list, newdata_list)
    for (ii in .batch_parts(ids, S, P, rows[ids], P)) {
      Z <- z_of(ii)
      if (any(vapply(Z, is.null, NA))) return(FALSE)
      if (is.null(groups)) {
        out[ii] <<- .batch_predict(W[ii], Z, cols, rows[ii], link, theta, devices)
        next
      }
      # Rows and draws change places: the average runs over the rows. Rows outside
      # the group get weight zero and so contribute invlink(0) each.
      A <- Map(function(z, n) .batch_expand(z, cols, n), Z, rows[ii])
      n_max <- max(rows[ii])
      Q <- lapply(W[ii], .as_float)
      for (b in ii) out[[b]] <<- matrix(NA_real_, S, length(lev), dimnames = list(NULL, lev))
      zero <- .batch_inv_link(link, 0)
      for (k in seq_along(lev)) {
        on <- lapply(groups[ii], function(g) which(as.character(g) == lev[k]))
        has <- which(lengths(on) > 0L)
        if (!length(has)) next
        X <- Map(function(a, i) rbind(a[i, , drop = FALSE], matrix(0, n_max - length(i), P)), A[has], on[has])
        r <- .batch_predict(X, Q[has], full, rep(S, length(has)), link, 0, devices)
        for (j in seq_along(has)) {
          n <- length(on[[has[j]]])
          out[[ii[has[j]]]][, k] <<- (n_max * r[[j]]$epred_mean - (n_max - n) * zero) / n
        }
      }
    }
    TRUE
  }
  fast <- if (is.null(ir$smooth) && is.null(ir$gp)) full else .batch_columns(ir, p$packed[[1L]])
  if (!run(fast) && !run(full)) stop("cuda_batch_epred(): could not build the design matrices.", call. = FALSE)
  out
}
