# Argument validation, diagnostics and batch consistency checks -----------------

# ---- MCMC arguments ---------------------------------------------------------

.is_whole <- function(x) is.numeric(x) && length(x) == 1L && !is.na(x) && is.finite(x) && x == round(x)

# Validates sampler controls and returns them as integers. Errors name the argument.
.validate_mcmc_args <- function(chains, warmup, iter, thin, adapt_delta, max_treedepth) {
  bad <- character(0)
  if (!.is_whole(chains) || chains < 1) bad <- c(bad, "`chains` must be a whole number >= 1")
  if (!.is_whole(warmup) || warmup < 1) bad <- c(bad, "`warmup` must be a whole number >= 1")
  if (!.is_whole(iter) || iter < 2) bad <- c(bad, "`iter` must be a whole number >= 2")
  if (!.is_whole(thin) || thin < 1) bad <- c(bad, "`thin` must be a whole number >= 1")
  if (!is.numeric(adapt_delta) || length(adapt_delta) != 1L || is.na(adapt_delta) ||
      adapt_delta <= 0 || adapt_delta >= 1) {
    bad <- c(bad, "`adapt_delta` must be a single number strictly between 0 and 1")
  }
  if (!.is_whole(max_treedepth) || max_treedepth < 1 || max_treedepth > 15) {
    bad <- c(bad, "`max_treedepth` must be a whole number between 1 and 15")
  }
  if (length(bad)) stop(paste(bad, collapse = "\n"), call. = FALSE)
  chains <- as.integer(chains); warmup <- as.integer(warmup); iter <- as.integer(iter); thin <- as.integer(thin)
  if (iter <= warmup) stop("`iter` must be strictly greater than `warmup`.", call. = FALSE)
  post <- as.integer(floor((iter - warmup) / thin))
  if (post < 4L) stop("(iter - warmup) / thin must give at least 4 post-warmup draws per chain.", call. = FALSE)
  list(chains = chains, warmup = warmup, iter = iter, thin = thin,
       adapt_delta = as.numeric(adapt_delta), max_treedepth = as.integer(max_treedepth),
       post_per_chain = post)
}

.validate_flag <- function(x, name) {
  if (!is.logical(x) || length(x) != 1L || is.na(x)) stop("`", name, "` must be TRUE or FALSE.", call. = FALSE)
  x
}

.validate_theta <- function(theta) {
  if (!is.numeric(theta) || length(theta) != 1L || !is.finite(theta)) {
    stop("`theta` must be a single finite number.", call. = FALSE)
  }
  as.numeric(theta)
}

.validate_devices <- function(devices, single = FALSE) {
  if (is.null(devices)) return(NULL)
  if (is.character(devices)) {
    if (!single && identical(devices, "all")) return("all")
    stop(if (single) "`device` must be one 0-based CUDA device id." else
           "`devices` must be NULL, \"all\" or 0-based CUDA device ids.", call. = FALSE)
  }
  ok <- is.numeric(devices) && length(devices) >= 1L && !anyNA(devices) && all(is.finite(devices)) &&
    all(devices == round(devices)) && all(devices >= 0) && all(devices <= .Machine$integer.max)
  if (!ok) stop("`device(s)` must be finite non-negative whole numbers (0-based CUDA device ids).", call. = FALSE)
  if (single && length(devices) != 1L) stop("`device` must be a single device id.", call. = FALSE)
  if (anyDuplicated(devices)) stop("`devices` must not contain duplicates.", call. = FALSE)
  as.integer(devices)
}

# Device weights: NULL, or finite non-negative numbers, one per device, with a positive
# sum. Devices with weight 0 get no datasets (they are dropped before the run).
.validate_device_weights <- function(w, n) {
  if (is.null(w)) return(NULL)
  ok <- is.numeric(w) && length(w) == n && !anyNA(w) && all(is.finite(w)) && all(w >= 0) && sum(w) > 0
  if (!ok) stop("`device_weights` must be ", n, " finite non-negative number(s) with a positive sum.", call. = FALSE)
  as.numeric(w)
}

# Resolve the devices a run uses. NULL: the single fastest GPU (highest measured
# throughput in the tuning cache for this model shape if any, else the quick estimate
# of cuda_devices()). "all": every GPU. Otherwise the given ids, which must exist.
.resolve_devices <- function(devices, devs_df, shape = NULL) {
  devices <- .validate_devices(devices)
  if (is.null(devs_df) || !nrow(devs_df)) {
    if (is.null(devices) || identical(devices, "all")) return(0L)
    return(devices)
  }
  if (identical(devices, "all")) return(as.integer(devs_df$device_id))
  if (is.null(devices)) {
    speed <- devs_df$suggested_weight
    if (!is.null(shape) && !isFALSE(getOption("brmscuda.tune", TRUE))) {
      cache <- .tune_read()
      fps <- vapply(devs_df$name, function(nm) cache[[.tune_key(nm, shape)]]$fits_per_s %||% NA_real_, 0)
      if (!anyNA(fps)) speed <- fps
    }
    return(as.integer(devs_df$device_id[which.max(speed)]))
  }
  .check_devices_exist(devices, devs_df)
}

# Stops at ids that are not in `devs_df`. Nothing is checked if no GPU is listed.
.check_devices_exist <- function(devices, devs_df = tryCatch(cuda_devices(), error = function(e) NULL)) {
  if (is.null(devices)) return(NULL)
  miss <- if (NROW(devs_df)) setdiff(devices, devs_df$device_id)
  if (length(miss)) {
    stop("GPU(s) ", paste(miss, collapse = ", "), " not found; available: ",
         paste(devs_df$device_id, collapse = ", "), " (see cuda_devices()).", call. = FALSE)
  }
  devices
}

# Seeds are passed to the kernel as 32-bit integers. Arithmetic is done in doubles and
# wrapped into [0, 2^31 - 2] so a large base seed never overflows into NA.
.SEED_MOD <- 2147483647

.validate_seeds <- function(seeds, B) {
  if (!is.numeric(seeds) || !length(seeds) || anyNA(seeds) || any(!is.finite(seeds)) ||
      any(seeds != round(seeds))) {
    stop("`seed(s)` must be whole numbers.", call. = FALSE)
  }
  # Whole numbers beyond 2^53 are not exact in double precision (1e20 + 1 == 1e20), so
  # consecutive seeds would collide; reduce modulo first, then add the offsets.
  if (any(abs(seeds) > 2^53)) stop("`seed(s)` must be whole numbers between -2^53 and 2^53.", call. = FALSE)
  if (length(seeds) == 1L) {
    seeds <- ((as.numeric(seeds) %% .SEED_MOD) + seq_len(B) - 1) %% .SEED_MOD
  } else if (length(seeds) != B) {
    stop("`seeds` must have length 1 or length(data_list).", call. = FALSE)
  } else {
    seeds <- as.numeric(seeds) %% .SEED_MOD
  }
  as.integer(seeds)
}

# ---- Split-Rhat ---------------------------------------------------------------

# Rank-normalised split-Rhat (Vehtari et al. 2021), the maximum of the bulk and the
# folded (tail) versions, as posterior::rhat() computes it.
# `x` is an [iterations x chains] matrix. Returns NA when any draw is non-finite or the
# draws are all identical, and Inf when every chain is constant but the chains differ.
.rhat_rank <- function(x) .rhat_rank_arr(array(x, c(nrow(x), ncol(x), 1L)))

# Vectorised over parameters: `arr` is [iterations x chains x parameters]; returns one
# Rhat per parameter. All parameters are ranked by one radix sort on (parameter,
# value); tied values get their average rank, as rank(ties.method = "average").
.rhat_rank_arr <- function(arr) {
  dm <- dim(arr); n <- dm[1L]; C <- dm[2L]; P <- dm[3L]
  out <- rep(NA_real_, P)
  half <- n %/% 2L
  if (half < 2L || P < 1L) return(out)
  allx <- matrix(arr, nrow = n * C)
  L <- n * C
  ok <- colSums(!is.finite(allx)) == 0L
  if (!any(ok)) return(out)
  q <- which(ok); Q <- length(q)
  S <- 2L * half * C
  # xs[, k]: for each chain, its first half then its second half (the order of the
  # split chains does not matter for Rhat).
  sub <- arr[c(seq_len(half), (n - half + 1L):n), , q, drop = FALSE]  # [2 half x C x Q]
  xs <- matrix(sub, nrow = S)
  # Bulk z-scores. With an even number of iterations xs holds every draw, so its sort
  # also gives the medians and the constant check; otherwise sort all draws separately.
  zb <- .colzscore(xs, sorted = (S == L))
  srt <- if (S == L) attr(zb, "sorted") else .colsort(allx[, q, drop = FALSE])
  attr(zb, "sorted") <- NULL
  base <- (seq_len(Q) - 1L) * L
  nonconst <- srt[base + L] > srt[base + 1L]
  med <- (srt[base + (L + 1L) %/% 2L] + srt[base + L %/% 2L + 1L]) / 2
  rm(srt)
  basic <- function(Z) { # Z: [half x 2C x Q] -> Rhat per Q
    cm <- colMeans(Z)                                  # [2C x Q]
    dev2 <- (Z - rep(cm, each = half))^2
    w <- colMeans(colSums(dev2) / (half - 1))          # [Q]
    cmc <- cm - rep(colMeans(cm), each = 2L * C)
    b <- half * colSums(cmc * cmc) / (2L * C - 1L)
    r <- sqrt(((half - 1) / half * w + b / half) / w)
    # w is compared with a tolerance: on some platforms (macOS arm64) rounding leaves a
    # tiny positive within-chain variance for chains that are exactly constant.
    deg <- w <= 1e-12 * (w + b)
    r[deg] <- ifelse(b[deg] > 0, Inf, NA_real_)
    r
  }
  zf <- .colzscore(abs(xs - rep(med, each = S)))
  r <- pmax(basic(array(zb, c(half, 2L * C, Q))), basic(array(zf, c(half, 2L * C, Q))), na.rm = TRUE)
  r[!nonconst] <- NA_real_
  out[q] <- r
  out
}

# Sort each column of a matrix (one radix sort on column then value); returns the
# sorted values as a vector, column after column.
.colsort <- function(X) {
  col <- rep.int(seq_len(ncol(X)), rep.int(nrow(X), ncol(X)))
  X[order(col, X, method = "radix")]
}

# Normal scores of the column-wise average ranks: qnorm((rank - 3/8) / (S + 1/4)).
# Average ranks are multiples of 1/2, so qnorm is evaluated once per possible rank (a
# table of 2S values) rather than once per draw. With `sorted = TRUE` the column-wise
# sorted values are returned too, as attribute "sorted".
.colzscore <- function(X, sorted = FALSE) {
  S <- nrow(X); Q <- ncol(X)
  col <- rep.int(seq_len(Q), rep.int(S, Q))
  o <- order(col, X, method = "radix")
  sv <- X[o]
  tie <- c(FALSE, sv[-1L] == sv[-length(sv)] & col[-1L] == col[-length(col)])
  qtab <- stats::qnorm((seq_len(2L * S) / 2 - 3 / 8) / (S + 1 / 4))   # rank r -> qtab[2r]
  z <- numeric(S * Q)
  if (any(tie)) {
    # A run of equal values in a column gets the mean of its positions.
    pos2 <- 2L * rep.int(seq_len(S), Q)               # twice the rank within column
    starts <- which(!tie)
    lens <- diff(c(starts, length(sv) + 1L))
    z[o] <- qtab[rep.int(pos2[starts] + lens - 1L, lens)]
  } else {
    z[o] <- rep.int(qtab[2L * seq_len(S)], Q)
  }
  z <- matrix(z, S, Q)
  if (sorted) attr(z, "sorted") <- sv
  z
}

# Split-Rhat for [P x (n_iter * chains) x B] draws (NULL: the draws captured by the last
# run) in the compiled library, multithreaded; same values as .rhat_rank_arr(). Rows
# `exp_rows` (1-based range) are exp()-ed first. Returns a vector, P per dataset.
# options(brmscuda.rhat_threads = n) limits the threads (default: all).
.rhat_native <- function(src, P, n_iter, chains, B, exp_rows = integer(0)) {
  S <- 2L * (n_iter %/% 2L) * chains
  qtab <- stats::qnorm((seq_len(2L * S) / 2 - 3 / 8) / (S + 1 / 4))
  ex <- if (length(exp_rows)) as.integer(exp_rows) - 1L else c(-1L, -2L)
  nt <- as.integer(getOption("brmscuda.rhat_threads", 0L))
  r <- .Call(.BRMSCUDA_ENV$sym_rhat, if (is.null(src)) NULL else as.double(src),
             as.integer(c(P, n_iter, chains, B, nt)), ex, qtab)
  r[is.nan(r)] <- NA_real_
  r
}

# `draws` is [iterations x chains x parameters]. Returns the worst Rhat (NA if any is NA)
# and the parameter it belongs to.
.max_rhat <- function(draws, names = NULL) {
  r <- .rhat_rank_arr(draws)
  if (is.null(names)) names <- paste0("par", seq_along(r))
  if (anyNA(r)) {
    j <- which(is.na(r))[1L]
    return(list(max_rhat = NA_real_, worst = names[j]))
  }
  j <- which.max(r)
  list(max_rhat = r[j], worst = names[j])
}

# `r` is [parameters x datasets] of Rhat. Per dataset: the worst Rhat (NA if any is NA)
# and the parameter it belongs to.
.max_rhat_cols <- function(r, names) {
  r <- matrix(r, nrow = length(names))
  na <- is.na(r)
  has_na <- colSums(na) > 0L
  r0 <- r; r0[na] <- -Inf
  j <- max.col(t(r0), ties.method = "first")
  j_na <- max.col(t(na + 0), ties.method = "first")
  j[has_na] <- j_na[has_na]
  mx <- r0[cbind(j, seq_len(ncol(r)))]
  mx[has_na] <- NA_real_
  list(max_rhat = mx, worst = names[j])
}

# ---- Batch dataset checks -----------------------------------------------------

.model_vars <- function(formula, data) {
  f <- if (inherits(formula, "brmsformula")) formula$formula else formula
  v <- all.vars(f)
  intersect(v, names(data))
}

# Each dataset: a data.frame with rows and no missing values in model variables.
.check_dataset <- function(d, b, vars, what = "data_list") {
  if (!is.data.frame(d)) stop(sprintf("%s[[%d]] is not a data.frame.", what, b), call. = FALSE)
  if (nrow(d) < 1L) stop(sprintf("%s[[%d]] has no rows.", what, b), call. = FALSE)
  miss <- setdiff(vars, names(d))
  if (length(miss)) {
    stop(sprintf("%s[[%d]] lacks model variable(s): %s.", what, b, paste(miss, collapse = ", ")), call. = FALSE)
  }
  na_v <- vars[vapply(vars, function(v) anyNA(d[[v]]), logical(1))]
  if (length(na_v)) {
    stop(sprintf(paste0("%s[[%d]] has missing values in %s. brms would drop those rows; ",
                        "brmscuda requires complete data. Remove or impute them first."),
                 what, b, paste(na_v, collapse = ", ")), call. = FALSE)
  }
  num_v <- vars[vapply(vars, function(v) is.numeric(d[[v]]), logical(1))]
  inf_v <- num_v[vapply(num_v, function(v) any(!is.finite(d[[v]])), logical(1))]
  if (length(inf_v)) {
    stop(sprintf("%s[[%d]] has non-finite values in %s.", what, b, paste(inf_v, collapse = ", ")), call. = FALSE)
  }
  invisible(TRUE)
}

# Factor coding must match dataset 1: the same ordered/unordered type and the same
# contrasts (a contrasts() matrix or function name set on the factor). Otherwise a
# dataset's columns would carry the same names (e.g. b_g1, b_g2 under sum and helmert
# coding) but a different meaning.
.check_factor_coding <- function(data_list, vars, what = "data_list") {
  d1 <- data_list[[1L]]
  for (v in vars) {
    x1 <- d1[[v]]
    if (!is.factor(x1)) next
    ord1 <- is.ordered(x1); ct1 <- attr(x1, "contrasts")
    for (b in seq_along(data_list)[-1L]) {
      x <- data_list[[b]][[v]]
      if (!is.factor(x) || is.ordered(x) != ord1) {
        stop(sprintf("%s[[%d]]: `%s` is %s but %s in dataset 1; give every dataset the same factor type.",
                     what, b, v, if (!is.factor(x)) class(x)[1L] else if (is.ordered(x)) "an ordered factor" else
                       "an unordered factor", if (ord1) "an ordered factor" else "an unordered factor"), call. = FALSE)
      }
      if (!identical(attr(x, "contrasts"), ct1)) {
        stop(sprintf(paste0("%s[[%d]]: factor `%s` has different contrasts from dataset 1, so its ",
                            "coefficients would mean something different. Set the same contrasts() on every dataset."),
                     what, b, v), call. = FALSE)
      }
    }
  }
  invisible(TRUE)
}

# The kernel is configured once from dataset 1: every dataset's design must have the
# same columns, in the same order, with the same roles.
.check_signature <- function(des_b, p1, b) {
  why <- character(0)
  if (ncol(des_b$X) != p1$M) why <- c(why, sprintf("%d coefficient columns vs %d", ncol(des_b$X), p1$M))
  if (!is.null(des_b$col_names) && !identical(des_b$col_names, p1$col_names)) {
    d <- setdiff(union(des_b$col_names, p1$col_names), intersect(des_b$col_names, p1$col_names))
    why <- c(why, paste0("different design columns",
                         if (length(d)) paste0(" (", paste(utils::head(d, 6L), collapse = ", "), ")") else
                           " (same names, different order)"))
  }
  if (!is.null(des_b$col_group) && !identical(as.integer(des_b$col_group), as.integer(p1$col_group))) {
    why <- c(why, "different column roles (fixed / smooth / group / GP)")
  }
  if (!is.null(des_b$K_fixed) && des_b$K_fixed != p1$K_fixed) {
    why <- c(why, sprintf("%d fixed-effect columns vs %d", des_b$K_fixed, p1$K_fixed))
  }
  if (length(why)) {
    stop(sprintf(paste0("Dataset %d does not have the same model structure as dataset 1: %s. ",
                        "All datasets in a batch must give identical designs (e.g. the same factor ",
                        "levels and the same number of group levels)."), b, paste(why, collapse = "; ")),
         call. = FALSE)
  }
  if (!is.null(des_b$Y) && any(!is.finite(des_b$Y))) {
    stop(sprintf("Dataset %d has a non-finite response.", b), call. = FALSE)
  }
  invisible(TRUE)
}

# brms computes some default priors from the data: for gaussian models the Intercept
# (student_t(3, median(y), mad(y))) and the scales of sigma, sd, sds and sdgp
# (mad(y)); for poisson the Intercept (from log(y)) and, conservatively, sd, sds and
# sdgp (their scale is max(2.5, mad(log y))). bernoulli and binomial defaults are
# constants; GP lscale depends on predictor spacing in all families. (Checked against brms 2.23
# and 2.24.) brm_cuda_batch() configures the priors once, from dataset 1, so such a
# default would give every dataset dataset 1's prior -- not what brms would use.
# This is decided from the family and prior classes alone (deterministic); returns
# the default rows of those classes, or NULL.
.DATA_DEPENDENT_CLASSES <- list(
  "0" = character(0),                                         # bernoulli
  "1" = character(0),                                         # binomial
  "2" = c("Intercept", "sigma", "sd", "sds", "sdgp"),         # gaussian
  "3" = c("Intercept", "sd", "sds", "sdgp")                   # poisson
)

.data_dependent_defaults <- function(skel, family_info) {
  cls <- .DATA_DEPENDENT_CLASSES[[as.character(family_info$family_id)]]
  cls <- c(cls, "lscale")
  ps <- as.data.frame(brms::prior_summary(skel))
  hit <- ps$source == "default" & ps$class %in% cls & nzchar(ps$prior) & ps$prior != "(flat)"
  if (!any(hit)) return(NULL)
  data.frame(class = ps$class[hit], coef = ps$coef[hit], group = ps$group[hit],
             dataset1_prior = ps$prior[hit], stringsAsFactors = FALSE)
}

.stop_data_dependent <- function(dd) {
  ex <- sprintf("prior(%s, class = %s%s)", dd$dataset1_prior, dd$class,
                ifelse(nzchar(dd$coef), paste0(", coef = ", dd$coef), ""))
  stop("brms's default prior for class ", paste(unique(dd$class), collapse = ", "),
       " depends on the data, so under brms each dataset would get its own prior; ",
       "brm_cuda_batch() would silently apply dataset 1's to every dataset. ",
       "Set these priors explicitly, for example (dataset 1's defaults):\n  ",
       paste(unique(ex), collapse = "\n  "),
       "\nor pass check_default_priors = FALSE to use dataset 1's defaults for all datasets.",
       call. = FALSE)
}

.warn_data_dependent <- function(dd) {
  warning("check_default_priors = FALSE: dataset 1's data-dependent default prior(s) for class ",
          paste(unique(dd$class), collapse = ", "), " (",
          paste(unique(paste0(dd$class, " ~ ", dd$dataset1_prior)), collapse = "; "),
          ") are used for every dataset; brms would derive them from each dataset's data.",
          call. = FALSE)
}

# Newdata for a batch: NULL, one data.frame (shared) or a list of B data.frames with
# the same number of rows.
.normalise_newdata_list <- function(newdata_list, B) {
  if (is.null(newdata_list)) return(NULL)
  if (inherits(newdata_list, "data.frame")) newdata_list <- replicate(B, newdata_list, simplify = FALSE)
  if (!is.list(newdata_list) || length(newdata_list) != B) {
    stop("`newdata_list` must be one data.frame or a list of length(data_list) data.frames.", call. = FALSE)
  }
  ok <- vapply(newdata_list, is.data.frame, logical(1))
  if (!all(ok)) stop("`newdata_list[[", which(!ok)[1L], "]]` is not a data.frame.", call. = FALSE)
  G <- vapply(newdata_list, nrow, integer(1))
  if (any(G < 1L)) stop("`newdata_list[[", which(G < 1L)[1L], "]]` has no rows.", call. = FALSE)
  if (length(unique(G)) != 1L) {
    stop("All `newdata_list` data.frames must have the same number of rows (got ",
         paste(utils::head(unique(G), 5L), collapse = ", "), ").", call. = FALSE)
  }
  newdata_list
}
