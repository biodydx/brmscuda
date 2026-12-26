# Batched fitting: one compiled model structure, many datasets ----------------

#' Fit a batch of independent datasets simultaneously across GPUs
#'
#' Compiles a `brms` model once and fits `B = length(data_list)` independent
#' datasets at the same time on one or more NVIDIA GPUs (one CUDA thread block
#' per chain). Intended for operating-characteristic simulations,
#' simulation-based calibration, bootstraps and multi-endpoint screening.
#'
#' All datasets share one model structure: the same design columns, factor
#' levels and numbers of group levels. The number of rows may differ. Rows with
#' missing values are dropped per dataset, as in [brms::brm()].
#'
#' @section Worker processes:
#' Large batches prepare their data on up to 12 CPU worker processes, set with
#' `options(brmscuda.prep_workers = n)`. The workers stay open until the R
#' session ends, so that later batches start faster; to stop them after every
#' use, set `options(brmscuda.keep_workers = FALSE)`.
#'
#' @section Fast engine for common models:
#' With `engine = "auto"`, a faster engine fits [brms::bernoulli()] models with `logit`
#' link, an intercept and the default `metric` and `precision`, if their predictor
#' consists of population-level terms and smooths (`s()`, `t2()`) with up to 65
#' coefficients (more for a single `t2()` of two covariates), or of one two-dimensional
#' `gp(x, y, k = , c = )` with any covariance function and `iso`. A Laplace fit of every dataset on
#' the CPU gives a change of variables after which NUTS needs far fewer steps; set its
#' threads with `options(brmscuda.fit_threads = n)`. The change is exact, so the
#' posterior is the same. One approximation is made for `gp()`: products of basis
#' functions with less than 0.3% of the amplitude of the GP are left out (0.1% for
#' covariance functions other than the default, and with `iso = FALSE`, or 0.3% where
#' more would not fit). How large `k` can be depends on `c`: for a Matern 5/2 kernel with
#' one length-scale on an NVIDIA GPU up to 40, 48, 57 and 64 for `c` = 1.25, 1.5, 2 and 3.
#' Larger ones use the general engine, which is slower.
#' `engine = "general"` uses the engine that fits all other models.
#'
#' @section Priors:
#' The compiled model contains the priors, so the whole batch uses the priors
#' resolved for the first dataset. Several `brms` default priors depend on the
#' response or, for `gp()`, on the covariates. If they would differ between the
#' datasets, `brm_cuda_batch()` stops and names them; set those priors with
#' `prior`, or pass `check_default_priors = FALSE` to use the defaults of
#' dataset 1 for all datasets (with a warning).
#'
#' @param formula A model formula or `brms::brmsformula` object shared across
#'   all datasets in `data_list`.
#' @param data_list Non-empty list of `data.frame` objects.
#' @param family Model family, any family supported by [brm_cuda()].
#' @param prior Optional `brmsprior` object created with `brms::prior()`.
#' @param newdata_list Optional list of `B` prediction `data.frame`s, or a single
#'   shared `data.frame` evaluated against every fitted dataset.
#' @param theta Numeric threshold for `pr_exceed = Pr(epred >= theta | y)`.
#' @param chains,warmup,iter,thin,adapt_delta,max_treedepth,fp32_gemv MCMC
#'   sampler controls (see [brm_cuda()]).
#' @param seeds Optional integer vector of length `B` (or scalar base seed). The
#'   draws of a dataset depend only on its seed, not on the batch it is in.
#' @param devices Optional integer vector of CUDA device ids as listed by
#'   [cuda_devices()] (default: all GPUs).
#' @param device_weights Optional numeric vector of relative device speeds.
#' @param metric Mass-matrix geometry: `"diag_e"` (default) or `"dense_e"`
#'   (`D <= 64`).
#' @param return_weights Keep what [cuda_batch_epred()] needs for further
#'   predictions? `TRUE` returns the draws of the coefficients of all design columns
#'   (`weights`, an array `[draw x coefficient x dataset]`; `"Intercept"` is the
#'   intercept at the means of the covariates, as in brms). `"gpu"` leaves the draws on
#'   the GPUs until the result is garbage collected, which is much faster and takes
#'   no memory in R; models that the fast engine does not support return `weights`.
#' @param return_draws Logical; if `TRUE`, keeps the per-dataset draws
#'   (`draws`, constrained scale, and `draws_q`, unconstrained scale).
#' @param engine Backend selection: `"auto"` (default), `"general"`, or `"legacy"`.
#'   See the section on common models.
#' @param check_default_priors Logical; stop (`TRUE`, default) or warn (`FALSE`)
#'   when data-dependent default priors differ between datasets.
#' @param fallback For models the GPU engines do not support: `"stan"` (default)
#'   compiles the Stan model once and fits the datasets on the CPU, `"error"`
#'   stops.
#' @param precision `"auto"` (default) or `"double"`, see [brm_cuda()].
#' @param diagnostics Which parameters `max_rhat` covers with `engine = "legacy"`:
#'   `"full"` all of them, `"summary"` the intercept, the scales and the first
#'   coefficients, `"auto"` (default) all unless that needs more than about 400 MB.
#'   The other engines always check all parameters.
#' @return An object of class `"brmscuda_batch"` with `diagnostics` (one row per
#'   dataset: `max_rhat`, `n_divergent`, `mean_leapfrogs`, `init_fail`, the
#'   number of chains that found no valid starting point), optional
#'   `predictions` (per dataset `epred_mean` and `pr_exceed`; with a `category`
#'   or `response` column for ordinal, categorical and multivariate models), and
#'   `gpu_ms`, the busy time of each GPU. `max_rhat` is `NaN` for datasets with
#'   non-finite draws.
#' @export
brm_cuda_batch <- function(
    formula,
    data_list,
    family = NULL,
    prior = NULL,
    newdata_list = NULL,
    theta = 0.0,
    chains = 3L,
    warmup = floor(iter / 2),
    iter = 1200L,
    thin = 1L,
    adapt_delta = 0.95,
    max_treedepth = 12L,
    fp32_gemv = FALSE,
    seeds = 1000L,
    devices = NULL,
    device_weights = NULL,
    metric = c("diag_e", "dense_e"),
    return_weights = FALSE,
    return_draws = FALSE,
    engine = c("auto", "general", "legacy"),
    check_default_priors = TRUE,
    fallback = c("stan", "error"),
    precision = c("auto", "double"),
    diagnostics = c("auto", "full", "summary")
) {
  precision <- match.arg(precision)
  diagnostics <- match.arg(diagnostics)
  engine <- match.arg(engine)
  if (engine != "legacy") {
    if (identical(fp32_gemv, "fp64")) precision <- "double"
    fp32_gemv <- .precision_code(fp32_gemv) == 1L
  }
  mc <- .validate_mcmc_args(chains, warmup, iter, thin, adapt_delta, max_treedepth)
  theta <- .validate_theta(theta)
  check_default_priors <- .validate_flag(check_default_priors, "check_default_priors")
  return_draws <- .validate_flag(return_draws, "return_draws")
  if (!identical(return_weights, "gpu") && (length(return_weights) != 1L || is.na(return_weights) ||
                                            !is.logical(return_weights))) {
    stop("`return_weights` must be TRUE, FALSE or \"gpu\".", call. = FALSE)
  }
  devices <- .validate_devices(devices)
  if (identical(devices, "all")) devices <- NULL
  .check_devices_exist(devices)
  if (!is.null(devices)) device_weights <- .validate_device_weights(device_weights, length(devices))
  if (any(device_weights == 0) && length(device_weights) == length(devices)) {
    devices <- devices[device_weights > 0]
    device_weights <- device_weights[device_weights > 0]
  }
  metric <- match.arg(metric)
  fallback <- match.arg(fallback)
  if (!is.list(data_list) || inherits(data_list, "data.frame") || length(data_list) < 1L ||
      !all(vapply(data_list, is.data.frame, logical(1)))) {
    stop("`data_list` must be a non-empty list of data.frames.", call. = FALSE)
  }
  data_list <- lapply(data_list, .plain_data)
  family <- .model_family(formula, data_list[[1L]], family, "brm_cuda_batch")
  formula <- .batch_slim_formula(formula)
  B <- length(data_list)
  chains <- mc$chains
  warmup <- mc$warmup
  iter <- mc$iter
  thin <- mc$thin
  adapt_delta <- mc$adapt_delta
  max_treedepth <- mc$max_treedepth
  post_per_chain <- mc$post_per_chain
  if (!length(seeds) %in% c(1L, B)) {
    stop("`seeds` must have length 1 or length(data_list).", call. = FALSE)
  }
  seeds <- .brmscuda_dataset_seeds(seeds, B)

  has_nd <- !is.null(newdata_list)
  shared_nd_df <- has_nd && inherits(newdata_list, "data.frame")
  if (shared_nd_df) {
    newdata_list <- rep(list(.plain_data(newdata_list)), B)
  } else if (has_nd && length(newdata_list) != B) {
    stop("`newdata_list` must be one data.frame or a list of length(data_list).",
         call. = FALSE)
  } else if (has_nd) {
    newdata_list <- lapply(newdata_list, function(d) if (is.null(d)) NULL else .plain_data(d))
  }

  if (engine == "auto" && metric == "diag_e" && precision == "auto" && !isTRUE(fp32_gemv) &&
      min(chains, warmup, post_per_chain, thin) > 0L) {
    cx <- .map_context(formula, family, prior, data_list[[1L]])
    if (!is.null(cx)) {
      .batch_check_default_priors(cx$ctx$skel1, data_list, formula, family,
                                  stop_on_diff = isTRUE(check_default_priors))
      dw <- .brmscuda_devices_and_weights(.batch_devices(devices), device_weights)
      res <- tryCatch(.map_batch(cx, data_list, if (has_nd) newdata_list, theta, chains, warmup,
                                 post_per_chain, thin, adapt_delta, max_treedepth, seeds, dw$devices,
                                 dw$weights, return_weights, isTRUE(return_draws)),
                      error = function(e) {
                        warning("brm_cuda_batch(): the fast engine failed (", conditionMessage(e),
                                "); using the general one.", call. = FALSE)
                      })
      if (inherits(res, "brmscuda_batch")) return(.batch_finish(res))
    }
  }
  keep_weights <- !isFALSE(return_weights)

  if (engine %in% c("auto", "general")) {
    chk <- tryCatch(
      brmscuda_check(formula = formula, data = data_list[[1L]],
                     family = family, prior = prior,
                     fp32_gemv = isTRUE(fp32_gemv)),
      error = function(e) list(supported = FALSE, reasons = conditionMessage(e), ir = NULL)
    )
    if (isTRUE(chk$supported)) {
      ir1 <- chk$ir
      skel1 <- .brms_empty(formula, data = data_list[[1L]], family = family, prior = prior)
      .batch_check_default_priors(skel1, data_list, formula, family,
                                  stop_on_diff = isTRUE(check_default_priors))
      ctx <- .batch_context(formula, family, prior, ir1, skel1, data_list[[1L]],
                            isTRUE(fp32_gemv))
      packed <- .batch_pack_all(ctx, data_list)
      bsamp <- brmscuda_sample_batch(
        ir = ir1,
        packed = packed,
        chains = chains,
        warmup = warmup,
        draws = post_per_chain,
        thin = thin,
        adapt_delta = adapt_delta,
        max_treedepth = max_treedepth,
        seeds = seeds,
        devices = .batch_devices(devices),
        device_weights = device_weights,
        metric = metric,
        summary_only = !isTRUE(return_draws) && !keep_weights && !has_nd,
        precision = precision,
        quiet = TRUE
      )
      res <- .batch_collect(ctx, bsamp, packed, data_list,
                            if (has_nd) newdata_list, shared_nd_df, theta,
                            isTRUE(return_draws), chains, post_per_chain,
                            .batch_devices(devices), keep_weights)
      return(.batch_finish(structure(
        list(
          B = B,
          formula = skel1$formula,
          family = skel1$family,
          diagnostics = res$diagnostics,
          predictions = res$predictions,
          weights = res$weights,
          predictor = res$predictor,
          draws = res$draws,
          draws_q = if (isTRUE(return_draws)) bsamp$draws_q else NULL,
          means_X_list = lapply(packed, function(p) p$means_X),
          ir = ir1,
          gpu_ms = bsamp$gpu_ms,
          devices = bsamp$meta$devices,
          backend = "cuda"
        ),
        class = "brmscuda_batch"
      )))
    }
    feat <- .fallback_reasons(chk$reasons)
    if (identical(fallback, "error")) {
      stop("brm_cuda_batch(): unsupported feature(s): ", feat, call. = FALSE)
    }
    message("brm_cuda_batch(): unsupported feature(s): ", feat,
            ". Falling back to Stan (brms::brm()) for all ", B, " datasets.")
    return(.batch_finish(.batch_stan(formula, data_list, family, prior, newdata_list, theta,
                       chains, warmup, iter, thin, adapt_delta, max_treedepth,
                       seeds, isTRUE(return_draws), isTRUE(check_default_priors))))
  }

  .batch_kernel01(formula, data_list, family = family, prior = prior, newdata_list = newdata_list,
                  theta = theta, chains = chains, warmup = warmup, iter = iter, thin = thin,
                  adapt_delta = adapt_delta, max_treedepth = max_treedepth, fp32_gemv = fp32_gemv,
                  seeds = seeds, devices = devices %||% "all", device_weights = device_weights,
                  return_weights = keep_weights, diagnostics = diagnostics,
                  check_default_priors = isTRUE(check_default_priors))
}

# Results of a batch in their final form: predictions can be read per dataset
# (`[[b]]`) or as matrices (`$epred_mean`), weights are one array.
.batch_finish <- function(res) {
  if (!is.null(res$predictions)) class(res$predictions) <- "brmscuda_predictions"
  if (!is.null(res$weights)) res$weights <- .weights_array(res$weights, res$ir)
  .batch_warn_failed(res)
}

# [draw x coefficient x dataset]; NA for datasets without draws.
.weights_array <- function(W, ir) {
  ok <- which(!vapply(W, is.null, NA))
  if (!length(ok)) return(NULL)
  dm <- dim(W[[ok[1L]]])
  out <- array(NA_real_, c(dm, length(W)))
  for (b in ok) out[, , b] <- W[[b]]
  nm <- .weight_names(ir)
  if (length(nm) == dm[2L]) dimnames(out) <- list(NULL, nm, NULL)
  out
}

.weight_names <- function(ir) {
  qn <- .q_names(ir)
  nm <- qn$names[qn$order]
  nm <- nm[!grepl("^(log|free)_", nm)]
  if (isTRUE(ir$has_intercept)) union("Intercept", nm) else nm
}

# The matrices of version 0.1, [dataset x row of the new data].
#' @export
`$.brmscuda_predictions` <- function(x, name) {
  if (!name %in% c("epred_mean", "pr_exceed")) return(unclass(x)[[name]])
  x <- unclass(x)
  n <- vapply(x, NROW, 1L)
  has <- n > 0L
  if (!any(has)) return(NULL)
  if (length(unique(n[has])) > 1L) {
    stop("The datasets have different numbers of new rows; use `predictions[[b]]$", name, "`.", call. = FALSE)
  }
  out <- matrix(NA_real_, length(x), n[has][1L])
  for (b in which(has)) out[b, ] <- x[[b]][[name]]
  out
}

#' @export
print.brmscuda_predictions <- function(x, ...) {
  print(unclass(x), ...)
  invisible(x)
}

.batch_warn_failed <- function(res) {
  n_bad <- sum(res$diagnostics$init_fail > 0L)
  if (n_bad) {
    warning("brm_cuda_batch(): ", n_bad, " of ", res$B, " dataset(s) have chains ",
            "that found no valid starting point; see `diagnostics$init_fail`. ",
            "Their results are not usable.", call. = FALSE)
  }
  res
}

.batch_devices <- function(devices) {
  if (!is.null(devices)) return(.check_devices_exist(as.integer(devices)))
  d <- cuda_devices()$device_id
  if (length(d)) d else 0L
}

# ---- data-dependent default priors ------------------------------------------

# brms default priors that depend on the data: student_t(3, <median>, <mad>) on
# the scale of the link, and the inverse-gamma priors of gp() length scales.
.batch_response_prior <- function(y, link) {
  if (is.factor(y) || is.character(y) || is.logical(y)) return(c(NA_real_, NA_real_))
  y <- as.numeric(y)
  y <- y[!is.na(y)]
  if (link %in% c("log", "inverse", "1/mu^2")) y[y == 0] <- 0.1
  yl <- suppressWarnings(switch(link, identity = y, log = log(y), inverse = 1 / y,
                                sqrt = sqrt(y), `1/mu^2` = 1 / y^2, NULL))
  if (is.null(yl)) return(c(NA_real_, NA_real_))
  loc <- round(stats::median(yl), 1)
  sc <- round(stats::mad(yl), 1)
  c(if (is.finite(loc)) loc else 0, if (is.finite(sc)) max(2.5, sc) else 2.5)
}

.batch_check_default_priors <- function(skel1, data_list, formula, family,
                                        stop_on_diff = TRUE) {
  B <- length(data_list)
  if (B < 2L) return(invisible(NULL))
  pr <- as.data.frame(skel1$prior)
  pr <- pr[pr$source == "default" & nzchar(pr$prior), , drop = FALSE]
  is_t <- grepl("^student_t\\(", pr$prior)
  is_gp <- pr$class == "lscale" & grepl("^inv_gamma\\(", pr$prior)
  pr <- pr[is_t | is_gp, , drop = FALSE]
  if (!nrow(pr)) return(invisible(NULL))
  key <- function(p) paste(p$class, p$coef, p$group, p$resp, p$dpar, p$nlpar, sep = "\r")

  differs <- NULL
  if (!any(pr$class == "lscale") && !inherits(skel1$formula, "mvbrmsformula")) {
    ff <- skel1$formula$formula
    y_sym <- if (length(ff) == 3L) ff[[2L]] else NULL
    if (is.call(y_sym) && identical(y_sym[[1L]], as.name("|"))) y_sym <- y_sym[[2L]]
    fam <- skel1$family$family
    link <- skel1$family$link
    if (fam %in% c("lognormal", "hurdle_lognormal", "shifted_lognormal")) link <- "log"
    if (all(pr$prior == "student_t(3, 0, 2.5)") &&
        !link %in% c("identity", "log", "inverse", "sqrt", "1/mu^2")) {
      return(invisible(NULL))
    }
    if (is.symbol(y_sym)) {
      # Quick replica of the brms rule, trusted only if it reproduces every
      # default of dataset 1 exactly.
      y_nm <- as.character(y_sym)
      is_int <- pr$class == "Intercept" & !nzchar(pr$dpar)
      mk <- function(ls) ifelse(
        is_int, sprintf("student_t(3, %s, %s)", format(ls[1L]), format(ls[2L])),
        sprintf("student_t(3, 0, %s)", format(ls[2L])))
      ls1 <- .batch_response_prior(data_list[[1L]][[y_nm]], link)
      if (!anyNA(ls1) && identical(mk(ls1), pr$prior)) {
        ls_all <- vapply(data_list, function(d) .batch_response_prior(d[[y_nm]], link),
                         numeric(2))
        d_loc <- !all(ls_all[1L, ] %in% ls1[1L])
        d_sc <- !all(ls_all[2L, ] %in% ls1[2L])
        differs <- pr[d_sc | (d_loc & is_int), , drop = FALSE]
      }
    }
  }
  if (is.null(differs)) {
    hit <- rep(FALSE, nrow(pr))
    # The default prior of a length-scale depends on the predictors only, so a
    # dataset that shares them with dataset 1 has the same one. The response
    # still matters for the other defaults.
    vars <- intersect(all.vars(skel1$formula$formula), names(data_list[[1L]]))
    resp <- if (length(skel1$formula$formula) == 3L) all.vars(skel1$formula$formula[[2L]])
    if (all(pr$class == "lscale")) vars <- setdiff(vars, resp)
    if (length(skel1$formula$pforms) || inherits(skel1$formula, "mvbrmsformula")) vars <- NULL
    x1 <- if (length(vars)) as.list(data_list[[1L]][vars])
    for (b in seq.int(2L, B)) {
      if (!is.null(x1) && identical(as.list(data_list[[b]][vars]), x1)) next
      pb <- as.data.frame(suppressMessages(suppressWarnings(
        brms::default_prior(formula, data = data_list[[b]], family = family))))
      pb_s <- pb$prior[match(key(pr), key(pb))]
      hit <- hit | (!is.na(pb_s) & pb_s != pr$prior)
      if (all(hit)) break
    }
    differs <- pr[hit, , drop = FALSE]
  }
  if (!nrow(differs)) return(invisible(NULL))
  lab <- unique(paste0(differs$class,
                       ifelse(nzchar(differs$dpar), paste0(" (", differs$dpar, ")"), ""),
                       " ~ ", differs$prior))
  msg <- paste0("brm_cuda_batch(): these brms default priors depend on the data and ",
                "differ between the datasets (values for dataset 1): ",
                paste(lab, collapse = "; "), ". ")
  if (stop_on_diff) {
    stop(msg, "Set them with `prior`, or use `check_default_priors = FALSE` to ",
         "apply the priors of dataset 1 to every dataset.", call. = FALSE)
  }
  warning(msg, "The priors of dataset 1 are used for every dataset.", call. = FALSE)
  invisible(NULL)
}

# ---- dataset packing ---------------------------------------------------------

.batch_pack_ir <- function(ir_obj) {
  re_J <- re_Z <- re_Jby <- NULL
  if (!is.null(ir_obj$re)) {
    re_J <- lapply(seq_len(ir_obj$re$T), function(t) ir_obj$re[[sprintf("J_%d", t)]])
    re_Z <- lapply(seq_len(ir_obj$re$T), function(t) ir_obj$re[[sprintf("Z_%d", t)]])
    re_Jby <- ir_obj$re$Jby_t
  }
  list(
    N = as.integer(ir_obj$data$N),
    Xc = ir_obj$data$Xc,
    means_X = ir_obj$data$means_X,
    Y = ir_obj$data$Y,
    trials = ir_obj$data$trials,
    offsets = ir_obj$data$offsets,
    weights = ir_obj$data$weights,
    re_J = re_J, re_Z = re_Z, re_Jby = re_Jby,
    obs_d = ir_obj$data$obs_d, obs_i = ir_obj$data$obs_i,
    aux_d = ir_obj$data$aux_d, aux_i = ir_obj$data$aux_i
  )
}

# Packs brms::standata() output into the engine layout of the template IR.
.batch_pack_sd <- function(ir1, sd_b, b_idx) {
  X_b <- sd_b$X
  N_b <- nrow(X_b)
  if (!is.null(ir1$categorical)) {
    N_b <- as.integer(sd_b$N)
    means_b <- numeric(0)
    Xc_b <- matrix(numeric(0), nrow = N_b, ncol = 0L)
  } else if (!is.null(ir1$ordinal)) {
    Kc_b <- as.integer(sd_b$Kc)
    if (Kc_b != ir1$Kc) {
      stop("Dataset ", b_idx, " Kc=", Kc_b, " differs from dataset 1 Kc=", ir1$Kc, call. = FALSE)
    }
    means_b <- if (Kc_b > 0L) colMeans(X_b) else numeric(0)
    Xc_b <- if (Kc_b > 0L) {
      X_b - matrix(means_b, nrow = N_b, ncol = Kc_b, byrow = TRUE)
    } else {
      matrix(numeric(0), nrow = N_b, ncol = 0L)
    }
  } else if (ir1$has_intercept) {
    Kc_b <- as.integer(sd_b$Kc)
    if (Kc_b != ir1$Kc) {
      stop("Dataset ", b_idx, " Kc=", Kc_b, " differs from dataset 1 Kc=", ir1$Kc, call. = FALSE)
    }
    means_b <- if (Kc_b > 0L) colMeans(X_b[, -1, drop = FALSE]) else numeric(0)
    Xc_b <- if (Kc_b > 0L) {
      X_b[, -1, drop = FALSE] - matrix(means_b, nrow = N_b, ncol = Kc_b, byrow = TRUE)
    } else {
      matrix(numeric(0), nrow = N_b, ncol = 0L)
    }
  } else {
    if (as.integer(sd_b$K) != ir1$K) {
      stop("Dataset ", b_idx, " K=", sd_b$K, " differs from dataset 1 K=", ir1$K, call. = FALSE)
    }
    means_b <- numeric(0)
    Xc_b <- X_b
  }
  storage.mode(Xc_b) <- "double"
  re_J <- re_Z <- re_Jby <- NULL
  if (!is.null(ir1$re)) {
    re_J <- vector("list", ir1$re$T)
    re_Z <- vector("list", ir1$re$T)
    re_Jby <- vector("list", ir1$re$T)
    for (t in seq_len(ir1$re$T)) {
      Nt_b <- as.integer(sd_b[[sprintf("N_%d", t)]])
      Mt_b <- as.integer(sd_b[[sprintf("M_%d", t)]])
      if (Nt_b != ir1$re[[sprintf("N_%d", t)]] || Mt_b != ir1$re[[sprintf("M_%d", t)]]) {
        stop("Dataset ", b_idx, " RE term ", t, " dims differ from dataset 1", call. = FALSE)
      }
      if (!is.null(ir1$re$mm_K) && ir1$re$mm_K[t] > 0L) {
        re_J[[t]] <- rep(1L, N_b)
        re_Z[[t]] <- numeric(Mt_b * N_b)
      } else {
        re_J[[t]] <- as.integer(sd_b[[sprintf("J_%d", t)]])
        dp_nms <- if (!is.null(ir1$re$dpar_name_t)) ir1$re$dpar_name_t[[t]] else rep("", Mt_b)
        re_Z[[t]] <- unlist(lapply(seq_len(Mt_b), function(m) {
          zk <- if (nzchar(dp_nms[m])) sprintf("Z_%d_%s_%d", t, dp_nms[m], m) else sprintf("Z_%d_%d", t, m)
          as.numeric(sd_b[[zk]])
        }), use.names = FALSE)
      }
      if (isTRUE(ir1$re$by_t[t])) {
        re_Jby[[t]] <- as.integer(sd_b[[sprintf("Jby_%d", t)]])
      }
    }
  }
  obs_d_cols_b <- list()
  for (dp in list(ir1$dpar1, ir1$dpar2, ir1$dpar3)) {
    if (!is.null(dp) && dp$Kc > 0L) {
      X_db <- sd_b[[paste0("X_", dp$name)]]
      if (isTRUE(dp$has_intercept)) {
        m_db <- colMeans(X_db[, -1L, drop = FALSE])
        Xc_db <- X_db[, -1L, drop = FALSE] - matrix(m_db, nrow = N_b, ncol = dp$Kc, byrow = TRUE)
      } else {
        Xc_db <- X_db
      }
      obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- Xc_db
    }
  }
  if (!is.null(ir1$smooth)) {
    if (ir1$smooth$Ks > 0L) {
      obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- as.matrix(sd_b$Xs)
    }
    for (i in seq_len(ir1$smooth$S)) {
      ti <- ir1$smooth$terms[[i]]
      for (j in seq_len(ti$nb)) {
        obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- as.matrix(sd_b[[sprintf("Zs_%d_%d", i, j)]])
      }
    }
  }
  obs_i_cols_b <- list()
  aux_d_parts_b <- list()
  if (!is.null(ir1$gp)) {
    for (i in seq_len(ir1$gp$G)) {
      gi <- ir1$gp$terms[[i]]
      Kgp <- gi$Kgp
      for (k in seq_len(Kgp)) {
        sfx <- if (Kgp == 1L) sprintf("_%d", i) else sprintf("_%d_%d", i, k)
        Xgp_k <- as.matrix(sd_b[[paste0("Xgp", sfx)]])
        Igp_k <- if (Kgp == 1L) seq_len(N_b) else as.integer(sd_b[[paste0("Igp", sfx)]])
        Jgp_k <- as.integer(sd_b[[paste0("Jgp", sfx)]] %||% seq_along(Igp_k))
        Cgp_k <- as.numeric(sd_b[[paste0("Cgp", sfx)]] %||% rep(1.0, length(Igp_k)))
        if (gi$is_hsgp) {
          Phi_b <- matrix(0.0, nrow = N_b, ncol = gi$NBgp)
          Phi_b[Igp_k, ] <- Cgp_k * Xgp_k[Jgp_k, , drop = FALSE]
          obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- Phi_b
          sl_b <- as.matrix(sd_b[[paste0("slambda", sfx)]])
          aux_d_parts_b[[length(aux_d_parts_b) + 1L]] <- as.vector(t(sl_b))
        } else {
          aux_d_parts_b[[length(aux_d_parts_b) + 1L]] <- as.vector(t(Xgp_k))
          j_obs <- integer(N_b); j_obs[Igp_k] <- Jgp_k
          obs_i_cols_b[[length(obs_i_cols_b) + 1L]] <- matrix(j_obs, ncol = 1L)
          if (isTRUE(gi$subs[[k]]$has_cgp)) {
            c_obs <- numeric(N_b); c_obs[Igp_k] <- Cgp_k
            obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- matrix(c_obs, ncol = 1L)
          }
        }
      }
    }
  }
  if (!is.null(ir1$mo)) {
    for (m in seq_len(ir1$mo$Imo)) {
      obs_i_cols_b[[length(obs_i_cols_b) + 1L]] <- matrix(as.integer(sd_b[[sprintf("Xmo_%d", m)]]), ncol = 1L)
      aux_d_parts_b[[length(aux_d_parts_b) + 1L]] <- as.numeric(sd_b[[sprintf("con_simo_%d", m)]])
    }
    for (c_i in seq_len(ir1$mo$n_csp)) {
      obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- matrix(as.numeric(sd_b[[sprintf("Csp_%d", c_i)]]), ncol = 1L)
    }
  }
  if (!is.null(ir1$ordinal) && ir1$ordinal$Kcs > 0L) {
    obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- as.matrix(sd_b$Xcs)
  }
  if (!is.null(ir1$categorical)) {
    for (dp in ir1$categorical$dpars) {
      if (dp$Kc > 0L) {
        X_db <- sd_b[[paste0("X_", dp$name)]]
        if (isTRUE(dp$has_intercept)) {
          m_db <- colMeans(X_db[, -1L, drop = FALSE])
          Xc_db <- X_db[, -1L, drop = FALSE] - matrix(m_db, nrow = N_b, ncol = dp$Kc, byrow = TRUE)
        } else {
          Xc_db <- X_db
        }
        obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- Xc_db
      }
      if (dp$offset_col >= 0L) {
        obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <-
          matrix(as.numeric(sd_b[[paste0("offsets_", dp$name)]]), ncol = 1L)
      }
    }
  }
  if (!is.null(ir1$rate)) {
    obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- matrix(as.numeric(sd_b$denom), ncol = 1L)
  }
  if (!is.null(ir1$cens_trunc)) {
    ct <- ir1$cens_trunc
    if (isTRUE(ct$has_cens)) {
      obs_i_cols_b[[length(obs_i_cols_b) + 1L]] <- matrix(as.integer(sd_b$cens), ncol = 1L)
      if (isTRUE(ct$has_rcens)) {
        obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- matrix(as.numeric(sd_b$rcens), ncol = 1L)
      }
    }
    if (isTRUE(ct$has_trunc)) {
      lb_b <- if ("lb" %in% names(sd_b)) as.numeric(sd_b$lb) else rep(-Inf, N_b)
      ub_b <- if ("ub" %in% names(sd_b)) as.numeric(sd_b$ub) else rep(Inf, N_b)
      if (length(lb_b) == 1L) lb_b <- rep(lb_b, N_b)
      if (length(ub_b) == 1L) ub_b <- rep(ub_b, N_b)
      obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- matrix(lb_b, ncol = 1L)
      obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- matrix(ub_b, ncol = 1L)
    }
  }
  if (!is.null(ir1$shrinkage) && identical(ir1$shrinkage$type, "R2D2")) {
    aux_d_parts_b[[length(aux_d_parts_b) + 1L]] <- as.numeric(sd_b$R2D2_cons_D2)
  }
  if (!is.null(ir1$se)) {
    obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- matrix(as.numeric(sd_b$se), ncol = 1L)
  }
  if (!is.null(ir1$mi)) {
    mi_pos_b <- rep(-1L, N_b)
    mi_pos_b[as.integer(sd_b$Jmi)] <- seq.int(0L, as.integer(sd_b$Nmi) - 1L)
    obs_i_cols_b[[length(obs_i_cols_b) + 1L]] <- matrix(mi_pos_b, ncol = 1L)
  }
  if (!is.null(ir1$me)) {
    for (m in seq_len(ir1$me$Mme)) {
      obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- matrix(as.numeric(sd_b[[sprintf("Xn_%d", m)]]), ncol = 1L)
      obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- matrix(as.numeric(sd_b[[sprintf("noise_%d", m)]]), ncol = 1L)
    }
    for (c_i in seq_len(ir1$me$n_csp)) {
      obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- matrix(as.numeric(sd_b[[sprintf("Csp_%d", c_i)]]), ncol = 1L)
    }
  }
  if (!is.null(ir1$re)) {
    for (t in seq_len(ir1$re$T)) {
      k_mm <- ir1$re$mm_K[t]
      if (k_mm == 0L && t > 2L) {
        obs_i_cols_b[[length(obs_i_cols_b) + 1L]] <- matrix(re_J[[t]], ncol = 1L)
        obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <-
          matrix(re_Z[[t]], ncol = ir1$re[[sprintf("M_%d", t)]])
      } else if (k_mm > 0L) {
        Mt_b <- ir1$re[[sprintf("M_%d", t)]]
        obs_i_cols_b[[length(obs_i_cols_b) + 1L]] <- do.call(cbind, lapply(seq_len(k_mm), function(k)
          as.integer(sd_b[[sprintf("J_%d_%d", t, k)]])))
        wz_b <- list()
        for (m in seq_len(Mt_b)) {
          for (k in seq_len(k_mm)) {
            wz_b[[length(wz_b) + 1L]] <-
              as.numeric(sd_b[[sprintf("W_%d_%d", t, k)]]) *
              as.numeric(sd_b[[sprintf("Z_%d_%d_%d", t, m, k)]])
          }
        }
        obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- do.call(cbind, wz_b)
      }
    }
  }
  Y_b <- as.numeric(sd_b$Y)
  if (!is.null(ir1$mi)) Y_b[as.integer(sd_b$Jmi)] <- 0.0
  if (!is.null(ir1$runtime_ub)) {
    obs_d_cols_b[[length(obs_d_cols_b) + 1L]] <- matrix(rep(min(sd_b$Y), N_b), ncol = 1L)
  }
  obs_d_b <- if (length(obs_d_cols_b)) do.call(cbind, obs_d_cols_b) else NULL
  if (!is.null(obs_d_b)) storage.mode(obs_d_b) <- "double"
  obs_i_b <- if (length(obs_i_cols_b)) do.call(cbind, obs_i_cols_b) else NULL
  if (!is.null(obs_i_b)) storage.mode(obs_i_b) <- "integer"
  aux_d_b <- if (length(aux_d_parts_b)) unlist(aux_d_parts_b, use.names = FALSE) else NULL
  if (!is.null(aux_d_b)) storage.mode(aux_d_b) <- "double"
  list(
    N = as.integer(N_b),
    Xc = Xc_b,
    means_X = means_b,
    Y = Y_b,
    trials = if (isTRUE(ir1$likelihood$has_trials)) as.integer(sd_b$trials) else NULL,
    offsets = if (isTRUE(ir1$likelihood$has_offsets)) as.numeric(sd_b$offsets) else NULL,
    weights = if (isTRUE(ir1$likelihood$has_weights)) as.numeric(sd_b$weights) else NULL,
    re_J = re_J, re_Z = re_Z, re_Jby = re_Jby,
    obs_d = obs_d_b, obs_i = obs_i_b, aux_d = aux_d_b, aux_i = NULL
  )
}

# Largest difference between two packed datasets; Inf if their shapes differ.
.batch_pack_diff <- function(a, b) {
  fields <- setdiff(union(names(a), names(b)), "means_X")
  worst <- 0
  for (f in fields) {
    x <- a[[f]]
    y <- b[[f]]
    if (is.list(x)) x <- unlist(x)
    if (is.list(y)) y <- unlist(y)
    if (!length(x) && !length(y)) next
    if (length(x) != length(y) || !identical(NCOL(x), NCOL(y))) return(Inf)
    x <- as.numeric(x)
    y <- as.numeric(y)
    d <- abs(x - y)
    d[!is.na(x) & !is.na(y) & x == y] <- 0  # equal infinities
    worst <- max(worst, d)
    if (is.na(worst)) return(Inf)
  }
  worst
}

# What must be equal in every dataset of a batch: design column names, factor
# coding and all scalar dimensions except the number of rows.
.batch_signature <- function(sd) {
  # the centre, scale and boundary of a GP are computed from its covariates
  drop <- c("N", "Y", grep("^(N_|Y_)[A-Za-z]|^(dmax|cmeans|Lgp)_", names(sd), value = TRUE))
  # so is the number of distinct points, which sets the size of an exact GP only
  if (any(grepl("^NBgp_", names(sd)))) {
    hs <- sub("^NBgp_", "", grep("^NBgp_", names(sd), value = TRUE))
    drop <- c(drop, grep(sprintf("^Nsubgp_(%s)(_[0-9]+)?$", paste(hs, collapse = "|")), names(sd), value = TRUE))
  }
  sd <- sd[setdiff(names(sd), drop)]
  is_mat <- vapply(sd, function(x) is.matrix(x) && !is.null(colnames(x)), logical(1))
  is_sc <- vapply(sd, function(x) length(x) == 1L && is.numeric(x), logical(1))
  c(lapply(sd[is_mat], colnames), lapply(sd[is_sc & !is_mat], as.numeric))
}

.batch_check_signature <- function(sig, sig1, b) {
  show <- function(x) paste(utils::head(x %||% "missing", 6L), collapse = ", ")
  for (nm in union(names(sig1), names(sig))) {
    if (!identical(sig[[nm]], sig1[[nm]])) {
      stop("Dataset ", b, " does not have the same model structure as dataset 1: ",
           nm, " is ", show(sig[[nm]]), " instead of ", show(sig1[[nm]]),
           ". All datasets of a batch need the same columns, factor levels and ",
           "number of group levels.", call. = FALSE)
    }
  }
  invisible(NULL)
}

# A formula carries the environment it was created in, often the frame of a
# function with all datasets in it. The context goes to every worker, so keep
# only the objects that the formula names.
.batch_slim_formula <- function(x) {
  if (inherits(x, "formula")) {
    env <- environment(x)
    if (is.null(env)) return(x)
    top <- env
    while (!identical(top, emptyenv()) && !identical(top, globalenv()) && !isNamespace(top)) {
      top <- parent.env(top)
    }
    if (identical(top, env)) return(x)
    if (identical(top, emptyenv())) top <- globalenv()
    new <- new.env(parent = top)
    for (n in unique(all.names(x))) {
      e <- env
      while (!identical(e, top) && !identical(e, emptyenv())) {
        if (exists(n, envir = e, inherits = FALSE)) {
          assign(n, get(n, envir = e, inherits = FALSE), envir = new)
          break
        }
        e <- parent.env(e)
      }
    }
    environment(x) <- new
  } else if (inherits(x, c("brmsformula", "mvbrmsformula"))) {
    if (!is.null(x$formula)) x$formula <- .batch_slim_formula(x$formula)
    for (part in c("pforms", "forms")) {
      for (i in seq_along(x[[part]])) x[[part]][[i]] <- .batch_slim_formula(x[[part]][[i]])
    }
  }
  x
}

.batch_context <- function(formula, family, prior, ir1, skel1, data1, fp32) {
  sd1 <- suppressWarnings(suppressMessages(brms::standata(
    formula, data = data1, family = skel1$family %||% family, prior = prior)))
  p1 <- .batch_pack_ir(ir1)
  psd1 <- tryCatch(.batch_pack_sd(ir1, sd1, 1L), error = function(e) NULL)
  ctx <- list(
    formula = formula, family = family, prior = prior, ir1 = ir1, skel1 = skel1,
    fp32 = fp32, p1 = p1, sig1 = .batch_signature(sd1),
    # The standata() packer covers most models. Where it does not reproduce the
    # layout of the IR builder exactly, every dataset goes through the builder.
    use_ir = is.null(psd1) || .batch_pack_diff(psd1, p1) > 1e-12
  )
  qs <- .batch_quick_standata(ctx, data1, sd1)
  ctx$quick <- qs$standata
  ctx$basis <- qs$basis
  ctx$new_standata <- qs$new_standata
  ctx$vars <- intersect(unique(unlist(lapply(
    c(list(skel1$formula$formula), skel1$formula$pforms), all.vars))), names(data1))
  ctx$fast <- tryCatch(.batch_fast_plan(ctx, data1), error = function(e) NULL)
  ctx
}

# Most of the time in brms::standata() goes into parsing the formula and the
# priors, which are the same for every dataset. This does both once and repeats
# only the steps that look at the data. It uses brms internals, so it is dropped
# unless it reproduces standata() exactly.
.batch_quick_standata <- function(ctx, data1, sd1) {
  tryCatch({
    ns <- asNamespace("brms")
    fo <- ns$validate_formula(ctx$formula, data = data1,
                              family = ctx$skel1$family %||% ctx$family)
    bterms <- brms::brmsterms(fo)
    data2 <- ns$validate_data2(NULL, bterms = bterms)
    frame <- function(db) {
      d <- ns$validate_data(db, bterms = bterms, data2 = data2)
      list(d = d, bf = ns$brmsframe(bterms, d))
    }
    prior <- suppressWarnings(suppressMessages(
      ns$.validate_prior(ctx$prior, bframe = frame(data1)$bf, sample_prior = "no")))
    quick <- function(db) {
      x <- frame(db)
      ns$.standata(x$bf, data = x$d, prior = prior, data2 = data2, stanvars = NULL,
                   threads = brms::threading())
    }
    # the bases of smooths and GPs, which predictions for new data need
    basis <- function(db) {
      x <- frame(db)
      list(x$d, ns$frame_basis(x$bf, data = x$d))
    }
    # standata() of new rows; NULL where brms has to check or convert them first
    resp <- setdiff(names(data1), all.vars(fo$formula[[3L]]))
    new_standata <- function(basis, nd) {
      d <- basis[[1L]]
      v <- intersect(names(d), names(nd))
      same <- function(a, b) (is.numeric(a) && is.numeric(b) && !is.matrix(b) && all(is.finite(b))) ||
        (is.factor(a) && is.factor(b) && identical(levels(a), levels(b)) &&
           identical(stats::contrasts(a), stats::contrasts(b)) && !anyNA(b))
      if (!all(names(d) %in% c(v, resp)) || !all(mapply(same, d[v], nd[v]))) return(NULL)
      out <- d[rep(1L, nrow(nd)), , drop = FALSE]
      out[v] <- nd[v]
      attr(out, "row.names") <- seq_len(nrow(nd))
      tryCatch(suppressWarnings(suppressMessages(ns$.standata(
        ns$brmsframe(bterms, data = out, basis = basis[[2L]]), data = out, prior = prior,
        data2 = data2, stanvars = NULL, threads = brms::threading(), check_response = FALSE))),
        error = function(e) NULL)
    }
    if (identical(unclass(suppressWarnings(quick(data1))), unclass(sd1))) {
      list(standata = quick, basis = basis, new_standata = new_standata)
    }
  }, error = function(e) NULL)
}

.batch_standata <- function(ctx, db) {
  if (!is.null(ctx$quick)) {
    # on an error, let standata() report it
    sd <- tryCatch(suppressMessages(ctx$quick(db)), error = function(e) NULL)
    if (!is.null(sd)) return(sd)
  }
  suppressMessages(brms::standata(
    ctx$formula, data = db, family = ctx$skel1$family %||% ctx$family,
    prior = ctx$prior))
}

# Slow but fully general packer.
.batch_pack_slow <- function(ctx, db, b) {
  sd_b <- .batch_standata(ctx, db)
  .batch_check_signature(.batch_signature(sd_b), ctx$sig1, b)
  if (!ctx$use_ir) {
    p <- .batch_pack_sd(ctx$ir1, sd_b, b)
  } else {
    ir_b <- .batch_dataset_ir(ctx, db)
    if (ir_b$D != ctx$ir1$D) {
      stop("Dataset ", b, " has ", ir_b$D, " parameters, dataset 1 has ",
           ctx$ir1$D, ".", call. = FALSE)
    }
    p <- .batch_pack_ir(ir_b)
  }
  p1 <- ctx$p1
  if (NCOL(p$obs_d) != NCOL(p1$obs_d) || NCOL(p$obs_i) != NCOL(p1$obs_i) ||
      length(p$aux_d) != length(p1$aux_d) || length(p$aux_i) != length(p1$aux_i) ||
      (!is.null(ctx$ir1$me) && p$N != p1$N)) {
    stop("Dataset ", b, " needs a different data layout than dataset 1 (for exact ",
         "gp() terms and me() terms all datasets need the same number of distinct ",
         "covariate values or rows).", call. = FALSE)
  }
  p
}

# TRUE if standata() would use the response unchanged.
.batch_plain_response <- function(y, family) {
  if (!(is.numeric(y) || is.logical(y)) || !is.null(dim(y))) return(FALSE)
  y <- as.numeric(y)
  if (!length(y) || !all(is.finite(y))) return(FALSE)
  whole <- function() all(y >= 0 & y == round(y))
  switch(family,
    gaussian = , student = , skew_normal = , exgaussian = , asym_laplace = ,
    zero_inflated_asym_laplace = TRUE,
    bernoulli = all(y == 0 | y == 1),
    binomial = , beta_binomial = , poisson = , negbinomial = , negbinomial2 = ,
    geometric = , hurdle_poisson = , hurdle_negbinomial = ,
    zero_inflated_poisson = , zero_inflated_negbinomial = , discrete_weibull = ,
    zero_inflated_binomial = , zero_inflated_beta_binomial = whole(),
    gamma = , weibull = , exponential = , lognormal = , frechet = ,
    inverse.gaussian = all(y > 0),
    hurdle_gamma = , hurdle_lognormal = all(y >= 0),
    beta = all(y > 0 & y < 1),
    zero_inflated_beta = all(y >= 0 & y < 1),
    zero_one_inflated_beta = all(y >= 0 & y <= 1),
    FALSE)
}

# A plan is a function(db) -> packed dataset that skips brms::standata(). It is
# used only if it reproduces dataset 1 to 1e-11.
.batch_fast_plan <- function(ctx, data1) {
  ir1 <- ctx$ir1
  if (inherits(ctx$skel1$formula, "mvbrmsformula")) return(NULL)
  blocked <- c("mo", "rate", "se", "me", "mi", "mv", "arma")
  if (any(!vapply(ir1[blocked], is.null, logical(1)))) return(NULL)
  # models whose predictors all sit in obs_d instead of Xc
  kind <- c("categorical", "nl", "mixture")
  kind <- kind[!vapply(ir1[kind], is.null, logical(1))]
  if (length(kind) > 1L) return(NULL)
  if (length(kind)) {
    if (!is.null(ir1$re) || !is.null(ir1$smooth) || !is.null(ir1$gp)) return(NULL)
  } else {
    kind <- ""
    if (ctx$use_ir) return(NULL)
  }
  ct <- ir1$cens_trunc
  if (isTRUE(ct$has_rcens)) return(NULL)
  as_factor <- kind == "categorical" || !is.null(ir1$ordinal)
  lk <- ir1$likelihood
  if (isTRUE(lk$has_offsets) || isTRUE(lk$has_weights)) return(NULL)
  if (any(ir1$re$by_t %in% TRUE) || any((ir1$re$mm_K %||% 0L) > 0L)) return(NULL)

  # response, optionally with trials(), cens() and trunc()
  lhs <- ctx$skel1$formula$formula[[2L]]
  trials <- cens <- NULL
  bounds <- list(lb = -Inf, ub = Inf)
  if (is.call(lhs) && identical(lhs[[1L]], as.name("|"))) {
    ad <- list()
    rest <- lhs[[3L]]
    while (is.call(rest) && identical(rest[[1L]], as.name("+")) && length(rest) == 3L) {
      ad <- c(list(rest[[3L]]), ad)
      rest <- rest[[2L]]
    }
    simple <- function(x) is.symbol(x) || is.numeric(x) ||
      (is.call(x) && identical(x[[1L]], as.name("-")) && length(x) == 2L && is.numeric(x[[2L]]))
    for (a in c(list(rest), ad)) {
      if (!is.call(a) || !is.symbol(a[[1L]]) || !all(vapply(as.list(a)[-1L], simple, NA))) return(NULL)
      switch(as.character(a[[1L]]),
        trials = { if (length(a) != 2L) return(NULL); trials <- a[[2L]] },
        cens = { if (length(a) != 2L || !is.symbol(a[[2L]])) return(NULL); cens <- as.character(a[[2L]]) },
        trunc = {
          arg <- as.list(a)[-1L]
          if (is.null(names(arg)) || !all(names(arg) %in% c("lb", "ub"))) return(NULL)
          bounds[names(arg)] <- arg
        },
        return(NULL))
    }
    lhs <- lhs[[2L]]
  }
  if (!is.symbol(lhs) || is.null(trials) == isTRUE(lk$has_trials) ||
      is.null(cens) == isTRUE(ct$has_cens)) return(NULL)
  resp <- as.character(lhs)
  fam <- if (kind == "mixture") {
    tolower(vapply(ctx$skel1$family$mix, function(m) m$family, ""))
  } else ir1$family$name

  bt <- brms::brmsterms(ctx$skel1$formula)
  dps <- Filter(Negate(is.null), list(ir1$dpar1, ir1$dpar2, ir1$dpar3))
  if (length(dps) && nzchar(kind)) return(NULL)
  terms_of <- bt$dpars
  if (kind == "categorical") dps <- ir1$categorical$dpars
  if (kind == "mixture") {
    dps <- lapply(names(bt$dpars), function(n) list(name = n))
    if (!all(grepl("^mu[0-9]+$", names(bt$dpars)))) return(NULL)
  }
  if (kind == "nl") {
    if (!identical(names(bt$dpars), "mu")) return(NULL)
    dps <- ir1$nl$nlpars
    terms_of <- bt$nlpars
  }
  dp_names <- c(if (!nzchar(kind)) "mu", vapply(dps, function(d) d$name, character(1)))
  if (!all(names(terms_of) %in% dp_names)) return(NULL)
  fe_forms <- list()
  for (dp in dp_names) {
    bdp <- terms_of[[dp]]
    if (any(!vapply(bdp[c("sp", "cs", "ac", "offset")], is.null, logical(1)))) return(NULL)
    if (dp != "mu" && any(!vapply(bdp[c("sm", "gp")], is.null, logical(1)))) return(NULL)
    fo <- bdp$fe
    if (!inherits(fo, "formula")) return(NULL)
    environment(fo) <- globalenv()
    fe_forms[[dp]] <- stats::formula(stats::terms(fo))
  }
  design <- function(form, db, has_int) {
    X <- stats::model.matrix(form, data = db)
    nms <- colnames(X)
    X <- matrix(as.double(X), nrow = nrow(X))
    if (!isTRUE(has_int)) return(list(X = X, means = numeric(0), names = nms))
    X <- X[, nms != "(Intercept)", drop = FALSE]
    m <- colMeans(X)
    list(X = X - rep(m, each = nrow(X)), means = m, names = nms)
  }

  # group-level terms on single grouping factors
  re_plan <- NULL
  if (!is.null(ir1$re)) {
    rf <- as.data.frame(ctx$skel1$ranef)
    if (!all(c("id", "group", "form", "dpar") %in% names(rf))) return(NULL)
    if (length(unique(rf$id)) != ir1$re$T) return(NULL)
    re_plan <- lapply(split(seq_len(nrow(rf)), rf$id), function(ix) {
      r <- rf[ix, , drop = FALSE]
      f_chr <- vapply(r$form, function(f) paste(deparse(f), collapse = ""), "")
      list(group = r$group[1L], forms = r$form[!duplicated(paste(r$dpar, f_chr))])
    })
    re_plan <- re_plan[order(as.integer(names(re_plan)))]
    if (!all(vapply(re_plan, function(r) r$group %in% names(data1), logical(1)))) return(NULL)
  }

  # smooth / HSGP bases
  basis <- NULL
  if (!is.null(ir1$smooth) && !is.null(ir1$gp)) return(NULL)
  if (!is.null(ir1$gp)) basis <- .batch_hsgp_plan(ir1, bt)
  if (!is.null(ir1$smooth)) basis <- .batch_smooth_plan(ir1, bt, data1, ctx$p1)
  if ((!is.null(ir1$gp) || !is.null(ir1$smooth)) && is.null(basis)) return(NULL)

  vars <- ctx$vars
  lev <- function(v) {
    if (is.factor(v)) levels(v) else if (is.character(v)) sort(unique(v)) else NULL
  }
  lev1 <- lapply(data1[vars], lev)
  con1 <- lapply(data1[vars], function(v) if (is.factor(v)) attr(v, "contrasts"))
  grp_only <- setdiff(vapply(re_plan %||% list(), function(r) r$group, ""),
                      unlist(lapply(fe_forms, all.vars)))
  n_lev <- if (!is.null(ir1$re)) vapply(seq_len(ir1$re$T), function(t)
    as.integer(ir1$re[[sprintf("N_%d", t)]]), integer(1))

  run <- function(db) {
    if (!all(vars %in% names(db))) return(NULL)
    for (v in vars) {
      x <- db[[v]]
      if (anyNA(x)) return(NULL)
      if (v %in% grp_only || identical(v, cens)) next
      lv <- lev(x)
      if (!identical(lv, lev1[[v]])) return(NULL)
      if (is.factor(x) && (!identical(attr(x, "contrasts"), con1[[v]]) ||
                           !all(lv %in% as.character(x)))) return(NULL)
    }
    y <- db[[resp]]
    if (as_factor) {
      if (!(is.factor(y) || is.character(y)) ||
          is.ordered(y) != is.ordered(data1[[resp]])) return(NULL)
      y <- as.integer(factor(y, levels = lev1[[resp]]))
    } else if (!all(vapply(fam, function(f) .batch_plain_response(y, f), NA))) {
      return(NULL)
    }
    N <- length(y)
    tr <- NULL
    if (!is.null(trials)) {
      tr <- if (is.symbol(trials)) db[[as.character(trials)]] else rep(trials, N)
      if (!is.numeric(tr) || any(tr != round(tr)) || any(y > tr)) return(NULL)
      tr <- as.integer(tr)
    }
    mu <- if (nzchar(kind)) {
      list(X = matrix(numeric(0), nrow = N, ncol = 0L), means = numeric(0), names = character(0))
    } else design(fe_forms$mu, db, ir1$has_intercept || !is.null(ir1$ordinal))
    if (nrow(mu$X) != N) return(NULL)
    nms <- list(mu$names)
    od <- list()
    for (v in if (kind == "nl") ir1$nl$covar_names) {
      x <- db[[v]]
      if (!is.numeric(x) || !is.null(dim(x)) || length(x) != N) return(NULL)
      od[[length(od) + 1L]] <- as.double(x)
    }
    for (d in dps) {
      z <- design(fe_forms[[d$name]], db,
                  if (kind == "nl") FALSE else d$has_intercept %||%
                    (attr(stats::terms(fe_forms[[d$name]]), "intercept") == 1L))
      if (nrow(z$X) != N) return(NULL)
      nms[[length(nms) + 1L]] <- z$names
      if (ncol(z$X)) od[[length(od) + 1L]] <- z$X
    }
    aux <- NULL
    if (!is.null(basis)) {
      bb <- basis(db)
      if (is.null(bb)) return(NULL)
      od[[length(od) + 1L]] <- bb$X
      aux <- bb$aux
    }
    re_J <- re_Z <- re_Jby <- NULL
    oi <- NULL
    if (!is.null(cens)) {
      x <- db[[cens]]
      code <- if (is.numeric(x)) match(x, -1:1) else
        match(as.character(x), c("left", "none", "right"))
      if (length(code) != N || anyNA(code)) return(NULL)
      oi <- matrix(code - 2L, ncol = 1L)
    }
    if (isTRUE(ct$has_trunc)) {
      bd <- lapply(bounds, function(e) {
        v <- eval(e, db, globalenv())
        if (is.numeric(v) && length(v) %in% c(1L, N)) rep_len(as.double(v), N)
      })
      # standata() reports responses outside the bounds
      if (any(vapply(bd, is.null, NA)) || any(y < bd$lb | y > bd$ub)) return(NULL)
      od[[length(od) + 1L]] <- cbind(bd$lb, bd$ub)
    }
    if (!is.null(re_plan)) {
      re_J <- re_Z <- re_Jby <- vector("list", length(re_plan))
      for (t in seq_along(re_plan)) {
        g <- db[[re_plan[[t]]$group]]
        gf <- if (is.factor(g)) droplevels(g) else factor(g)
        if (nlevels(gf) != n_lev[t]) return(NULL)
        re_J[[t]] <- as.integer(gf)
        re_Z[[t]] <- unlist(lapply(re_plan[[t]]$forms, function(fo) {
          environment(fo) <- globalenv()
          as.numeric(stats::model.matrix(fo, data = db))
        }), use.names = FALSE)
        if (t > 2L) {
          oi <- cbind(oi, re_J[[t]])
          od[[length(od) + 1L]] <- matrix(re_Z[[t]], nrow = N)
        }
      }
    }
    obs_d <- if (length(od)) do.call(cbind, od) else NULL
    if (!is.null(obs_d)) dimnames(obs_d) <- NULL
    list(N = as.integer(N), Xc = mu$X, means_X = mu$means, Y = as.numeric(y),
         trials = tr, offsets = NULL, weights = NULL,
         re_J = re_J, re_Z = re_Z, re_Jby = re_Jby,
         obs_d = obs_d, obs_i = oi, aux_d = aux, aux_i = NULL,
         .names = nms)
  }
  shape <- function(p) c(ncol(p$Xc), NCOL(p$obs_d), length(p$aux_d))
  t1 <- run(data1)
  if (is.null(t1)) return(NULL)
  names1 <- t1$.names
  shape1 <- shape(t1)
  t1$.names <- NULL
  if (.batch_pack_diff(t1, ctx$p1) > 1e-11) return(NULL)
  function(db) {
    p <- run(db)
    if (is.null(p) || !identical(p$.names, names1) || !identical(shape(p), shape1)) {
      return(NULL)
    }
    p$.names <- NULL
    p
  }
}

# Covariates and settings of a single gp() term without `by`, or NULL.
.hsgp_spec <- function(gp_form) {
  tl <- attr(stats::terms(gp_form), "term.labels")
  g <- eval(parse(text = tl[1L]), envir = asNamespace("brms"))
  if (length(tl) != 1L || (!is.null(g$by) && !identical(g$by, "NA"))) return(NULL)
  vars <- as.character(g$term)
  list(vars = vars, k = rep_len(as.integer(g$k), length(vars)),
       c = rep_len(if (is.null(g$c)) 5 / 4 else as.numeric(g$c), length(vars)),
       scale = is.null(g$scale) || isTRUE(g$scale), gr = isTRUE(g$gr))
}

# Scale, centre, boundary and frequencies of a Hilbert-space GP for the covariates X
# (one column each), as in brms:::.data_gp().
.hsgp_frame <- function(X, spec) {
  if (spec$gr && anyDuplicated(X)) {
    key <- do.call(paste, c(as.data.frame(X), list(sep = "\r")))
    X <- X[!duplicated(key), , drop = FALSE]
  }
  dmax <- if (spec$scale) max(stats::dist(X)) else 1
  if (!is.finite(dmax) || dmax <= 0) dmax <- 1
  X <- X / dmax
  centre <- colMeans(X)
  X <- X - rep(centre, each = nrow(X))
  L <- spec$c * max(1, max(X) - min(X))
  list(dmax = dmax, centre = centre, L = L,
       freq = lapply(seq_along(L), function(d) seq_len(spec$k[d]) * pi / (2 * L[d])))
}

# The basis functions of covariate d at the values x.
.hsgp_sines <- function(fr, d, x) {
  sin(outer(as.numeric(x) / fr$dmax - fr$centre[d] + fr$L[d], fr$freq[[d]])) / sqrt(fr$L[d])
}

# Basis of one gp() term.
.batch_hsgp_plan <- function(ir1, bt) {
  if (ir1$gp$G != 1L || !isTRUE(ir1$gp$terms[[1L]]$is_hsgp) ||
      ir1$gp$terms[[1L]]$Kgp != 1L) return(NULL)
  spec <- .hsgp_spec(bt$dpars$mu$gp)
  if (is.null(spec)) return(NULL)
  Ks <- as.matrix(do.call(expand.grid, lapply(spec$k, seq_len)))
  last <- NULL
  function(db) {
    if (!is.null(last) && identical(db[spec$vars], last$x)) return(last$out)
    X <- do.call(cbind, lapply(spec$vars, function(v) as.numeric(db[[v]])))
    fr <- .hsgp_frame(X, spec)
    Phi <- 1
    for (d in seq_along(spec$vars)) Phi <- Phi * .hsgp_sines(fr, d, X[, d])[, Ks[, d], drop = FALSE]
    aux <- t(do.call(cbind, lapply(seq_along(spec$vars), function(d) fr$freq[[d]][Ks[, d]])))
    out <- list(X = Phi, aux = as.vector(aux))
    last <<- list(x = db[spec$vars], out = out)
    out
  }
}

.batch_smooth_plan <- function(ir1, bt, data1, p1) {
  tl <- attr(stats::terms(bt$dpars$mu$sm), "term.labels")
  specs <- lapply(tl, function(z) eval(parse(text = z), envir = asNamespace("mgcv")))
  x_vars <- unique(unlist(lapply(specs, function(s) c(s$term, setdiff(s$by, "NA")))))
  if (!all(x_vars %in% names(data1))) return(NULL)
  dps <- Filter(Negate(is.null), list(ir1$dpar1, ir1$dpar2, ir1$dpar3))
  k0 <- sum(vapply(dps, function(d) as.integer(d$Kc), integer(1)))
  X1 <- p1$obs_d[, seq.int(k0 + 1L, ncol(p1$obs_d)), drop = FALSE]
  covars <- function(db) {
    x <- db[x_vars]
    rownames(x) <- NULL
    x
  }
  x1 <- covars(data1)
  spec <- if (ir1$smooth$S == 1L && identical(specs[[1L]]$by, "NA")) specs[[1L]]
  function(db) {
    if (identical(covars(db), x1)) return(list(X = X1, aux = NULL))
    if (is.null(spec)) return(NULL)
    X <- build_smooth_basis_train(db, spec)$X_all
    if (!identical(ncol(X), ncol(X1))) return(NULL)
    list(X = X, aux = NULL)
  }
}

# `first`: is the first dataset the one the context was made with?
.batch_pack_all <- function(ctx, data_list, first = TRUE) {
  B <- length(data_list)
  packed <- vector("list", B)
  if (first) packed[[1L]] <- ctx$p1
  todo <- setdiff(seq_len(B), if (first) 1L)
  if (!length(todo)) return(packed)
  missing_of <- function(ix) ix[vapply(packed[ix], is.null, logical(1))]
  if (!is.null(ctx$fast)) {
    for (b in todo) {
      p <- tryCatch(ctx$fast(data_list[[b]]), error = function(e) NULL)
      if (!is.null(p)) packed[[b]] <- p
    }
    # second check of the shortcut, on the last dataset it packed
    ok <- setdiff(todo, missing_of(todo))
    if (length(ok)) {
      b <- ok[length(ok)]
      full <- ctx
      full$quick <- NULL
      ref <- .batch_pack_slow(full, data_list[[b]], b)
      if (.batch_pack_diff(ref, packed[[b]]) > 1e-11) packed[todo] <- list(NULL)
      packed[[b]] <- ref
    }
    todo <- missing_of(todo)
  }
  if (length(todo) && !is.null(ctx$quick)) {
    # second check of the standata() shortcut, on the last dataset
    db <- data_list[[todo[length(todo)]]]
    full <- ctx
    full$quick <- NULL
    same <- tryCatch(suppressWarnings(identical(
      unclass(.batch_standata(ctx, db)), unclass(.batch_standata(full, db)))),
      error = function(e) FALSE)
    if (!same) ctx <- full
  }
  if (length(todo)) {
    ctx$fast <- NULL
    packed[todo] <- .batch_lapply(todo, data_list[todo], .batch_pack_slow, ctx)
  }
  packed
}

# R uses one random port per session, which may be reserved (Hyper-V and Docker do
# so on Windows) or in use, so later tries take other ports.
.batch_cluster <- function(nw, tries = 8L) {
  for (i in seq_len(tries)) {
    port <- if (i > 1L) list(port = 20000L + (Sys.getpid() + 1009L * i) %% 20000L)
    cl <- tryCatch(do.call(parallel::makePSOCKcluster, c(list(nw, useXDR = FALSE), port)), error = function(e) e)
    if (!inherits(cl, "error")) return(cl)
  }
  stop(cl)
}

# lapply over datasets, spread over CPU workers when the serial run would be slow.
# options(brmscuda.prep_workers = n) sets the number of workers (1 = serial).
.batch_lapply <- function(ids, items, fun, ctx) {
  n <- length(ids)
  out <- vector("list", n)
  t0 <- proc.time()[["elapsed"]]
  probe <- min(n, 3L)
  for (i in seq_len(probe)) out[[i]] <- fun(ctx, items[[i]], ids[i])
  if (n == probe) return(out)
  rest <- seq.int(probe + 1L, n)
  # starting the workers takes several seconds, using running ones does not
  min_seconds <- if (is.null(.BRMSCUDA_ENV$workers)) 15 else 1
  if ((proc.time()[["elapsed"]] - t0) / probe * length(rest) > min_seconds) {
    ok <- FALSE
    on.exit(if (!ok || !isTRUE(getOption("brmscuda.keep_workers", TRUE))) .batch_stop_workers(), add = TRUE)
    res <- tryCatch({
      cl <- .batch_workers(length(rest))
      if (!is.null(cl)) {
        parallel::clusterCall(cl, .batch_worker_init, ctx, fun)
        parts <- parallel::splitIndices(length(rest), min(length(rest), length(cl) * 4L))
        r <- parallel::clusterApplyLB(cl, lapply(parts, function(ix)
          list(ids = ids[rest[ix]], items = items[rest[ix]])), .batch_worker_run)
        unlist(r, recursive = FALSE, use.names = FALSE)
      }
    }, error = function(e) e)
    ok <- !inherits(res, "error")
    if (ok && !is.null(res)) {
      bad <- vapply(res, inherits, logical(1), "brmscuda_worker_error")
      if (any(bad)) stop(res[[which(bad)[1L]]]$message, call. = FALSE)
      out[rest] <- res
      return(out)
    }
    if (!ok) {
      message("brmscuda: parallel preparation not available (", conditionMessage(res),
              "); continuing serially.")
    }
  }
  for (i in rest) out[[i]] <- fun(ctx, items[[i]], ids[i])
  out
}

# Worker processes for up to n datasets; NULL if this process is enough. They
# are kept for the next batch, because loading brms takes them several seconds;
# options(brmscuda.keep_workers = FALSE) stops them after every use.
.batch_workers <- function(n) {
  avail <- parallel::detectCores()
  if (is.na(avail)) avail <- 2L
  nw <- as.integer(getOption("brmscuda.prep_workers", max(1L, min(12L, avail %/% 2L))))
  if (nzchar(Sys.getenv("_R_CHECK_LIMIT_CORES_"))) nw <- min(nw, 2L)
  if (min(nw, n) < 2L) return(NULL)
  cl <- .BRMSCUDA_ENV$workers
  if (is.null(cl) || length(cl) != nw) {
    .batch_stop_workers()
    cl <- .batch_cluster(nw)
    .BRMSCUDA_ENV$workers <- cl
  }
  # .libPaths carries its own state, so sending the function itself would
  # change a copy; evaluate the call on the worker instead.
  parallel::clusterCall(cl, eval, call(".libPaths", .libPaths()), envir = globalenv())
  cl
}

.batch_stop_workers <- function() {
  cl <- .BRMSCUDA_ENV$workers
  .BRMSCUDA_ENV$workers <- NULL
  if (!is.null(cl)) try(parallel::stopCluster(cl), silent = TRUE)
  invisible(NULL)
}

.BATCH_WORKER <- new.env(parent = emptyenv())
.batch_worker_init <- function(ctx, fun) {
  .BATCH_WORKER$ctx <- ctx
  .BATCH_WORKER$fun <- fun
  NULL
}
.batch_worker_run <- function(job) {
  lapply(seq_along(job$ids), function(i) tryCatch(
    .BATCH_WORKER$fun(.BATCH_WORKER$ctx, job$items[[i]], job$ids[i]),
    error = function(e) structure(list(message = conditionMessage(e)),
                                  class = "brmscuda_worker_error")))
}

# ---- results -----------------------------------------------------------------

# Max split R-hat over the columns of a chain-major draws matrix; NaN if any
# draw is non-finite, Inf if chains are stuck at different points.
.max_split_rhat <- function(Q, chains) {
  n <- nrow(Q) %/% chains
  h <- n %/% 2L
  if (h < 2L) return(NA_real_)
  if (!all(is.finite(Q))) return(NaN)
  k <- ncol(Q)
  m <- v <- matrix(0, k, 2L * chains)
  for (j in seq_len(2L * chains)) {
    r0 <- ((j - 1L) %/% 2L) * n + (if (j %% 2L) 0L else n - h)
    x <- Q[r0 + seq_len(h), , drop = FALSE]
    m[, j] <- colMeans(x)
    v[, j] <- colSums((x - rep(m[, j], each = h))^2) / (h - 1)
  }
  W <- rowMeans(v)
  Bv <- rowSums((m - rowMeans(m))^2) / (ncol(m) - 1)
  max(1, ifelse(W > 0, sqrt(((h - 1) / h * W + Bv) / W), ifelse(Bv > 0, Inf, 1)))
}

# Posterior means and exceedance probabilities. `ep` is draws x rows, or draws x
# rows x categories (ordinal, categorical, multivariate) giving a long table.
.brmscuda_epred_summary <- function(ep, theta, third = "category") {
  if (length(dim(ep)) < 3L) {
    return(tibble::tibble(epred_mean = colMeans(ep), pr_exceed = colMeans(ep >= theta)))
  }
  n <- dim(ep)[2L]
  K <- dim(ep)[3L]
  nm <- dimnames(ep)[[3L]] %||% as.character(seq_len(K))
  out <- tibble::tibble(row = rep(seq_len(n), times = K), third = rep(nm, each = n),
                        epred_mean = as.numeric(colMeans(ep)),
                        pr_exceed = as.numeric(colMeans(ep >= theta)))
  names(out)[2L] <- third
  out
}

.batch_inv_link <- function(lnk, eta) {
  switch(lnk, identity = eta, logit = stats::plogis(eta), log = exp(eta),
         probit = stats::pnorm(eta), cloglog = 1 - exp(-exp(eta)),
         inverse = 1 / eta, sqrt = eta^2)
}

# A stanfit with the variable layout of `ir`, whose values can be replaced by the
# draws of any dataset of the batch without another CSV round trip. The column
# mapping is learned by giving column k of the draws table the constant value k.
.brmscuda_stanfit_template <- function(ir, meta) {
  vn <- c("lp__", .BRMSCUDA_DIAG_NAMES, .brmscuda_csv_varnames(ir))
  M <- lapply(seq_along(vn), function(k) rep(as.numeric(k), meta$chains * meta$draws))
  names(M) <- vn
  M <- as.data.frame(M, check.names = FALSE)
  meta$seed <- 1L
  dir <- .brmscuda_scratch_dir("tmpl")
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  files <- file.path(dir, sprintf("t-%d.csv", seq_len(meta$chains)))
  for (ch in seq_len(meta$chains)) {
    .brmscuda_write_chain_csv(M, vn[-seq_len(7L)], list(meta = meta), ch, files[ch],
                              "brmscuda", format(Sys.time(), "%Y-%m-%d %H:%M:%S UTC"))
  }
  .read_stanfit(files, meta$adapt_delta, meta$max_treedepth)
}

.brmscuda_fill_stanfit <- function(tmpl, M, chains) {
  n <- nrow(M) %/% chains
  sim <- tmpl@sim
  for (ch in seq_len(chains)) {
    rows <- (ch - 1L) * n + seq_len(n)
    fill <- function(s) {
      for (j in seq_along(s)) s[[j]] <- as.numeric(M[[as.integer(s[[j]][1L])]][rows])
      s
    }
    s <- fill(sim$samples[[ch]])
    sp <- attr(s, "sampler_params")
    if (!is.null(sp)) attr(s, "sampler_params") <- fill(sp)
    sim$samples[[ch]] <- s
  }
  tmpl@sim <- sim
  tmpl
}

# IR of one dataset: supplies everything the draws table takes from the data.
.batch_dataset_ir <- function(ctx, db) {
  suppressWarnings(brmscuda_ir(ctx$formula, data = db, family = ctx$family,
                               prior = ctx$prior, fp32_gemv = ctx$fp32))
}

.batch_brmsfit <- function(ctx, job, b) {
  ir_b <- if (b == 1L) ctx$ir1 else .batch_dataset_ir(ctx, job$data)
  M <- .brmscuda_draws_table(ir_b, job$sample)
  fit <- if (b == 1L) ctx$skel1 else suppressWarnings(.brms_empty(
    ctx$formula, data = job$data, family = ctx$family, prior = ctx$prior))
  fit$fit <- .brmscuda_fill_stanfit(ctx$template, M, ctx$chains)
  brms::rename_pars(fit)
}

.batch_epred_slow <- function(ctx, job, b) {
  .brmscuda_epred_summary(
    .epred(.batch_brmsfit(ctx, job, b), job$newdata), ctx$theta,
    if (inherits(ctx$skel1$formula, "mvbrmsformula")) "response" else "category")
}

.batch_collect <- function(ctx, bsamp, packed, data_list, newdata_list, shared_nd,
                           theta, return_draws, chains, post, devices, keep_weights = FALSE) {
  B <- length(packed)
  ir1 <- ctx$ir1
  N_vec <- vapply(packed, function(p) as.integer(p$N), integer(1))
  diag_tbl <- function(rhat, div, lf, fail) tibble::tibble(
    dataset_id = seq_len(B), N = N_vec, max_rhat = rhat, n_divergent = as.integer(div),
    mean_leapfrogs = lf, init_fail = as.integer(fail))
  if (isTRUE(bsamp$summary_only)) {
    return(list(diagnostics = diag_tbl(bsamp$max_rhat, bsamp$n_div, bsamp$mean_lf,
                                       bsamp$init_fail_b)))
  }
  S <- chains * post
  rows <- function(b) (b - 1) * S + seq_len(S)
  q_of <- function(b) bsamp$draws_q[rows(b), , drop = FALSE]
  # Upper bounds taken from the data (shifted_lognormal ndt) differ by dataset.
  ir_of <- function(b) {
    rt <- ir1$runtime_ub
    if (is.null(rt)) return(ir1)
    ir_b <- ir1
    k <- which(vapply(ir1$params, function(p) identical(p$name, rt$name), logical(1)))
    ir_b$params[[k]]$ub <- packed[[b]]$obs_d[1L, rt$obs_d_col + 1L]
    ir_b
  }
  fail <- colSums(matrix(bsamp$init_fail != 0L, nrow = chains))
  d <- diag_tbl(vapply(seq_len(B), function(b) .max_split_rhat(q_of(b), chains), numeric(1)),
                colSums(matrix(bsamp$divergent, nrow = S)),
                colMeans(matrix(bsamp$n_leapfrog, nrow = S)), fail)
  draws <- if (return_draws) {
    lapply(seq_len(B), function(b) .brmscuda_constrain_draws(ir_of(b), q_of(b)))
  }
  preds <- NULL
  weights <- predictor <- NULL
  if (!is.null(newdata_list) || keep_weights) {
    ctx$template <- .brmscuda_stanfit_template(ir1, bsamp$meta)
    ctx$chains <- chains
    ctx$theta <- theta
    good <- which(fail == 0)
    vec <- c("lp", "stepsize", "energy", "accept", "divergent", "treedepth", "n_leapfrog")
    job <- function(b) list(
      data = data_list[[b]], newdata = newdata_list[[b]],
      sample = c(list(draws_q = q_of(b)), lapply(bsamp[vec], `[`, rows(b))))
    if (.batch_linear_epred_ok(ctx)) {
      r <- .batch_linear_epred(
        ctx, good, packed, data_list, newdata_list, shared_nd, theta, devices, S,
        draws_of = function(b) if (return_draws) draws[[b]] else .brmscuda_constrain_draws(ir_of(b), q_of(b)),
        check = function(b, rows) brms::posterior_epred(.batch_brmsfit(ctx, job(b), b),
                                                        newdata = newdata_list[[b]], draw_ids = rows),
        keep = keep_weights)
      preds <- r$predictions
      weights <- r$weights
    }
    if (keep_weights) {
      if (is.null(weights)) {
        warning("brm_cuda_batch(): `return_weights` is not available for this model.", call. = FALSE)
      } else {
        predictor <- list(ctx = ctx[setdiff(names(ctx), "template")], packed = packed,
                          data_list = data_list, devices = devices)
      }
    }
    if (is.null(preds) && !is.null(newdata_list)) {
      ctx$fast <- NULL
      preds <- vector("list", B)
      if (length(good)) preds[good] <- .batch_lapply(good, lapply(good, job), .batch_epred_slow, ctx)
    }
  }
  list(diagnostics = d, predictions = preds, draws = draws, weights = weights,
       predictor = predictor)
}

# ---- Stan fallback for a whole batch ------------------------------------------

.batch_stan <- function(formula, data_list, family, prior, newdata_list, theta,
                        chains, warmup, iter, thin, adapt_delta, max_treedepth,
                        seeds, return_draws, check_default_priors) {
  B <- length(data_list)
  skel1 <- .brms_empty(formula, data = data_list[[1L]], family = family, prior = prior)
  .batch_check_default_priors(skel1, data_list, formula, family,
                              stop_on_diff = check_default_priors)
  mcmc <- list(chains = chains, iter = iter, warmup = warmup, thin = thin,
               control = list(adapt_delta = adapt_delta, max_treedepth = max_treedepth),
               cores = min(chains, max(1L, parallel::detectCores(), na.rm = TRUE)),
               refresh = 0, backend = .stan_backend())
  third <- if (inherits(skel1$formula, "mvbrmsformula")) "response" else "category"
  fit0 <- NULL
  rows <- vector("list", B)
  preds <- if (!is.null(newdata_list)) vector("list", B)
  draws <- if (return_draws) vector("list", B)
  for (b in seq_len(B)) {
    args <- c(mcmc, list(seed = seeds[b]))
    fit <- if (is.null(fit0)) {
      do.call(brms::brm, c(list(formula = formula, data = data_list[[1L]],
                                family = family, prior = prior), args))
    } else {
      do.call(stats::update, c(list(fit0, newdata = data_list[[b]],
                                    recompile = FALSE), args))
    }
    if (is.null(fit0)) fit0 <- fit
    np <- brms::nuts_params(fit)
    rh <- brms::rhat(fit)
    rows[[b]] <- tibble::tibble(
      dataset_id = b, N = as.integer(stats::nobs(fit)),
      max_rhat = if (all(is.na(rh))) NaN else max(rh, na.rm = TRUE),
      n_divergent = as.integer(sum(np$Value[np$Parameter == "divergent__"])),
      mean_leapfrogs = mean(np$Value[np$Parameter == "n_leapfrog__"]),
      init_fail = 0L)
    if (!is.null(preds)) {
      preds[[b]] <- .brmscuda_epred_summary(
        .epred(fit, newdata_list[[b]]), theta, third)
    }
    if (return_draws) draws[[b]] <- posterior::as_draws_array(fit)
  }
  structure(list(B = B, formula = skel1$formula, family = skel1$family,
                 diagnostics = do.call(rbind, rows), predictions = preds,
                 weights = NULL, draws = draws, draws_q = NULL, means_X_list = NULL,
                 ir = NULL, gpu_ms = numeric(0), devices = integer(0),
                 backend = "stan"),
            class = "brmscuda_batch")
}
