# High-Level `brm_cuda` / `brm_cuda_batch` API & Low-Level Raw Wave Entry ------

#' Score enrolled subgroups and reference populations on GPU from cached draws
#'
#' Evaluates posterior draw-wise subgroup expectations (`p_ALL`, `p_R`, `p_NR`)
#' and reference-population posterior means (`p_pop_mean`) directly on GPU
#' following a [brmscuda_run_raw()] call with `weights_mode = 2L`.
#'
#' @param family_id Integer family identifier (`0` = bernoulli, `1` = binomial,
#'   `2` = gaussian, `3` = poisson).
#' @param dev_id Integer 0-based CUDA device ID.
#' @param B,N_max,P_max,M,S_used Integer batch, observation, population, basis,
#'   and posterior draw counts.
#' @param N_vec Integer vector of length `B` with enrolled counts.
#' @param in_R Integer vector (`0`/`1`) of length `B * N_max` indicating subgroup
#'   membership.
#' @param X_pat_row Numeric vector of length `B * N_max * M` of patient design rows.
#' @param N_pop_vec Integer vector of length `B` with reference population counts.
#' @param X_pop_row Optional numeric vector of length `B * P_max * M` of
#'   reference population design rows.
#' @return Named list with `p_ALL`, `p_R`, `p_NR` (`B * S_used` vectors) and
#'   `p_pop_mean` (`B * P_max` vector).
#' @export
brmscuda_score_subgroups <- function(
    family_id = 0L,
    dev_id = 0L,
    B,
    N_max,
    P_max,
    M,
    S_used,
    N_vec,
    in_R,
    X_pat_row,
    N_pop_vec,
    X_pop_row = NULL
) {
  sc <- brmscuda_group_epred(family_id, dev_id, B, N_max, P_max, M, S_used, N_vec, in_R, X_pat_row, N_pop_vec, X_pop_row)
  stats::setNames(sc[c("mean_all", "mean_in", "mean_out", "new_mean")], c("p_ALL", "p_R", "p_NR", "p_pop_mean"))
}

#' Fit a Bayesian `brms` model on GPU using native CUDA dynamic NUTS
#'
#' Parses standard `brms` formulas (38 families across GLM, hierarchical/correlated
#' group-level effects, distributional regression, `s()`/`t2()` splines, exact and
#' HSGP `gp()`, monotonic/category-specific terms, ordinal, categorical, hurdle and
#' zero-inflated, censoring/truncation, measurement error, multi-membership,
#' multivariate `mvbind()`, non-linear `nl = TRUE`, `mixture()`, and `ar()`/`ma()`/`arma()`)
#' and priors, then runs dynamic multinomial No-U-Turn Sampling (NUTS) with
#' dual-averaging step-size and diagonal or dense Welford mass-matrix adaptation
#' on NVIDIA or AMD GPUs.
#'
#' @param formula A model formula, in any form that [brms::brm()] takes: a formula, a
#'   string, [brms::bf()], [brms::mvbf()], with or without the family.
#' @param data A `data.frame`, or anything that can be turned into one.
#' @param family A `brms` or `stats` family, its function or its name (38 families
#'   supported on GPU; unsupported families fall back to Stan when `fallback = "stan"`).
#'   A family in `formula` comes first. Without a family, a response of zeros and ones
#'   (or with two levels) gets `bernoulli()`, and any other `gaussian()`, the default of
#'   `brm()`; a message says which.
#' @param prior Optional `brmsprior` object created with `brms::prior()`.
#' @param newdata Optional `data.frame` on which to compute posterior
#'   expectations and exceedance probabilities. They are stored in
#'   `attr(fit, "brmscuda")$newdata_pred` for a `brmsfit` and in
#'   `$newdata_pred` for the other return types.
#' @param theta Numeric threshold for `pr_exceed = Pr(mu >= theta | y)` when
#'   `newdata` is supplied.
#' @param chains Integer number of Markov chains (default `4L`).
#' @param warmup Integer warmup iterations per chain (default: half of `iter`, as in
#'   [brms::brm()]).
#' @param iter Integer total iterations per chain including warmup (default
#'   `1200L`, yielding `(iter - warmup) / thin` post-warmup draws per chain).
#' @param thin Integer thinning interval (default `1L`).
#' @param adapt_delta Numeric target NUTS acceptance probability (default `0.95`).
#' @param max_treedepth Integer maximum binary tree depth (default `12L`).
#' @param control Optional named list of sampler controls (`adapt_delta`,
#'   `max_treedepth`, `metric`); overrides the corresponding top-level arguments
#'   and is forwarded to `brms::brm()` on the Stan fallback path.
#' @param fp32_gemv `TRUE` or `"fp32"` uses single precision for the matrix-vector
#'   products of the general engine only; `"fp64"` is `precision = "double"`. The
#'   default (`FALSE`) and `"mixed"` leave the choice to `precision`, which is
#'   faster for most models. With `engine = "legacy"`, see [brm_cuda_draws()].
#' @param seed Integer RNG seed.
#' @param device Integer 0-based index of the GPU (default `0L`), see [cuda_devices()].
#' @param metric Mass-matrix geometry: `"diag_e"` (default, diagonal Welford) or
#'   `"dense_e"` (dense Welford + Cholesky, supported for `D <= 64`).
#' @param fallback What to do when the GPU backends cannot handle the model:
#'   `"stan"` (default) emits a message naming the unsupported feature(s) and
#'   fits with `brms::brm()`, returning the Stan-fitted `brmsfit`; `"error"`
#'   stops with the same feature list. User `stanvars` always trigger fallback.
#' @param return Return object format: `"brmsfit"` (default) returns a native
#'   `brmsfit` object compatible with `summary()`, `posterior_epred()`, `loo()`,
#'   `pp_check()`, etc.; `"raw"` skips the conversion and returns a
#'   `"brmscuda_raw"` list with the model IR (`ir`) and the unconstrained draws
#'   and sampler diagnostics (`sample`), which [cuda_epred()], [cuda_linpred()]
#'   and [as_brmsfit()] accept.
#' @param engine `"auto"` (default) and `"general"` use the general engine, `"legacy"` the
#'   fixed kernel of version 0.1, which does not return a `brmsfit`.
#' @param precision Arithmetic of the general engine: `"auto"` (default) lets
#'   models with a linear predictor sample in single precision, from sufficient
#'   statistics where possible (gaussian and lognormal), which is much faster on
#'   consumer GPUs. Models without a fast path use double precision, and so do data
#'   that need more digits: the sampler measures its rounding errors and repeats the
#'   run in double precision if they are large enough to matter. `"double"` uses it
#'   for every model.
#' @param ... Further [brms::brm()] arguments. `knots`, `data2`,
#'   `drop_unused_levels`, `save_pars` and `file` / `file_refit` work on the GPU.
#'   Arguments that only control how Stan runs (`cores`, `backend`, `threads`,
#'   `refresh`, `silent`, ...) are ignored there and forwarded on the Stan
#'   fallback path. Any other argument, such as `sample_prior`, `stanvars` or
#'   a list of `init` values, selects the Stan fallback, because ignoring it would
#'   change the result. (`init = 0` and other numbers are ignored: chains start at random
#'   points between -2 and 2 on the unconstrained scale, moved and stretched to the scale of
#'   the data where that is far from 1, and again elsewhere if that fails.)
#' @return A native `brmsfit` object (default `return = "brmsfit"`), a
#'   `"brmscuda_raw"` object when `return = "raw"`, or a `"brmscuda_fit"` object
#'   when `engine = "legacy"`. A `brmsfit` from the GPU also has the class
#'   `brmsfit_cuda`, see [update.brmsfit_cuda()].
#' @seealso [brm()] for `brm(..., backend = "cuda")`, [brm_cuda_batch()] for many datasets.
#' @export
brm_cuda <- function(
    formula,
    data,
    family = NULL,
    prior = NULL,
    newdata = NULL,
    theta = 0.0,
    chains = 4L,
    warmup = floor(iter / 2),
    iter = 1200L,
    thin = 1L,
    adapt_delta = 0.95,
    max_treedepth = 12L,
    control = NULL,
    fp32_gemv = FALSE,
    seed = 1234L,
    device = 0L,
    metric = c("diag_e", "dense_e"),
    fallback = c("stan", "error"),
    return = c("brmsfit", "raw"),
    engine = c("auto", "general", "legacy"),
    precision = c("auto", "double"),
    ...
) {
  precision <- match.arg(precision)
  fallback <- match.arg(fallback)
  device <- .validate_devices(device, single = TRUE) %||% 0L
  if (device > 0L) .check_devices_exist(device)
  metric <- match.arg(metric)
  return <- match.arg(return)
  engine <- match.arg(engine)
  if (engine != "legacy") {
    if (identical(fp32_gemv, "fp64")) precision <- "double"
    fp32_gemv <- .precision_code(fp32_gemv) == 1L
  }
  dots <- list(...)
  if (inherits(dots$fit, "brmsfit")) {
    # brm(fit = ): sample the model of an earlier fit again
    old <- dots$fit
    formula <- old$formula
    data <- old$data
    prior <- old$prior
    for (a in c("data2", "save_pars", "stanvars")) dots[a] <- list(old[[a]])
    dots$knots <- attr(data, "knots")
    data_name <- attr(data, "data_name")
  } else {
    data_name <- .data_name(substitute(data))
  }
  dots$fit <- NULL
  data <- .plain_data(data)
  family <- .model_family(formula, data, family, "brm_cuda")
  if (!is.null(newdata)) newdata <- .plain_data(newdata, "newdata")
  chains <- as.integer(chains)
  iter <- as.integer(iter)
  warmup <- as.integer(warmup)
  thin <- as.integer(thin)
  if (iter <= warmup) stop("`iter` must be strictly greater than `warmup`.", call. = FALSE)
  post_per_chain <- as.integer(floor((iter - warmup) / thin))

  if (!is.null(control)) {
    if (!is.null(control$adapt_delta)) adapt_delta <- as.numeric(control$adapt_delta)
    if (!is.null(control$max_treedepth)) max_treedepth <- as.integer(control$max_treedepth)
    if (!is.null(control$metric)) metric <- match.arg(control$metric, c("diag_e", "dense_e"))
  }

  if (length(seed) != 1L) stop("`seed` must be a single number.", call. = FALSE)
  if (is.na(seed)) seed <- sample.int(.Machine$integer.max, 1L)
  withr::local_preserve_seed()   # the session's random numbers stay as they are
  seed <- as.integer(seed)

  model_args <- dots[names(dots) %in% c("knots", "data2", "drop_unused_levels")]
  settings <- list(newdata = newdata, theta = theta, chains = chains, warmup = warmup, iter = iter,
                   thin = thin, adapt_delta = adapt_delta, max_treedepth = max_treedepth,
                   fp32_gemv = fp32_gemv, device = device, metric = metric, fallback = fallback,
                   return = return, engine = engine, precision = precision)

  # `file`: as in brms, return a saved fit unless a refit is requested
  if (!is.null(dots$file)) {
    file <- .fit_file(dots$file)
    refit <- match.arg(dots$file_refit %||% getOption("brms.file_refit", "never"),
                       c("never", "always", "on_change"))
    if (refit != "always" && file.exists(file)) {
      saved <- readRDS(file)
      if (refit == "never" || (inherits(saved, "brmsfit") && !.model_changed(
        saved, formula, data, family, prior, model_args))) return(saved)
    }
    compress <- dots$file_compress %||% TRUE
    dots$file <- dots$file_refit <- NULL
    fit <- do.call(brm_cuda, c(list(formula = formula, data = data, family = family, prior = prior,
                                    seed = seed, control = control), settings, dots))
    fit <- .set_data_name(fit, data_name)
    if (inherits(fit, "brmsfit")) fit$file <- file
    saveRDS(fit, file, compress = compress)
    return(fit)
  }
  other <- .brm_args_needing_stan(dots)
  has_stanvars <- length(dots$stanvars) > 0L

  # Fit with Stan instead, or stop. `failed`: the model is supported, but its run failed.
  do_fallback <- function(reasons, failed = FALSE) {
    feat <- .fallback_reasons(reasons)
    if (identical(fallback, "error")) {
      stop("brm_cuda(): ", if (!failed) "unsupported feature(s): ", feat, call. = FALSE)
    }
    if (failed) {
      warning("brm_cuda(): ", feat, "\nFitting with Stan (brms::brm()) instead.", call. = FALSE, immediate. = TRUE)
    } else {
      message("brm_cuda(): unsupported feature(s): ", feat,
              ". Falling back to Stan (brms::brm()).")
    }
    if (!is.null(control)) {
      dots$control <- control
    } else if (!("control" %in% names(dots))) {
      dots$control <- list(adapt_delta = adapt_delta,
                           max_treedepth = max_treedepth)
    }
    dots$backend <- .stan_backend(dots$backend)
    fit <- do.call(brms::brm, c(
      list(formula = formula, data = data, family = family,
           prior = prior, chains = chains, iter = iter, warmup = warmup,
           thin = thin, seed = seed),
      dots
    ))
    .set_data_name(fit, data_name)
  }
  check <- function(...) {
    tryCatch(
      do.call(brmscuda_check, c(list(formula = formula, data = data, family = family,
                                     prior = prior, ...), model_args)),
      error = function(e) list(supported = FALSE, reasons = conditionMessage(e), ir = NULL)
    )
  }

  # chains = 0: the model without draws, as in brm()
  if (chains == 0L) {
    fit <- do.call(.brms_empty, c(list(formula, data = data, family = family, prior = prior), model_args,
                                  dots["save_pars"[!is.null(dots$save_pars)]]))
    fit$fit <- .empty_stanfit()
    settings$chains <- 4L
    return(.set_data_name(.as_cuda_fit(fit, settings), data_name))
  }

  # 1. User stanvars ALWAYS trigger fallback -- neither GPU engine runs user Stan code.
  # Still inspect brmscuda_check() so the message lists all unsupported features together.
  if (has_stanvars) {
    reasons <- "user stanvars (the GPU backends do not run user Stan code)"
    chk <- check()
    if (!isTRUE(chk$supported) && length(chk$reasons)) {
      reasons <- c(reasons, chk$reasons)
    }
    return(do_fallback(reasons))
  }
  # Likewise every other argument that changes the model or the sampler.
  if (length(other)) {
    return(do_fallback(paste0("brm() argument(s) ", paste0("`", other, "`", collapse = ", "))))
  }

  # 2. New general GPU engine path (item 15: brmscuda_check() -> brmscuda_sample()
  #    -> as_brmsfit()). Selected for engine %in% c("auto", "general").
  gen_reasons <- character(0)
  if (engine %in% c("auto", "general")) {
    chk <- check(fp32_gemv = isTRUE(fp32_gemv))
    if (isTRUE(chk$supported)) {
      samp <- tryCatch(brmscuda_sample(
        ir = chk$ir,
        chains = chains,
        warmup = warmup,
        draws = post_per_chain,
        thin = thin,
        adapt_delta = adapt_delta,
        max_treedepth = max_treedepth,
        seed = as.integer(seed),
        device = as.integer(device),
        metric = metric,
        precision = precision,
        quiet = TRUE
      ), error = function(e) e)
      if (inherits(samp, "error")) {
        return(do_fallback(if (cuda_available()) {
          paste("the GPU run failed:", conditionMessage(samp))
        } else {
          "no usable GPU, or its compiler is missing (see ?cuda_available)."
        }, failed = TRUE))
      }
      if (identical(return, "brmsfit") && any(samp$init_fail != 0L)) {
        return(do_fallback(paste0(sum(samp$init_fail != 0L), " of ", chains,
                                  " chains found no valid starting point."), failed = TRUE))
      }
      n_div <- sum(samp$divergent)
      if (n_div > 0L) {
        warning("There were ", n_div, " divergent transitions after warmup. Increasing adapt_delta above ",
                adapt_delta, " may help.", call. = FALSE)
      }
      raw_fit <- structure(
        list(ir = chk$ir, sample = samp, formula = formula, data = data,
             family = family, prior = prior,
             brm_args = c(model_args, dots["save_pars"[!is.null(dots$save_pars)]])),
        class = "brmscuda_raw"
      )
      if (identical(return, "raw")) {
        if (!is.null(newdata)) {
          raw_fit$newdata_pred <- .brmscuda_epred_summary(
            cuda_epred(raw_fit, newdata = newdata), theta)
        }
        return(raw_fit)
      }
      fit <- .raw_as_brmsfit(raw_fit)
      if (!is.null(newdata)) {
        attr(fit, "brmscuda")$newdata_pred <- .brmscuda_epred_summary(
          .epred(fit, newdata), theta,
          if (inherits(fit$formula, "mvbrmsformula")) "response" else "category")
      }
      return(.set_data_name(.as_cuda_fit(fit, settings), data_name))
    }
    gen_reasons <- chk$reasons
    if (identical(engine, "general")) {
      return(do_fallback(gen_reasons))
    }
  }

  # 3. The kernel of version 0.1 runs only on request: it returns an object of its
  #    own instead of a brmsfit.
  if (!identical(engine, "legacy")) {
    return(do_fallback(gen_reasons))
  }
  probs <- .build_plan(formula, data, family = family, prior = prior, collect = TRUE)$problems
  if (length(probs)) return(do_fallback(probs))
  brm_cuda_draws(formula, data, family = family, prior = prior, newdata = newdata, theta = theta,
                 chains = chains, warmup = warmup, iter = iter, thin = thin, adapt_delta = adapt_delta,
                 max_treedepth = max_treedepth, fp32_gemv = fp32_gemv, seed = seed, device = device)
}

# brm() arguments that change the model, the sampler or the result, and that the
# GPU engines do not implement. Names brm() does not know are passed to Stan too,
# so that brm() reports them.
.brm_args_needing_stan <- function(dots) {
  ignored <- c("cores", "refresh", "silent", "backend", "open_progress", "future",
               "threads", "opencl", "normalize", "save_model", "stan_model_args",
               "file_compress", "rename", "save_warmup", "show_messages")
  native <- c("knots", "data2", "drop_unused_levels", "save_pars", "file",
              "file_refit", "stanvars", "control", "fit")
  nms <- setdiff(names(dots), c(ignored, native))
  is_default <- function(nm) {
    v <- dots[[nm]]
    is.null(v) || (nm == "sample_prior" && (identical(v, "no") || isFALSE(v))) ||
      (nm == "algorithm" && identical(v, "sampling")) ||
      (nm == "init" && (identical(v, "random") || identical(v, "0") || (is.numeric(v) && length(v) == 1L))) ||
      (nm == "empty" && isFALSE(v))
  }
  nms[!vapply(nms, is_default, logical(1))]
}

# file_refit = "on_change": does the saved fit belong to another model or other data?
.model_changed <- function(saved, formula, data, family, prior, model_args) {
  new <- do.call(.brms_empty, c(list(formula, data = data, family = family, prior = prior), model_args))
  brms::brmsfit_needs_refit(saved, sdata = brms::standata(new), scode = brms::stancode(new),
                            data = new$data, silent = TRUE)
}

.raw_as_brmsfit <- function(x) {
  do.call(as_brmsfit, c(list(formula = x$formula, data = x$data, ir = x$ir,
                             sample = x$sample, family = x$family, prior = x$prior),
                        x$brm_args))
}

.inv_link_r <- function(family_id, eta) {
  if (family_id %in% c(0L, 1L)) return(stats::plogis(eta))
  if (family_id == 2L) return(eta)
  exp(eta)
}

#' Compute posterior linear predictor draws (`S x N_new`)
#'
#' @param object A fit returned by [brm_cuda()], in any of its return types.
#' @param newdata Optional `data.frame` of new observations. Defaults to the
#'   training dataset.
#' @return Numeric matrix `[S_draws x nrow(newdata)]` on the link scale, as
#'   [brms::posterior_linpred()].
#' @export
cuda_linpred <- function(object, newdata = NULL) {
  if (inherits(object, "brmscuda_raw")) object <- .raw_as_brmsfit(object)
  if (inherits(object, "brmsfit")) {
    return(brms::posterior_linpred(object, newdata = newdata))
  }
  if (!inherits(object, "brmscuda_fit")) {
    stop("`object` must be a fit returned by brm_cuda().", call. = FALSE)
  }
  p <- object$parsed
  X_eval <- if (is.null(newdata)) {
    p$X
  } else {
    sd_nd <- brms::standata(p$skel, newdata = newdata, check_response = FALSE)
    .assemble_design_from_standata(sd_nd, means_X = p$means_X, is_newdata = TRUE)$X
  }
  w <- object$weights
  if (p$M == 0L) {
    matrix(w[, 1L], nrow = nrow(w), ncol = nrow(X_eval))
  } else {
    tcrossprod(w[, -1L, drop = FALSE], X_eval) + w[, 1L]
  }
}

#' Compute posterior expected-value draws or summaries
#'
#' @param object A fit returned by [brm_cuda()], in any of its return types.
#' @param newdata Optional `data.frame` of new observations. Defaults to the
#'   training dataset.
#' @param summary Logical; if `FALSE` (default), returns the `[S_draws x N_new]`
#'   posterior draw matrix (matching `brms::posterior_epred()`). If `TRUE`,
#'   returns a summary `tibble` with `Estimate`, `Est.Error`, and quantiles.
#' @param probs Numeric vector of quantile probabilities when `summary = TRUE`.
#' @return Numeric matrix `[S_draws x N_new]` or a summary `tibble`.
#' @export
cuda_epred <- function(object, newdata = NULL, summary = FALSE, probs = c(0.025, 0.975)) {
  if (inherits(object, "brmscuda_raw")) object <- .raw_as_brmsfit(object)
  mu <- if (inherits(object, "brmsfit")) {
    brms::posterior_epred(object, newdata = newdata)
  } else {
    p <- object$parsed
    m <- .inv_link_r(p$family_info$family_id, cuda_linpred(object, newdata = newdata))
    if (p$family_info$family_id == 1L) {   # binomial: the expected count, as in brms
      tr <- if (is.null(newdata)) p$trials else
        brms::standata(p$skel, newdata = newdata, check_response = FALSE)$trials
      if (length(tr) != ncol(m)) stop("binomial cuda_epred() needs the trials variable in `newdata`.", call. = FALSE)
      m <- sweep(m, 2L, as.numeric(tr), `*`)
    }
    m
  }
  if (!isTRUE(summary)) return(mu)
  if (length(dim(mu)) > 2L) {
    stop("`summary = TRUE` is not available for models with several outcome ",
         "categories or responses; use `summary = FALSE`.", call. = FALSE)
  }

  est <- colMeans(mu)
  err <- apply(mu, 2L, stats::sd)
  qs <- t(apply(mu, 2L, stats::quantile, probs = probs))
  if (length(probs) == 1L) qs <- matrix(qs, ncol = 1L)
  colnames(qs) <- paste0("Q", probs * 100)
  tibble::as_tibble(cbind(Estimate = est, Est.Error = err, qs))
}

#' @importFrom posterior as_draws_array
#' @export
as_draws_array.brmscuda_fit <- function(x, ...) {
  x$draws
}

#' @export
print.brmscuda_fit <- function(x, digits = 2, ...) {
  cat(" Family: ", x$family$family, " (", x$family$link, ")\n", sep = "")
  cat("Formula: ", paste(deparse(x$formula$formula), collapse = " "), "\n", sep = "")
  cat("   Data: ", x$parsed$N, " observations | Basis M = ", x$parsed$M,
      " | State D = ", x$parsed$D, "\n", sep = "")
  cat("  Draws: ", x$mcmc_args$chains, " chains x ", x$mcmc_args$post_per_chain,
      " post-warmup (warmup = ", x$mcmc_args$warmup,
      ", GPU = ", round(x$diagnostics$gpu_ms, 1), " ms, div = ",
      x$diagnostics$n_divergent, ")\n\n", sep = "")
  sm <- posterior::summarise_draws(
    x$draws,
    "mean", "sd",
    ~stats::quantile(.x, probs = c(0.025, 0.975)),
    "rhat", "ess_bulk"
  )
  sm <- sm[sm$variable != "lp__", , drop = FALSE]
  print(sm, n = min(nrow(sm), 25L))
  invisible(x)
}

#' @method summary brmscuda_fit
#' @export
summary.brmscuda_fit <- function(object, ...) {
  posterior::summarise_draws(
    object$draws,
    "mean", "sd",
    ~stats::quantile(.x, probs = c(0.025, 0.50, 0.975)),
    "rhat", "ess_bulk", "ess_tail"
  )
}

#' @export
print.brmscuda_raw <- function(x, ...) {
  m <- x$sample$meta
  cat("brmscuda_raw: ", x$ir$family$name, " model, D = ", x$ir$D, " parameters, ",
      m$chains, " chains x ", m$draws, " draws (unconstrained scale)\n",
      "Divergent transitions: ", sum(x$sample$divergent), "\n", sep = "")
  invisible(x)
}

#' @export
print.brmscuda_batch <- function(x, ...) {
  cat("brmscuda_batch: ", x$B, " datasets | Family: ", x$family$family,
      " (", x$family$link, ")\n", sep = "")
  cat("Formula: ", paste(deparse(x$formula$formula), collapse = " "), "\n", sep = "")
  if (length(x$gpu_ms)) {
    cat("GPU busy time per device (ms): ", paste(round(x$gpu_ms, 1), collapse = ", "), "\n", sep = "")
  }
  rh <- x$diagnostics$max_rhat
  if (any(!is.na(rh))) {
    cat("Max split-Rhat across batch:   ", round(max(rh, na.rm = TRUE), 4), "\n", sep = "")
  }
  n_bad <- sum(is.na(rh) | (x$diagnostics[["init_fail"]] %||% 0L) > 0L)
  if (n_bad) cat("Failed datasets:               ", n_bad, "\n", sep = "")
  cat("Total divergent transitions:   ", sum(x$diagnostics$n_divergent), "\n", sep = "")
  invisible(x)
}

# Reasons from brmscuda_check() for use inside a fallback message, without the
# wording they have as errors of their own.
.fallback_reasons <- function(reasons) {
  reasons <- sub("^(brmscuda: )?unsupported feature\\(s\\): ", "", reasons)
  reasons <- sub("[.] Use brmscuda_check\\(\\) for a report, or let brm_cuda\\(\\) fall back[.]$", "", reasons)
  paste(reasons, collapse = "; ")
}
