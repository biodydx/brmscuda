# Build a real `brmsfit` from GPU draws.
#
# brmscuda samples the same unconstrained parameters as the Stan program brms
# writes (see brmscuda_log_prob() and inst/validation/density_vs_stan.R). Here the
# saved unconstrained draws are mapped to every variable that Stan program
# declares (parameters, transformed parameters, generated quantities, lp__),
# packed into an rstan `stanfit`, and attached to the brms model skeleton, so
# brms methods (summary, posterior_epred, conditional_effects, loo, pp_check, ...)
# work as on a brm() fit.

# Unconstrained state draws (S x D, brmscuda order) -> named list of Stan variables,
# each an S x length matrix with Stan's flat (column-major) element names.
.stan_vars_from_state <- function(p, Q) {
  nm <- .param_names(p)
  colnames(Q) <- nm
  S <- nrow(Q)
  vars <- list(); dims <- list()
  add <- function(name, mat, dim, flat) {
    mat <- matrix(mat, nrow = S)
    colnames(mat) <- flat
    vars[[name]] <<- mat
    dims[[name]] <<- as.integer(dim)
  }
  vec_names <- function(name, n) if (n == 0L) character(0) else paste0(name, "[", seq_len(n), "]")
  cols <- function(pattern) nm[grepl(pattern, nm)]

  # ---- parameters block (brms declaration order) ----
  b_cols <- cols("^b_")
  if (length(b_cols)) add("b", Q[, b_cols], length(b_cols), vec_names("b", length(b_cols)))
  add("Intercept", Q[, "Intercept"], integer(0), "Intercept")
  bs_cols <- cols("^bs_")
  if (length(bs_cols)) add("bs", Q[, bs_cols], length(bs_cols), vec_names("bs", length(bs_cols)))

  sds_names <- sub("^log_", "", cols("^log_sds_"))            # sds_<k>_<j>
  zs_keys <- unique(sub("\\[.*", "", cols("^zs_")))            # zs_<k>_<j>
  sm_ids <- sort(unique(as.integer(sub("^sds_(\\d+)_.*", "\\1", sds_names))))
  smooth_terms <- list()
  for (k in sm_ids) {
    js <- sort(as.integer(sub("^sds_\\d+_(\\d+)$", "\\1", sds_names[grepl(paste0("^sds_", k, "_"), sds_names)])))
    for (j in js) {
      key <- paste0("zs_", k, "_", j)
      zc <- cols(paste0("^", key, "\\["))
      add(key, Q[, zc], length(zc), vec_names(key, length(zc)))
      smooth_terms[[length(smooth_terms) + 1L]] <- list(k = k, j = j, key = key)
    }
    sds_mat <- exp(Q[, paste0("log_sds_", k, "_", js), drop = FALSE])
    add(paste0("sds_", k), sds_mat, length(js), vec_names(paste0("sds_", k), length(js)))
  }
  if ("log_sdgp" %in% nm) {
    add("sdgp_1", exp(Q[, "log_sdgp"]), 1L, "sdgp_1[1]")
    add("lscale_1", exp(Q[, "log_lscale"]), c(1L, 1L), "lscale_1[1,1]")
    zc <- cols("^zgp\\[")
    add("zgp_1", Q[, zc], length(zc), vec_names("zgp_1", length(zc)))
  }
  if ("log_sigma" %in% nm) add("sigma", exp(Q[, "log_sigma"]), integer(0), "sigma")

  sd_names <- sub("^log_", "", cols("^log_sd_"))               # sd_<g>_<m>
  g_ids <- sort(unique(as.integer(sub("^sd_(\\d+)_.*", "\\1", sd_names))))
  re_terms <- list()
  for (g in g_ids) {
    ms <- sort(as.integer(sub("^sd_\\d+_(\\d+)$", "\\1", sd_names[grepl(paste0("^sd_", g, "_"), sd_names)])))
    sd_mat <- exp(Q[, paste0("log_sd_", g, "_", ms), drop = FALSE])
    add(paste0("sd_", g), sd_mat, length(ms), vec_names(paste0("sd_", g), length(ms)))
    n_lev <- length(cols(paste0("^r_", g, "_", ms[1L], "\\[")))
    # z_<g>: array[M_g] vector[N_g]; Stan flattens column-major (m fastest)
    z <- matrix(0, S, length(ms) * n_lev)
    fl <- character(length(ms) * n_lev)
    for (lev in seq_len(n_lev)) for (mi in seq_along(ms)) {
      pos <- (lev - 1L) * length(ms) + mi
      z[, pos] <- Q[, sprintf("r_%d_%d[%d]", g, ms[mi], lev)]
      fl[pos] <- sprintf("z_%d[%d,%d]", g, mi, lev)
    }
    add(paste0("z_", g), z, c(length(ms), n_lev), fl)
    re_terms[[length(re_terms) + 1L]] <- list(g = g, ms = ms, n_lev = n_lev, sd = sd_mat)
  }

  # ---- transformed parameters ----
  for (st in smooth_terms) {
    sds <- vars[[paste0("sds_", st$k)]][, st$j]
    key <- paste0("s_", st$k, "_", st$j)
    add(key, sds * vars[[st$key]], ncol(vars[[st$key]]), vec_names(key, ncol(vars[[st$key]])))
  }
  for (rt in re_terms) {
    z <- vars[[paste0("z_", rt$g)]]
    for (mi in seq_along(rt$ms)) {
      key <- sprintf("r_%d_%d", rt$g, rt$ms[mi])
      zi <- z[, (seq_len(rt$n_lev) - 1L) * length(rt$ms) + mi, drop = FALSE]
      add(key, rt$sd[, mi] * zi, rt$n_lev, vec_names(key, rt$n_lev))
    }
  }
  add("lprior", .lprior_draws(p, vars), integer(0), "lprior")

  # ---- generated quantities ----
  b_int <- vars[["Intercept"]][, 1L]
  if (!is.null(vars[["b"]])) b_int <- b_int - as.numeric(vars[["b"]] %*% p$means_X)
  add("b_Intercept", b_int, integer(0), "b_Intercept")
  list(vars = vars, dims = dims)
}

# Prior contribution `lprior` exactly as brms's Stan program computes it.
.lprior_draws <- function(p, vars) {
  hp <- p$hyper_priors
  lp <- 0
  x0 <- vars[["Intercept"]][, 1L]
  lp <- lp + if (hp[31L] > 0) stats::dt((x0 - hp[1L]) / hp[2L], df = hp[31L], log = TRUE) - log(hp[2L])
             else stats::dnorm(x0, hp[1L], hp[2L], log = TRUE)
  fx <- p$col_group == 0L
  if (any(fx)) {
    W <- cbind(vars[["b"]], vars[["bs"]])
    mu <- p$fixed_priors[2L * which(fx) - 1L]
    sdv <- p$fixed_priors[2L * which(fx)]
    df <- .native_fixed(p$fixed_priors, p$M)[2L * p$M + which(fx)]
    for (j in seq_len(ncol(W))) {
      lp <- lp + if (df[j] > 0) stats::dt((W[, j] - mu[j]) / sdv[j], df[j], log = TRUE) - log(sdv[j])
                 else stats::dnorm(W[, j], mu[j], sdv[j], log = TRUE)
    }
  }
  pos <- function(type, p1, p2, x) {
    switch(as.character(round(type)),
      "5" = stats::dnorm(x, 0, p2, log = TRUE) + log(2),
      "1" = stats::dt(x / p2, df = p1, log = TRUE) - log(p2) + log(2),
      "2" = stats::dexp(x, p1, log = TRUE),
      "3" = stats::dlnorm(x, p1, p2, log = TRUE),
      "4" = p1 * log(p2) - lgamma(p1) - (p1 + 1) * log(x) - p2 / x,
      stop("unknown prior type ", type))
  }
  # SD groups in brmscuda's scalar order (scalar_names[-1]): group g uses hp triplet g.
  sc <- p$scalar_names[-1L]
  sd_like <- sc[grepl("^(sds|sd)_", sc)]
  for (g in seq_along(sd_like)) {
    o <- 3L + (g - 1L) * 3L
    nmv <- sd_like[g]
    key <- if (grepl("^sds_", nmv)) sub("_(\\d+)$", "", nmv) else sub("_(\\d+)$", "", nmv)
    j <- as.integer(sub(".*_(\\d+)$", "\\1", nmv))
    lp <- lp + pos(hp[o], hp[o + 1L], hp[o + 2L], vars[[key]][, j])
  }
  if (!is.null(vars[["sdgp_1"]])) {
    lp <- lp + pos(hp[21L], hp[22L], hp[23L], vars[["sdgp_1"]][, 1L])
    lp <- lp + pos(hp[24L], hp[25L], hp[26L], vars[["lscale_1"]][, 1L])
  }
  if (!is.null(vars[["sigma"]])) lp <- lp + pos(hp[28L], hp[29L], hp[30L], vars[["sigma"]][, 1L])
  lp
}

# Stan's lp__ (jacobian = TRUE, constants included): log likelihood + lprior +
# std-normal terms of the standardised coefficients + log-Jacobian of the
# positive parameters (log of each value, for lower = 0 constraints).
.lp_stan <- function(x, sv) {
  v <- sv$vars
  ll <- rowSums(brms::log_lik(x))
  zs <- 0
  for (k in names(v)[grepl("^(zs_|zgp_|z_)", names(v))]) zs <- zs + rowSums(stats::dnorm(v[[k]], log = TRUE))
  jac <- 0
  for (k in names(v)[grepl("^(sds_|sd_|sdgp_|lscale_|sigma$)", names(v))]) jac <- jac + rowSums(log(v[[k]]))
  ll + v$lprior[, 1L] + zs + jac
}

# rstan's stanfit holds a random permutation of each chain's draws (used only by
# rstan::extract(permuted = TRUE)). Derive it from the fit's seed, leaving the global
# RNG state untouched, so the same seed gives the same brmsfit.
.stanfit_permutations <- function(seed, chains, n_post) {
  had <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  old <- if (had) get(".Random.seed", envir = globalenv(), inherits = FALSE) else NULL
  on.exit(if (had) assign(".Random.seed", old, envir = globalenv()) else
    rm(".Random.seed", envir = globalenv()), add = TRUE)
  set.seed(as.integer(seed) %% .Machine$integer.max, kind = "Mersenne-Twister", normal.kind = "Inversion",
           sample.kind = "Rejection")
  lapply(seq_len(chains), function(i) sample.int(n_post))
}

# Pack per-chain draws into an rstan stanfit (same layout brms builds from CmdStan CSVs).
.make_stanfit <- function(sv, lp, samp, chains, n_post, warmup, thin, seed, control, model_name) {
  if (!requireNamespace("rstan", quietly = TRUE)) {
    stop("Package 'rstan' is needed to build a brmsfit (it is installed with brms).", call. = FALSE)
  }
  pars <- names(sv$vars)
  all <- do.call(cbind, unname(sv$vars))
  all <- cbind(all, lp__ = lp)
  fnames <- colnames(all)
  par_dims <- c(sv$dims, list(lp__ = integer(0)))
  samples <- vector("list", chains)
  diag_names <- c("accept_stat__", "treedepth__", "stepsize__", "divergent__", "n_leapfrog__", "energy__")
  for (c in seq_len(chains)) {
    idx <- (c - 1L) * n_post + seq_len(n_post)
    df <- as.data.frame(all[idx, , drop = FALSE])
    names(df) <- fnames
    rownames(df) <- NULL
    sp <- samp[idx, , drop = FALSE]  # accept, stepsize, treedepth, n_leapfrog, divergent, energy
    spd <- data.frame(sp[, 1L], sp[, 3L], sp[, 2L], sp[, 5L], sp[, 4L], sp[, 6L])
    names(spd) <- diag_names
    attr(df, "sampler_params") <- spd
    attr(df, "adaptation_info") <- paste0("# Step size = ", sp[1L, 2L], "\n# (brmscuda GPU NUTS, diag_e)\n# ")
    attr(df, "args") <- list(sampler_t = "NUTS(diag_e)", chain_id = c, control = control)
    attr(df, "elapsed_time") <- c(warmup = NA_real_, sample = NA_real_)
    m <- colMeans(df)
    attr(df, "mean_pars") <- m[-length(m)]
    attr(df, "mean_lp__") <- m[["lp__"]]
    samples[[c]] <- df
  }
  sim <- list(samples = samples, iter = warmup + n_post * thin, thin = thin, warmup = warmup,
              chains = chains, n_save = rep(n_post, chains), warmup2 = rep(0L, chains),
              permutation = .stanfit_permutations(seed, chains, n_post),
              pars_oi = c(pars, "lp__"), dims_oi = par_dims, fnames_oi = fnames,
              n_flatnames = length(fnames))
  sargs <- lapply(seq_len(chains), function(c) list(
    chain_id = c, iter = warmup + n_post * thin, thin = thin, seed = as.character(seed),
    warmup = warmup, init = "random", algorithm = "NUTS", sampler_t = "NUTS(diag_e)",
    method = "sampling", control = control, engine = "nuts", metric = "diag_e"))
  cxxdso_class <- "cxxdso"
  attr(cxxdso_class, "package") <- "rstan"
  null_dso <- methods::new(cxxdso_class, sig = list(character(0)), dso_saved = FALSE,
                           dso_filename = character(0), modulename = character(0),
                           system = R.version$system, cxxflags = character(0),
                           .CXXDSOMISC = new.env(parent = emptyenv()))
  null_sm <- methods::new("stanmodel", model_name = model_name, model_code = character(0),
                          model_cpp = list(), dso = null_dso)
  methods::new("stanfit", model_name = model_name, model_pars = c(pars, "lp__"),
               par_dims = par_dims, mode = 0L, sim = sim, inits = list(), stan_args = sargs,
               stanmodel = null_sm, date = format(Sys.time(), "%a %b %d %X %Y"),
               .MISC = new.env(parent = emptyenv()))
}

# brm() arguments brm_cuda() accepts in `...`, as an allowlist with exact names (no
# partial matching). Ignored ones have no effect on the GPU sampler; the others are
# accepted only at the value that means "brms's default behaviour".
.BRM_ARGS_IGNORED <- c("cores", "backend", "threads", "refresh", "silent", "open_progress", "opencl",
                       "future", "save_model", "stan_model_args", "file_compress")
.BRM_ARGS_DEFAULT_ONLY <- list(
  sample_prior = function(x) identical(x, "no") || isFALSE(x),
  stanvars = is.null, data2 = is.null, knots = is.null, stan_funs = is.null,
  algorithm = function(x) identical(x, "sampling"),
  save_pars = is.null,
  init = function(x) is.null(x) || identical(x, "random"),
  inits = function(x) is.null(x) || identical(x, "random"),
  normalize = isTRUE,
  drop_unused_levels = isTRUE,
  sparse = function(x) is.null(x) || isFALSE(x),
  empty = isFALSE,
  fit = function(x) identical(x, NA)
)
.BRM_CONTROL_OK <- c("adapt_delta", "max_treedepth")

# Problems with brm_cuda()'s `...` and `control`; character(0) when all is fine.
.brm_args_unsupported <- function(args, control = NULL) {
  bad <- character(0)
  nms <- names(args) %||% rep("", length(args))
  if (any(!nzchar(nms))) bad <- c(bad, "unnamed arguments in `...`")
  for (nm in nms[nzchar(nms)]) {
    if (nm %in% .BRM_ARGS_IGNORED) next
    ok <- .BRM_ARGS_DEFAULT_ONLY[[nm]]
    if (is.null(ok)) {
      bad <- c(bad, sprintf("`%s` (not a brm() argument brm_cuda() supports; names must be exact)", nm))
    } else if (!isTRUE(ok(args[[nm]]))) {
      bad <- c(bad, sprintf("`%s` other than its default", nm))
    }
  }
  if (!is.null(control)) {
    if (!is.list(control)) {
      bad <- c(bad, "`control` must be a list")
    } else {
      cn <- names(control) %||% rep("", length(control))
      extra <- cn[!cn %in% .BRM_CONTROL_OK]
      if (length(extra)) {
        bad <- c(bad, sprintf("control element%s %s (supported: adapt_delta, max_treedepth; names must be exact)",
                              if (length(extra) > 1L) "s" else "",
                              paste0("`", ifelse(nzchar(extra), extra, "<unnamed>"), "`", collapse = ", ")))
      }
    }
  }
  bad
}

#' Fit a brms model on the GPU and get a brmsfit back
#'
#' A drop-in for [brms::brm()]: the same arguments, and the result is a regular
#' `brmsfit`, so `summary()`, `posterior_epred()`, `conditional_effects()`,
#' `loo()`, `pp_check()`, `as_draws_df()` and the rest of brms work as usual.
#' brms builds the model (no Stan compilation); brmscuda's GPU NUTS sampler
#' draws from exactly the log density of the Stan program brms would run (see
#' [brmscuda_log_prob()]); the draws are then put back into brms's format.
#'
#' Only models listed by [brmscuda_supported()] can be fitted; anything else
#' stops with the reason. One fit is no faster than Stan on a CPU: the gain is
#' for many fits, see [brm_cuda_batch()].
#'
#' Differences from `brm()`: no prior on `b` means `normal(0, 5)` instead of a
#' flat prior (the returned fit's prior reflects this); `energy__` in the sampler
#' diagnostics is the Hamiltonian at the start of each transition; `cores`,
#' `backend`, `threads`, `refresh`, `silent`, `open_progress`, `opencl`,
#' `future`, `save_model`, `stan_model_args` and `file_compress` are ignored;
#' `sample_prior`, `stanvars`, `stan_funs`, `data2`, `knots`, `save_pars`,
#' `init`, `normalize`, `drop_unused_levels`, `sparse`, `empty` and `fit` are
#' accepted only at their defaults, and any other argument is an error (names
#' must be exact). `control` may hold only `adapt_delta` and `max_treedepth`.
#'
#' @param formula,data,family,prior,chains,iter,warmup,thin,seed,control,... As in
#'   [brms::brm()]. `control` uses `adapt_delta` and `max_treedepth`. `family = NULL`
#'   uses the family in a `brms::bf()` formula, else `gaussian()`; a `family` that
#'   disagrees with the formula's family is an error.
#' @param fp32_gemv Precision of the matrix-vector products: `"mixed"`
#'   (default; log density in fp64, identical to Stan's), `"fp64"`, or `"fp32"`.
#' @param device 0-based CUDA device.
#' @return A `brmsfit`. GPU details are in `fit$brmscuda`.
#' @examples
#' \dontrun{
#' fit <- brm_cuda(y ~ x + (1 | g), data = d, family = bernoulli(),
#'                 prior = prior(normal(0, 1), class = b), chains = 4, iter = 2000, seed = 1)
#' summary(fit)
#' conditional_effects(fit)
#' }
#' @importFrom digest digest
#' @export
brm_cuda <- function(formula, data, family = NULL, prior = NULL, chains = 4, iter = 2000,
                     warmup = floor(iter / 2), thin = 1, seed = NA, control = NULL, ...,
                     fp32_gemv = "mixed", device = 0L) {
  dots <- list(...)
  # R partially matches named arguments to the formals before `...` (ite = -> iter):
  # require exact names.
  given <- names(as.list(sys.call()))[-1L]
  partial <- setdiff(given[nzchar(given %||% "")], c(names(formals(sys.function())), names(dots)))
  if (length(partial)) {
    stop("brm_cuda(): argument name", if (length(partial) > 1L) "s", " ", paste0("`", partial, "`", collapse = ", "),
         " must be written in full.", call. = FALSE)
  }
  bad <- .brm_args_unsupported(dots, control)
  if (length(bad)) {
    stop("brm_cuda() does not support: ", paste(bad, collapse = "; "),
         ". Fit this model with brms::brm().", call. = FALSE)
  }
  if (length(seed) != 1L) stop("`seed` must be a single whole number or NA.", call. = FALSE)
  if (is.na(seed)) seed <- sample.int(.Machine$integer.max - 1L, 1L)
  seed <- .validate_seeds(seed, 1L)
  adapt_delta <- control$adapt_delta %||% 0.8
  max_treedepth <- control$max_treedepth %||% 10L
  mc <- .validate_mcmc_args(chains, warmup, iter, thin, adapt_delta, max_treedepth)
  chains <- mc$chains; iter <- mc$iter; warmup <- mc$warmup; thin <- mc$thin
  post <- mc$post_per_chain
  device <- .validate_devices(device, single = TRUE)
  .precision_code(fp32_gemv)

  p <- .build_plan(formula, data, family = family, prior = prior, default_family = stats::gaussian())
  # The fit's prior must be the one sampled: add normal(0, 5) where brms has a flat b prior.
  ps <- brms::prior_summary(p$skel)
  if (any(p$col_group == 0L) && any(ps$class == "b" & ps$coef == "" & ps$prior %in% c("", "(flat)"))) {
    flat_b <- brms::set_prior("normal(0, 5)", class = "b")
    prior <- if (is.null(prior)) flat_b else c(prior, flat_b) # c(NULL, prior) loses the class
    p <- .build_plan(formula, data, family = family, prior = prior, default_family = stats::gaussian())
  }

  brmscuda_compile(quiet = TRUE)
  .Call(.BRMSCUDA_ENV$sym_set_capture, TRUE)
  on.exit(.Call(.BRMSCUDA_ENV$sym_set_capture, FALSE), add = TRUE)
  raw <- brmscuda_run_raw(
    spec_ints = p$spec_ints, B = 1L, N_vec = p$N, N_max = p$N, M = p$M, D = p$D,
    X_row = if (p$M > 0L) as.numeric(t(p$X)) else numeric(0), Y = p$Y, trials = p$trials,
    col_group = p$col_group, col_aux = if (p$spec_ints[3L] == 1L) p$col_aux else NULL,
    fixed_priors = p$fixed_priors, hyper_priors = p$hyper_priors,
    chains = chains, warmup = warmup, post_per_chain = post, thin = thin,
    adapt_delta = adapt_delta, max_treedepth = max_treedepth, fp32_gemv = fp32_gemv,
    seeds = seed, weights_mode = 0L, devices = device, device_weights = 1.0)
  st <- .Call(.BRMSCUDA_ENV$sym_get_state)
  S <- st[[1L]][2L]; D <- st[[1L]][3L]
  Q <- matrix(st[[2L]], nrow = S, ncol = D, byrow = TRUE)
  samp <- matrix(st[[3L]], nrow = S, ncol = 6L, byrow = TRUE)
  lp <- matrix(raw$hyper_draws, nrow = 12L)[12L, ]

  sv <- .stan_vars_from_state(p, Q)
  # lp__ as Stan reports it: brmscuda's log density drops parameter-free constants.
  sf <- .make_stanfit(sv, lp, samp, chains, post, warmup, thin, seed,
                      list(adapt_delta = adapt_delta, max_treedepth = max_treedepth), "brmscuda")
  x <- p$skel
  x$fit <- sf
  x <- utils::getFromNamespace("rename_pars", "brms")(x)
  # lp__ as Stan reports it (brms writes target += ..._lpdf, so constants are included).
  # The kernel's log density drops parameter-free constants; rebuild it exactly.
  lp_stan <- tryCatch(.lp_stan(x, sv), error = function(e) {
    warning("lp__ is brmscuda's log density without constants (exact lp__ failed: ",
            conditionMessage(e), ").", call. = FALSE)
    NULL
  })
  if (!is.null(lp_stan)) {
    for (c in seq_len(chains)) {
      x$fit@sim$samples[[c]]$lp__ <- lp_stan[(c - 1L) * post + seq_len(post)]
      attr(x$fit@sim$samples[[c]], "mean_lp__") <- mean(x$fit@sim$samples[[c]]$lp__)
    }
  }
  x$brmscuda <- list(gpu_ms = sum(raw$dev_ms), n_divergent = sum(samp[, 5L]),
                     precision = fp32_gemv, device = device, seed = seed)
  # Validation hook: keep the unconstrained draws and the Stan-named variables.
  if (isTRUE(getOption("brmscuda.keep_state"))) {
    x$brmscuda$state <- Q
    x$brmscuda$stan_vars <- sv$vars
  }
  x
}
