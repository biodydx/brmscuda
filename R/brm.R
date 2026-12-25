# Calling the GPU engines the brms way: brm(backend = "cuda"), brm_multiple(), update() ----

#' Fit brms models on the GPU with `brm()`
#'
#' `brm()` and `brm_multiple()` are the functions of the same name in brms with one more
#' backend: `backend = "cuda"` fits the model on the GPU through [brm_cuda()]. With any
#' other backend the call goes to brms unchanged. `library(brmscuda)` attaches brms too and
#' puts these versions in front of it. After `options(brms.backend = "cuda")` a script that
#' uses `brm()` runs on the GPU without any other change.
#'
#' @param formula,data,family,prior,data2,chains,iter,warmup,seed As in [brms::brm()] and
#'   [brms::brm_multiple()], with the same defaults.
#' @param combine,file,file_refit As in [brms::brm_multiple()].
#' @param ... Other arguments of the brms function and, with `backend = "cuda"`, of
#'   [brm_cuda()], such as `device`. On the GPU, `adapt_delta` is 0.95 and `max_treedepth` 12
#'   unless `control` says otherwise (Stan: 0.8 and 10).
#' @param backend `"cuda"` for the GPU (NVIDIA or AMD), or a backend of brms.
#' @return A `brmsfit`. The ones fitted on a GPU also have the class `brmsfit_cuda`, so
#'   that [update()][update.brmsfit_cuda] and the functions of brms that refit a model,
#'   such as [brms::kfold()] and [brms::reloo()], use the GPU too.
#' @examples
#' \dontrun{
#' library(brmscuda)
#' fit <- brm(count ~ zAge + zBase * Trt + (1 | patient), data = epilepsy,
#'            family = poisson(), backend = "cuda")
#' summary(fit)
#' loo(fit)
#' fit2 <- update(fit, formula. = ~ . - zAge)
#' }
#' @export
brm <- function(formula, data, family = stats::gaussian(), prior = NULL, ...,
                chains = 4, iter = getOption("brms.iter", 2000), warmup = floor(iter / 2),
                seed = NA, backend = getOption("brms.backend", "rstan")) {
  if (!identical(backend, "cuda")) {
    cl <- sys.call()
    cl[[1L]] <- quote(brms::brm)
    return(eval(cl, parent.frame()))
  }
  name <- .data_name(substitute(data))
  .set_data_name(brm_cuda(formula, data, family, prior, chains = chains, iter = iter,
                          warmup = warmup, seed = seed, ...), name)
}

#' @rdname brm
#' @export
brm_multiple <- function(formula, data, family = stats::gaussian(), prior = NULL, data2 = NULL,
                         ..., chains = 4, iter = getOption("brms.iter", 2000),
                         warmup = floor(iter / 2), seed = NA, combine = TRUE, file = NULL,
                         file_refit = getOption("brms.file_refit", "never"),
                         backend = getOption("brms.backend", "rstan")) {
  if (!identical(backend, "cuda")) {
    cl <- sys.call()
    cl[[1L]] <- quote(brms::brm_multiple)
    return(eval(cl, parent.frame()))
  }
  name <- .data_name(substitute(data))
  if (!is.null(file)) {
    if (!isTRUE(combine)) stop("Cannot use `file` if `combine` is FALSE.", call. = FALSE)
    file <- .fit_file(file)
    if (!identical(file_refit, "always") && file.exists(file)) return(readRDS(file))
  }
  sets <- .imputed_data(data, data2)
  seeds <- .brmscuda_dataset_seeds(seed, length(sets))
  fits <- lapply(seq_along(sets), function(i) {
    brm_cuda(formula, sets[[i]], family, prior, data2 = data2[[i]], chains = chains, iter = iter,
             warmup = warmup, seed = seeds[i], ...)
  })
  if (!isTRUE(combine)) return(fits)
  fit <- .combine_imputed(fits, name)
  if (!is.null(file)) {
    fit$file <- file
    saveRDS(fit, file)
  }
  fit
}

#' Refit a model on the GPU
#'
#' The [update()][stats::update] method for fits of [brm_cuda()] and `brm(backend = "cuda")`.
#' brms works out the new model as in [brms::update.brmsfit()], and the GPU fits it with the
#' settings of the old fit unless others are given.
#'
#' @param object A model fitted on the GPU.
#' @param formula.,newdata As in [brms::update.brmsfit()]. For a fit of [brm_multiple()],
#'   `newdata` is a list of data frames.
#' @param recompile Not used: compiled models are found again by themselves.
#' @param seed Random seed. By default a new one, so that the draws differ from the old ones.
#' @param backend `"cuda"`, or a backend of brms to refit the model with Stan.
#' @param ... Other arguments of [brm_cuda()] to change, such as `iter`, `prior` or `family`.
#' @return The new fit.
#' @importFrom brms brmsformula
#' @importFrom stats update
#' @export
update.brmsfit_cuda <- function(object, formula., newdata = NULL, recompile = NULL, ...,
                                seed = NA, backend = "cuda") {
  if (missing(formula.)) formula. <- NULL
  name <- if (is.null(newdata)) attr(object$data, "data_name") else .data_name(substitute(newdata))
  dots <- list(...)
  if (!is.null(dots[["data"]])) stop("Please use argument `newdata` to update the data.", call. = FALSE)
  old <- attr(object, "brmscuda")$args
  class(object) <- setdiff(class(object), "brmsfit_cuda")
  if (!is.null(newdata)) newdata <- .plain_data(newdata, "newdata")
  if (!identical(backend, "cuda")) {
    return(.set_data_name(stats::update(object, formula. = formula., newdata = newdata, recompile = TRUE,
                                        seed = seed, backend = backend, ...), name))
  }
  # brms builds the new formula, data, priors etc.; testmode = TRUE stops before the fit
  new <- stats::update(object, formula. = formula., newdata = newdata, recompile = FALSE,
                       testmode = TRUE, ...)
  if (isTRUE(dots[["chains"]] == 0)) return(.as_cuda_fit(new, old))
  args <- old
  # as in brms, the old warmup goes with the old iter
  if (!is.null(dots[["iter"]])) args$warmup <- NULL
  model <- c("family", "prior", "autocor", "data2", "knots", "drop_unused_levels", "save_pars",
             "stanvars", "sample_prior", "silent", "refresh", "testmode")
  args[setdiff(names(dots), model)] <- dots[setdiff(names(dots), model)]
  args <- c(list(formula = new$formula, data = new$data, prior = new$prior, data2 = new$data2,
                 save_pars = new$save_pars, stanvars = new$stanvars,
                 sample_prior = attr(new$prior, "sample_prior"), seed = seed),
            args)
  args$knots <- attr(new$data, "knots")
  args$drop_unused_levels <- attr(new$data, "drop_unused_levels")
  .set_data_name(do.call(brm_cuda, args), name)
}

#' @export
update.brmsfit_cuda_multiple <- function(object, formula., newdata = NULL, data2 = NULL, ..., seed = NA) {
  if (missing(formula.)) formula. <- NULL
  if (is.null(newdata)) stop("`newdata` is required to update a fit of brm_multiple().", call. = FALSE)
  name <- .data_name(substitute(newdata))
  sets <- .imputed_data(newdata, data2)
  seeds <- .brmscuda_dataset_seeds(seed, length(sets))
  class(object) <- setdiff(class(object), c("brmsfit_cuda_multiple", "brmsfit_multiple"))
  .combine_imputed(lapply(seq_along(sets), function(i) {
    stats::update(object, formula. = formula., newdata = sets[[i]], data2 = data2[[i]], seed = seeds[i], ...)
  }), name)
}

# The datasets of brm_multiple(): a list of data frames or a mids object.
.imputed_data <- function(data, data2 = NULL) {
  if (inherits(data, "mids")) {
    if (!requireNamespace("mice", quietly = TRUE)) stop("Package 'mice' is needed for `data`.", call. = FALSE)
    data <- lapply(seq_len(data$m), function(i) mice::complete(data, i))
  }
  if (is.data.frame(data) || !is.list(data) || !length(data)) {
    stop("`data` must be a list of data.frames.", call. = FALSE)
  }
  if (!is.null(data2) && length(data2) != length(data)) {
    stop("`data2` must have the same length as `data`.", call. = FALSE)
  }
  data
}

.combine_imputed <- function(fits, name) {
  fit <- .set_data_name(brms::combine_models(mlist = fits, check_data = FALSE), name)
  attr(fit, "nimp") <- length(fits)
  class(fit) <- c(if (inherits(fit, "brmsfit_cuda")) "brmsfit_cuda_multiple", "brmsfit_multiple", class(fit))
  fit
}

# ---- arguments in any form ----------------------------------------------------

# A plain data frame from whatever brm() accepts as data (tibble, data.table, list, ...).
.plain_data <- function(data, arg = "data") {
  if (missing(data) || is.null(data)) stop("Data must be specified using the `", arg, "` argument.", call. = FALSE)
  if (identical(class(data), "data.frame")) return(data)
  out <- tryCatch(as.data.frame(data), error = function(e) NULL)
  if (is.null(out)) stop("`", arg, "` must be coercible to a data.frame.", call. = FALSE)
  class(out) <- "data.frame"
  out
}

# The family of a call: the one in the formula, then the argument. Without either,
# bernoulli() for a response of zeros and ones (or with two levels), and gaussian(),
# the default of brm(), for any other.
.model_family <- function(formula, data, family, fun) {
  if (inherits(formula, "brmsformula") && !is.null(formula$family)) return(formula$family)
  if (!is.null(family)) return(family)
  if (inherits(formula, "mvbrmsformula")) {
    given <- vapply(formula$forms, function(f) !is.null(f$family), NA)
    return(if (!all(given)) stats::gaussian())
  }
  y <- tryCatch({
    f <- if (inherits(formula, "brmsformula")) formula$formula else stats::as.formula(formula)
    lhs <- f[[2L]]
    while (is.call(lhs) && identical(lhs[[1L]], quote(`|`))) lhs <- lhs[[2L]]
    eval(lhs, data, environment(f))
  }, error = function(e) NULL)
  y <- y[!is.na(y)]
  two <- length(y) > 0L && (is.logical(y) || (is.numeric(y) && all(y %in% 0:1)) ||
                              ((is.factor(y) || is.character(y)) && length(unique(y)) == 2L))
  message(fun, "(): no `family` given, using ", if (two) "bernoulli()" else "gaussian()", ".")
  if (two) brms::bernoulli() else stats::gaussian()
}

# What the user called the data, as brms prints it.
.data_name <- function(x) {
  if (!is.name(x) && !is.call(x)) return("data")
  substr(paste(deparse(x, nlines = 2L), collapse = " "), 1L, 50L)
}

.set_data_name <- function(fit, name) {
  if (inherits(fit, "brmsfit") && !is.null(name)) attr(fit$data, "data_name") <- name
  fit
}

.fit_file <- function(file) {
  if (grepl("\\.rds$", file, ignore.case = TRUE)) file else paste0(file, ".rds")
}

# ---- brms objects --------------------------------------------------------------

# The model as a brmsfit without draws. The backend is named because the option
# brms.backend may hold "cuda", which brms does not know.
.brms_empty <- function(...) {
  suppressMessages(brms::brm(..., empty = TRUE, backend = "rstan"))
}

# The Stan variables that brm() leaves out of a fit, by its `save_pars` argument.
.excluded_pars <- function(fit) {
  as.character(utils::getFromNamespace("exclude_pars", "brms")(fit))
}

# What rstan returns for chains = 0.
.empty_stanfit <- function() {
  methods::new(methods::getClass("stanfit", where = asNamespace("rstan")), mode = 2L)
}

.as_cuda_fit <- function(fit, args) {
  attr(fit, "brmscuda")$args <- args
  class(fit) <- unique(c("brmsfit_cuda", class(fit)))
  fit
}

# An exact GP is f = L z, with L the Cholesky factor of its covariance matrix plus a jitter.
# brms predicts with a jitter of 1e-12 at the old points. For a response in large units that is
# less than the rounding error of the matrix, so the draws of GPs with an amplitude above 10
# use more (exact_gp_jitter() in brmscuda_gp.cuh). L depends strongly on the jitter: these
# GPs must be predicted with the same one, draw by draw, which brms cannot do.
.gp_jitter <- function(sd2) 1e-12 * max(1, min(sd2, 1e-4 * sd2^2))

.gp_values <- function(gp, nug = NULL) {
  cov_gp <- utils::getFromNamespace("cov_gp", "brms")
  one <- function(i) {
    sd2 <- gp$sdgp[i]^2
    k <- function(...) cov_gp(..., sdgp = gp$sdgp[i], lscale = gp$lscale[i, ], cov = gp$cov)
    K <- k(gp$x)
    jitter <- .gp_jitter(sd2)
    repeat {
      U <- tryCatch(chol(K + diag(jitter, nrow(K))), error = function(e) NULL)
      if (!is.null(U)) break
      jitter <- 10 * jitter
      if (!isTRUE(jitter < 1e-6 * max(1, sd2))) {
        stop("The covariance matrix of a Gaussian process is not positive definite.", call. = FALSE)
      }
    }
    z <- gp$zgp[i, ]
    if (is.null(gp$x_new)) return(drop(crossprod(U, z)))
    # new points given the old ones
    v <- backsolve(U, k(gp$x, gp$x_new), transpose = TRUE)
    V <- k(gp$x_new) - crossprod(v) + diag(nug %||% (1e-8 * max(1, sd2)), nrow(gp$x_new))
    drop(crossprod(v, z)) + drop(crossprod(chol(V), stats::rnorm(nrow(V))))
  }
  t(matrix(vapply(seq_along(gp$sdgp), one, numeric(nrow(gp$x_new %||% gp$x))), ncol = length(gp$sdgp)))
}

# Replace the exact GPs of a brmsprep object, whose amplitudes were divided by `s`, by their
# values, in the form of an approximate GP with one basis function per point.
.gp_replace <- function(prep, s, nug) {
  one <- function(gp) {
    gp$sdgp <- gp$sdgp * s
    if (!is.null(gp$slambda)) return(gp)
    f <- .gp_values(gp, nug)
    gp[c("x_new", "yL")] <- NULL
    gp$cov <- "exp_quad"
    gp$sdgp <- rep(1, nrow(f))
    gp$lscale <- matrix(1 / sqrt(2 * pi), nrow(f), 1L)
    gp$slambda <- matrix(0, ncol(f), 1L)
    gp$zgp <- f
    gp$x <- diag(1, ncol(f))
    gp
  }
  term <- function(gp) {
    if (!isTRUE(attr(gp, "byfac"))) return(one(gp))
    gp[] <- lapply(gp, one)
    gp
  }
  for (r in names(prep$resps)) prep$resps[[r]] <- .gp_replace(prep$resps[[r]], s, nug)
  for (k in c("dpars", "nlpars")) for (p in names(prep[[k]])) {
    x <- prep[[k]][[p]]
    if (is.list(x) && length(x$gp)) prep[[k]][[p]]$gp[] <- lapply(x$gp, term)
  }
  prep
}

.epred <- function(fit, newdata = NULL) {
  class(fit) <- unique(c("brmsfit_cuda", class(fit)))
  brms::posterior_epred(fit, newdata = newdata)
}

#' @importFrom brms prepare_predictions
#' @export
prepare_predictions.brmsfit_cuda <- function(x, ..., nug = NULL) {
  class(x) <- setdiff(class(x), "brmsfit_cuda")
  v <- grep("^sdgp_", brms::variables(x), value = TRUE)
  top <- if (length(v)) max(as.matrix(x, variable = v)) else 0
  if (!isTRUE(is.finite(top) && top > 10)) return(prepare_predictions(x, ..., nug = nug))
  # brms evaluates the GPs at the old points itself; with amplitudes up to 3 that cannot fail
  s <- top / 3
  sd <- grep("^sdgp_", names(x$fit@sim$samples[[1L]]), value = TRUE)
  x$fit@sim$samples <- lapply(x$fit@sim$samples, function(chain) {
    chain[sd] <- lapply(chain[sd], `/`, s)
    chain
  })
  .gp_replace(prepare_predictions(x, ...), s, nug)
}

# The Stan backend for models that do not run on the GPU.
.stan_backend <- function(backend = NULL) {
  b <- backend %||% getOption("brms.backend", "cuda")
  if (!identical(b, "cuda")) return(b)
  ok <- requireNamespace("cmdstanr", quietly = TRUE) &&
    !is.null(tryCatch(cmdstanr::cmdstan_version(error_on_NA = FALSE), error = function(e) NULL))
  if (ok) "cmdstanr" else "rstan"
}
