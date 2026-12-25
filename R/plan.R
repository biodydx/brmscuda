# Shared model resolution and validation ------------------------------------------
#
# brmscuda_parse_model() (the execution plan) and brmscuda_check_model() (the support
# check) both run .build_plan(), so a model the checker accepts is a model the parser
# builds, with the same family, GP settings, priors and finiteness checks.

.DEFAULT_LINKS <- c(bernoulli = "logit", binomial = "logit", gaussian = "identity", poisson = "log")

# Family name and link of a family given as a string, a family function or a family
# object; the link is the family's default when none is given.
.family_key <- function(family) {
  if (is.function(family)) family <- family()
  if (is.character(family)) {
    nm <- tolower(family[1L])
    return(c(family = nm, link = .DEFAULT_LINKS[[nm]] %||% NA_character_))
  }
  nm <- tolower(family$family %||% NA_character_)
  ln <- tolower(family$link %||% (.DEFAULT_LINKS[[nm]] %||% NA_character_))
  c(family = nm, link = ln)
}

.fmt_family <- function(k) paste0(k[["family"]], "(", k[["link"]], ")")

# The family the model is fitted with. A family inside a brmsformula (bf(y ~ x, family
# = ...)) is what brms uses, so it wins over the default; a separate `family` argument
# that disagrees with it is an error. Returns .map_family_id()'s descriptor.
.resolve_family <- function(formula, family = NULL, default = brms::bernoulli()) {
  embedded <- if (inherits(formula, "brmsformula")) formula$family else NULL
  if (!is.null(embedded) && !is.null(family)) {
    a <- .family_key(embedded); b <- .family_key(family)
    if (!identical(unname(a), unname(b))) {
      stop("conflicting families: the formula has ", .fmt_family(a), " but `family` is ",
           .fmt_family(b), "; give the family in one place only", call. = FALSE)
    }
  }
  .map_family_id(embedded %||% family %||% default)
}

# brms's validated GP description (from its model frame): covariance, isotropy, basis
# size, boundary factor and by-variables of the gp() term. Never guesses: returns a
# problem string when brms's resolved description is unavailable or unsupported.
.GP_COVS <- c("exp_quad", "matern32", "matern52", "exponential")

.resolve_gp <- function(skel, sdata, D_gp) {
  bf <- .brms_internal("brmsframe")
  fr <- if (is.null(bf)) NULL else
    tryCatch(bf(brms::brmsterms(skel$formula), data = skel$data)$dpars$mu$frame$gp, error = function(e) NULL)
  if (is.null(fr) || !NROW(fr)) {
    return("could not read the gp() term's settings from brms (needed to choose the covariance function)")
  }
  if (NROW(fr) > 1L) return("more than one gp() term is not supported")
  probs <- character(0)
  cov <- as.character(unlist(fr$cov)[1L])
  iso <- unlist(fr$iso)[1L]
  k <- unlist(fr$k)[1L]
  byv <- unlist(fr$byvars[[1L]])
  if (length(byv)) probs <- c(probs, "gp(..., by = ) terms are not supported")
  if (is.na(cov) || !cov %in% .GP_COVS) {
    probs <- c(probs, sprintf("gp(cov = '%s') is not supported (supported: %s)", cov, paste(.GP_COVS, collapse = ", ")))
  }
  if (D_gp > 1L && !isTRUE(iso)) probs <- c(probs, "anisotropic gp(iso = FALSE) is not supported")
  if (is.null(k) || is.na(k) || !is.finite(k) || k < 1 || k != round(k)) {
    probs <- c(probs, "exact gp() (without k = ) is not supported; use gp(..., k = <int>, c = <num>)")
  } else if (!is.null(sdata[["Xgp_1"]]) && ncol(as.matrix(sdata[["Xgp_1"]])) != as.integer(k)^D_gp) {
    probs <- c(probs, sprintf("gp() basis has %d columns, expected k^D = %d", ncol(as.matrix(sdata[["Xgp_1"]])),
                              as.integer(k)^D_gp))
  }
  if (length(probs)) return(probs)
  list(cov = cov, iso = isTRUE(iso), k = as.integer(k))
}

# Correlated group-level coefficients, from brms's resolved group-level frame (one row
# per coefficient, with its id and correlation flag): an id with more than one
# coefficient and cor = TRUE is a correlated block, whatever the formula syntax
# ((1 + x | g), (0 + factor(a) | g), (1 | p | g) + (0 + x | p | g), ...).
.correlated_re <- function(skel) {
  bf <- .brms_internal("brmsframe")
  re <- if (is.null(bf)) NULL else
    tryCatch(bf(brms::brmsterms(skel$formula), data = skel$data)$dpars$mu$frame$re, error = function(e) e)
  if (inherits(re, "error") || (is.null(re) && !is.null(brms::brmsterms(skel$formula)$dpars$mu$re))) {
    return("could not read the group-level structure from brms")
  }
  if (is.null(re) || !NROW(re)) return(character(0))
  n_id <- table(re$id)
  cor_id <- tapply(as.logical(re$cor), re$id, any)
  bad <- names(n_id)[n_id > 1L & cor_id[names(n_id)]]
  if (!length(bad)) return(character(0))
  grp <- unique(re$group[re$id %in% bad])
  sprintf(paste0("correlated group-level effects for '%s' are not supported (a term like (1 + x | g) or ",
                 "(0 + factor(a) | g) with several coefficients); use || for uncorrelated effects, e.g. (1 + x || g)"),
          grp)
}

# Parameter domains of the supported prior distributions. `args` as in the prior string.
.prior_domain_problem <- function(fn, args) {
  if (!all(is.finite(args))) return("all prior arguments must be finite")
  bad <- switch(fn,
    normal      = if (args[2L] <= 0) "normal(mu, sigma) needs sigma > 0",
    student_t   = c(if (args[1L] <= 0) "student_t(nu, mu, sigma) needs nu > 0",
                    if (args[3L] <= 0) "student_t(nu, mu, sigma) needs sigma > 0"),
    exponential = if (args[1L] <= 0) "exponential(rate) needs rate > 0",
    lognormal   = if (args[2L] <= 0) "lognormal(mu, sigma) needs sigma > 0",
    inv_gamma   = c(if (args[1L] <= 0) "inv_gamma(shape, scale) needs shape > 0",
                    if (args[2L] <= 0) "inv_gamma(shape, scale) needs scale > 0"),
    NULL)
  if (length(bad)) paste(bad, collapse = "; ") else NULL
}

# The kernel's prior descriptors (what is actually sent to the GPU): fixed-effect
# (mean, sd) pairs and the hyper-prior array. Positive-parameter triplets are
# (type, p1, p2) with type 1 = half-student_t(nu = p1, scale = p2), 2 = exponential(rate
# = p1), 3 = lognormal(p1, sdlog = p2), 4 = inv_gamma(shape = p1, scale = p2),
# 5 = half-normal(sd = p2). Returns problems (empty when valid).
.native_fixed <- function(fp, M) {
  if (length(fp) == 2L * M) c(as.numeric(fp), numeric(M)) else as.numeric(fp)
}

# With `spec_ints`, only the priors that the model uses are checked: callers of
# brmscuda_run_raw() may leave the others at zero.
.check_prior_descriptors <- function(fixed_priors, hyper_priors, M = length(fixed_priors) / 2, spec_ints = NULL) {
  n_sd <- if (is.null(spec_ints)) 6L else as.integer(spec_ints[2L])
  gp <- is.null(spec_ints) || spec_ints[3L] > 0L
  sigma <- is.null(spec_ints) || spec_ints[6L] > 0L
  probs <- character(0)
  fp <- as.numeric(fixed_priors); hp <- as.numeric(hyper_priors)
  if (!length(M) || !is.finite(M) || M < 0 || M > 700 || !length(fp) %in% c(2 * M, 3 * M))
    return("fixed_priors must have length 2 * M or 3 * M for M in 0..700")
  if (!all(is.finite(fp))) probs <- c(probs, "non-finite fixed-effect prior parameters")
  else if (M && any(fp[2L * seq_len(M)] <= 0)) probs <- c(probs, "fixed-effect prior sd must be > 0")
  else if (length(fp) == 3L * M && any(fp[2L * M + seq_len(M)] < 0))
    probs <- c(probs, "fixed-effect prior degrees of freedom must be >= 0")
  if (length(hp) < 31L || !all(is.finite(hp))) return(c(probs, "non-finite or incomplete hyper-prior parameters"))
  if (hp[2L] <= 0) probs <- c(probs, "Intercept prior scale must be > 0")
  if (hp[31L] < 0) probs <- c(probs, "Intercept prior degrees of freedom must be >= 0 (0 = normal)")
  trip <- function(off, what) {
    tp <- hp[off + 1L]; a <- hp[off + 2L]; b <- hp[off + 3L]
    ok <- switch(as.character(tp), "1" = a > 0 && b > 0, "2" = a > 0, "3" = b > 0, "4" = a > 0 && b > 0,
                 "5" = b > 0, FALSE)
    if (!isTRUE(ok)) sprintf("%s prior (type %g, %g, %g) has invalid parameters", what, tp, a, b)
  }
  for (g in seq_len(n_sd)) probs <- c(probs, trip(2L + (g - 1L) * 3L, paste0("SD ", g)))
  if (gp) probs <- c(probs, trip(20L, "sdgp"), trip(23L, "lscale"))
  if (sigma) probs <- c(probs, trip(27L, "sigma"))
  probs
}

# Every number the kernel receives for one dataset must be finite. `what` names the
# dataset in the error.
.check_finite_design <- function(des, what, X_new = NULL) {
  fmt_rows <- function(rows) sprintf("row%s %s", if (length(rows) > 1L) "s" else "",
                                     paste(utils::head(rows, 5L), collapse = ", "))
  cnames <- function(X, j) {
    nm <- colnames(X)[j] %||% rep(NA_character_, length(j))
    nm[is.na(nm) | !nzchar(nm)] <- paste0("column ", j[is.na(nm) | !nzchar(nm)])
    nm
  }
  bad_col <- function(X, skip = integer(0)) {
    if (is.null(X) || !length(X)) return(NULL)
    X <- as.matrix(X)
    j <- setdiff(which(colSums(!is.finite(X)) > 0L), skip)
    if (!length(j)) return(NULL)
    sprintf("%s (%s)", paste(utils::head(cnames(X, j), 5L), collapse = ", "), fmt_rows(which(!is.finite(X[, j[1L]]))))
  }
  msgs <- character(0)
  # A non-finite raw value makes its column mean non-finite, and then every centred
  # value of the column: report those columns by the mean, not by every row.
  bad_mean <- if (!is.null(des$means_X)) which(!is.finite(des$means_X)) else integer(0)
  if (length(bad_mean)) {
    X <- as.matrix(des$X)
    nm <- if (!is.null(X) && ncol(X) >= max(bad_mean)) cnames(X, bad_mean) else paste0("column ", bad_mean)
    msgs <- c(msgs, sprintf("non-finite values in %s (an infinite or NaN value makes the centring mean non-finite)",
                            paste(utils::head(nm, 5L), collapse = ", ")))
  }
  b <- bad_col(des$X, bad_mean)
  if (!is.null(b)) msgs <- c(msgs, sprintf("non-finite values in the design matrix: %s", b))
  if (!is.null(des$Y) && !all(is.finite(des$Y))) {
    msgs <- c(msgs, sprintf("non-finite response values (%s)", fmt_rows(which(!is.finite(des$Y)))))
  }
  if (!is.null(des$col_aux) && !all(is.finite(des$col_aux))) msgs <- c(msgs, "non-finite GP spectral values")
  b <- bad_col(X_new)
  if (!is.null(b)) msgs <- c(msgs, sprintf("non-finite values in the newdata design matrix: %s", b))
  if (!length(msgs)) return(character(0))
  paste0(what, ": ", msgs, ". Check transformations such as log(), sqrt() or 1/x in the formula")
}

# Finiteness of the arrays sent to the kernel, located by dataset, row and column (all
# routes, stacked, fast and slow, end here). Padding rows are zero, so they pass.
.check_raw_finite <- function(X_row, Y, col_aux, g_in1, N_max, M, G = 0L, col_names = NULL,
                              fixed_priors = NULL, hyper_priors = NULL, N_vec = NULL,
                              spec_ints = NULL) {
  msgs <- character(0)
  cname <- function(j) if (!is.null(col_names) && length(col_names) >= j) col_names[j] else paste0("column ", j)
  where <- function(i, per_ds, per_row) {
    b <- (i - 1L) %/% per_ds + 1L; r <- ((i - 1L) %% per_ds) %/% per_row + 1L; j <- (i - 1L) %% per_row + 1L
    sprintf("dataset %d, row %d, %s", b, r, cname(j))
  }
  if (M > 0L && length(X_row)) {
    i <- which(!is.finite(X_row))
    if (length(i)) {
      ds <- (i - 1L) %/% (N_max * M) + 1L; cl <- (i - 1L) %% M + 1L
      b <- ds[1L]; j <- cl[1L]
      n_bj <- sum(ds == b & cl == j)
      whole <- !is.null(N_vec) && n_bj > 1L && n_bj == N_vec[b]
      msgs <- c(msgs, if (whole)
        sprintf("non-finite values in dataset %d, %s (an infinite or NaN value makes the centring mean non-finite)",
                b, cname(j))
      else paste0("non-finite design value at ", where(i[1L], N_max * M, M)))
      n_pairs <- nrow(unique(cbind(ds, cl)))
      if (n_pairs > 1L) msgs[length(msgs)] <- paste0(msgs[length(msgs)], sprintf(
        " (and %d more dataset/column pair%s)", n_pairs - 1L, if (n_pairs > 2L) "s" else ""))
    }
  }
  i <- which(!is.finite(Y))
  if (length(i)) msgs <- c(msgs, sprintf("non-finite response at dataset %d, row %d",
                                         (i[1L] - 1L) %/% N_max + 1L, (i[1L] - 1L) %% N_max + 1L))
  if (length(col_aux)) {
    i <- which(!is.finite(col_aux))
    if (length(i)) msgs <- c(msgs, sprintf("non-finite GP spectral value at dataset %d, %s",
                                           (i[1L] - 1L) %/% M + 1L, cname((i[1L] - 1L) %% M + 1L)))
  }
  if (length(g_in1) && G > 0L && M > 0L) {
    i <- which(!is.finite(g_in1))
    if (length(i)) msgs <- c(msgs, paste0("non-finite newdata design value at ", where(i[1L], G * M, M)))
  }
  if (!is.null(fixed_priors) || !is.null(hyper_priors)) {
    msgs <- c(msgs, .check_prior_descriptors(fixed_priors %||% numeric(0), hyper_priors, M, spec_ints))
  }
  if (length(msgs)) {
    stop(paste(msgs, collapse = "\n"),
         "\nCheck transformations such as log(), sqrt() or 1/x in the formula, and the prior values.",
         call. = FALSE)
  }
  invisible(TRUE)
}

# Largest number of draws x parameters x datasets for which diagnostics = "auto" keeps
# every parameter's draws on the host for Rhat (8 bytes each: 5e7 is about 400 MB).
# options(brmscuda.full_diag_max = ) changes it.
.full_diag_budget <- function() {
  v <- getOption("brmscuda.full_diag_max", 5e7)
  if (!is.numeric(v) || length(v) != 1L || is.na(v) || v < 0) 5e7 else v
}
