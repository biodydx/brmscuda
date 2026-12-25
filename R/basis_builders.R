# Fast Native Basis Builders & Generic `brms` Formula/Prior Parser -------------

#' @importFrom rlang %||%
NULL

#' Compute the exact HSGP spectral density normalizing constant
#'
#' Matches `brms`'s `sqrt(spd_gp_<cov>(...))` constant factor `gp_c0` across
#' arbitrary input dimension `D >= 1` for isotropic Squared-Exponential
#' (`exp_quad`), Matern 3/2 (`matern32`), Matern 5/2 (`matern52`), and
#' Exponential (`exponential`) covariance kernels.
#'
#' @param cov Character scalar: `"exp_quad"`, `"matern32"`, `"matern52"`, or
#'   `"exponential"`.
#' @param D Integer dimension of the GP inputs (`>= 1`).
#' @return A list with integer `gp_cov` (`0..3`) and numeric `gp_c0`.
#' @export
hsgp_spectral_constant <- function(
    cov = c("exp_quad", "matern32", "matern52", "exponential"),
    D = 2L
) {
  cov <- match.arg(cov)
  D <- as.integer(D)
  if (D < 1L) stop("GP dimension D must be >= 1.", call. = FALSE)
  d_num <- as.numeric(D)

  if (cov == "exp_quad") {
    list(gp_cov = 0L, gp_c0 = (2.0 * pi)^(0.25 * d_num))
  } else if (cov == "matern32") {
    c2 <- (2.0^d_num * pi^(0.5 * d_num) * gamma(0.5 * (d_num + 3.0)) * 3.0^1.5) /
      (0.5 * sqrt(pi))
    list(gp_cov = 1L, gp_c0 = sqrt(c2))
  } else if (cov == "matern52") {
    c2 <- (2.0^d_num * pi^(0.5 * d_num) * gamma(0.5 * (d_num + 5.0)) * 5.0^2.5) /
      (0.75 * sqrt(pi))
    list(gp_cov = 2L, gp_c0 = sqrt(c2))
  } else {
    c2 <- (2.0^d_num * pi^(0.5 * d_num) * gamma(0.5 * (d_num + 1.0))) / sqrt(pi)
    list(gp_cov = 3L, gp_c0 = sqrt(c2))
  }
}

#' Build exact `brms`-compatible 2D HSGP training basis and eigenvalues
#'
#' Reproduces `brms`'s Hilbert-space GP (`gp(..., k = k, c = c, gr = TRUE, scale = TRUE)`)
#' basis functions and Laplacian eigenvalues down to machine precision (`< 1e-15`)
#' in pure vectorized matrix operations (~0.2 ms per dataset).
#'
#' @param df Data frame containing the two continuous covariates named in `vars`.
#' @param k Integer number of basis functions per dimension (`M = k^2`).
#' @param c Numeric boundary inflation factor (`c = 1.5` recommended; `5.0` legacy).
#' @param vars Character vector of length 2 naming the GP covariate columns.
#' @return A list containing `Phi` (`N x M`), `slambda` (`M x 2`),
#'   `sq_slambda` (length `M`), `k`, `c`, `M`, `dmax`, `cmeans`, `L`, `Ks`,
#'   `freq1`, `freq2`, and `vars`.
#' @export
build_hsgp_basis_train <- function(df, vars = c("b1_use", "b2_use"), k = 12L, c = 1.5) {
  if (length(vars) != 2L) stop("`vars` must name the two GP covariates.", call. = FALSE)
  k <- as.integer(k)
  X_raw <- cbind(as.numeric(df[[vars[1L]]]), as.numeric(df[[vars[2L]]]))
  key <- paste(X_raw[, 1L], X_raw[, 2L], sep = "\r")
  X_sub <- X_raw[!duplicated(key), , drop = FALSE]

  d1 <- outer(X_sub[, 1L], X_sub[, 1L], `-`)
  d2 <- outer(X_sub[, 2L], X_sub[, 2L], `-`)
  dmax <- sqrt(max(d1 * d1 + d2 * d2))
  if (!is.finite(dmax) || dmax <= 0) {
    stop("Degenerate GP covariates (dmax <= 0).", call. = FALSE)
  }

  X_sub_sc <- X_sub / dmax
  cmeans <- colMeans(X_sub_sc)
  X_sub_ctr <- sweep(X_sub_sc, 2L, cmeans, `-`)

  rng_all <- max(1.0, max(X_sub_ctr) - min(X_sub_ctr))
  L <- c(as.numeric(c) * rng_all, as.numeric(c) * rng_all)

  X_ctr <- sweep(X_raw / dmax, 2L, cmeans, `-`)
  m_seq <- seq_len(k)
  freq1 <- (m_seq * pi) / (2.0 * L[1L])
  freq2 <- (m_seq * pi) / (2.0 * L[2L])
  Phi1 <- (1.0 / sqrt(L[1L])) * sin(outer(X_ctr[, 1L] + L[1L], freq1, `*`))
  Phi2 <- (1.0 / sqrt(L[2L])) * sin(outer(X_ctr[, 2L] + L[2L], freq2, `*`))

  Ks <- as.matrix(expand.grid(m1 = m_seq, m2 = m_seq))
  Phi <- Phi1[, Ks[, 1L], drop = FALSE] * Phi2[, Ks[, 2L], drop = FALSE]
  slambda <- cbind(freq1[Ks[, 1L]], freq2[Ks[, 2L]])
  sq_slambda <- slambda[, 1L]^2 + slambda[, 2L]^2

  list(
    Phi = Phi,
    slambda = slambda,
    sq_slambda = sq_slambda,
    k = k,
    c = as.numeric(c),
    M = k * k,
    dmax = dmax,
    cmeans = cmeans,
    L = L,
    Ks = Ks,
    freq1 = freq1,
    freq2 = freq2,
    vars = vars
  )
}

#' Evaluate 1D axis HSGP eigenfunctions on new coordinates
#'
#' @param x_vec Numeric vector of coordinates along axis `axis`.
#' @param axis Integer `1` or `2`.
#' @param basis_info Output list from [build_hsgp_basis_train()].
#' @return Numeric matrix `[length(x_vec) x k]`.
#' @export
eval_hsgp_1d <- function(x_vec, axis, basis_info) {
  x_ctr <- (as.numeric(x_vec) / basis_info$dmax) - basis_info$cmeans[axis]
  L_d <- basis_info$L[axis]
  freq_d <- if (axis == 1L) basis_info$freq1 else basis_info$freq2
  (1.0 / sqrt(L_d)) * sin(outer(x_ctr + L_d, freq_d, `*`))
}

#' Evaluate 2D HSGP basis on arbitrary new observations
#'
#' @param newdata Data frame or named list containing the GP covariates.
#' @param basis_info Output list from [build_hsgp_basis_train()].
#' @return Numeric matrix `[nrow(newdata) x M]`.
#' @export
build_hsgp_basis_new <- function(newdata, basis_info) {
  vars <- basis_info$vars
  Phi1 <- eval_hsgp_1d(newdata[[vars[1L]]], 1L, basis_info)
  Phi2 <- eval_hsgp_1d(newdata[[vars[2L]]], 2L, basis_info)
  Ks <- basis_info$Ks
  Phi1[, Ks[, 1L], drop = FALSE] * Phi2[, Ks[, 2L], drop = FALSE]
}

#' Build centered fixed-effect design matrix matching `brms` `Xc`
#'
#' @param df Data frame containing predictor columns.
#' @param cols Character vector of predictor column names.
#' @return List with `Xc`, `means_X`, `cols`, and `K`.
#' @export
build_fixed_basis_train <- function(df, cols) {
  X <- do.call(cbind, lapply(cols, function(nm) as.numeric(df[[nm]])))
  colnames(X) <- cols
  means_X <- colMeans(X)
  Xc <- sweep(X, 2L, means_X, `-`)
  list(Xc = Xc, means_X = means_X, cols = cols, K = ncol(Xc))
}

#' Evaluate centered fixed-effect design matrix on new observations
#'
#' @param newdata Data frame or named list containing `basis_info$cols`.
#' @param basis_info Output list from [build_fixed_basis_train()].
#' @return Numeric matrix `[length(newdata[[1]]) x K]`.
#' @export
build_fixed_basis_new <- function(newdata, basis_info) {
  X <- do.call(cbind, lapply(basis_info$cols, function(nm) as.numeric(newdata[[nm]])))
  sweep(X, 2L, basis_info$means_X, `-`)
}

#' Build `brms`-compatible penalized smooth (`mgcv` `s` / `t2`) training basis
#'
#' Reproduces `brms`'s mixed-model smooth reparameterization
#' (`mgcv::smoothCon(..., absorb.cons = TRUE, modCon = 3, diagonal.penalty = TRUE)`
#' followed by `mgcv::smooth2random(..., type = 2)`).
#'
#' @param df Training data frame.
#' @param smooth_spec An `mgcv` smooth specification object such as
#'   `mgcv::s(x1, x2, bs = "tp", k = 25)` or
#'   `mgcv::t2(x1, x2, bs = "ps", k = c(8, 8))`.
#' @return List with `X_all` (`N x M`), integer `col_group` (`0` for unpenalized
#'   null-space columns `Xs`, `1..nb` for penalized random-effect blocks
#'   `Zs_1..Zs_nb`), `Ks`, `nb`, `knots`, `M`, `sm`, `re`, and `vars`.
#' @export
build_smooth_basis_train <- function(df, smooth_spec) {
  vars <- smooth_spec$term
  df_plain <- as.data.frame(lapply( stats::setNames(vars, vars), function(v) as.numeric(df[[v]]) ))
  sm <- mgcv::smoothCon(
    smooth_spec, data = df_plain, knots = NULL,
    absorb.cons = TRUE, modCon = 3, diagonal.penalty = TRUE
  )
  re <- mgcv::smooth2random(sm[[1L]], names(df_plain), type = 2)

  Xs <- re$Xf
  Zs_list <- re$rand
  Ks <- ncol(Xs)
  nb <- length(Zs_list)
  knots_vec <- vapply(Zs_list, ncol, integer(1))

  X_all <- do.call(cbind, c(list(Xs), Zs_list))
  col_group <- as.integer(c(rep(0L, Ks), rep(seq_len(nb), times = knots_vec)))

  list(
    X_all = X_all,
    col_group = col_group,
    Ks = Ks,
    nb = nb,
    knots = knots_vec,
    M = ncol(X_all),
    sm = sm[[1L]],
    re = re,
    vars = vars
  )
}

#' Predict penalized smooth design matrix on new observations
#'
#' @param newdata Data frame or named list containing `basis_info$vars`.
#' @param basis_info Output list from [build_smooth_basis_train()].
#' @return Numeric matrix `[nrow(newdata) x M]`.
#' @export
build_smooth_basis_new <- function(newdata, basis_info) {
  vars <- basis_info$vars
  nd_df <- as.data.frame(lapply(stats::setNames(vars, vars), function(v) as.numeric(newdata[[v]])))
  # The mixed-model re-parameterisation of new rows is delegated to brms (the same
  # function brms uses for its own predictions), not re-implemented here.
  s2r_pred <- utils::getFromNamespace("s2rPred", "brms")
  out <- s2r_pred(basis_info$sm, basis_info$re, nd_df)
  do.call(cbind, c(list(out$Xf), unname(out$rand)))
}

# ---- Generic `brms` Formula & Prior Parser ----------------------------------

# Names of unpenalised coefficients left with brms's flat prior (no class-wide or
# coefficient-specific b prior set).
.flat_b_columns <- function(psum, des, x_cols) {
  ps <- as.data.frame(psum)
  ps$coef[is.na(ps$coef)] <- ""
  set <- function(rows) any(nzchar(ps$prior[rows]) & ps$prior[rows] != "(flat)")
  glob <- set(ps$class == "b" & ps$coef == "")
  if (glob) return(character(0))
  out <- character(0)
  for (j in seq_len(des$K_fixed)) {
    if (!set(ps$class == "b" & ps$coef == x_cols[j])) out <- c(out, paste0("b_", x_cols[j]))
  }
  if (des$Ks > 0L) out <- c(out, paste0("bs (", des$Ks, " smooth null-space column", if (des$Ks > 1L) "s", ")"))
  out
}

.first_prior <- function(vec, default = "") {
  vec <- vec[!is.na(vec) & nzchar(vec) & vec != "(flat)"]
  if (length(vec) > 0L) vec[1L] else default
}

.parse_scalar_prior_str <- function(p_str, default = c(type = 1, p1 = 3.0, p2 = 2.5)) {
  if (length(p_str) == 0L || is.na(p_str[1L])) return(default)
  p_str <- trimws(p_str[1L])
  if (!nzchar(p_str) || p_str == "(flat)") return(default)

  cl <- tryCatch(str2lang(p_str), error = function(e) NULL)
  if (is.call(cl)) {
    fn <- as.character(cl[[1L]])
    args <- .prior_args(p_str)
    if (length(args) > 0L && all(is.finite(args))) {
      if (fn == "student_t" && length(args) == 3L) {
        return(c(type = 1, p1 = args[1L], p2 = args[3L], loc = args[2L]))
      }
      if (fn == "normal" && length(args) == 2L) {
        return(c(type = 0, p1 = args[1L], p2 = args[2L]))
      }
      if (fn == "exponential" && length(args) == 1L) {
        return(c(type = 2, p1 = args[1L], p2 = 0.0))
      }
      if (fn == "lognormal" && length(args) == 2L) {
        return(c(type = 3, p1 = args[1L], p2 = args[2L]))
      }
      if (fn == "inv_gamma" && length(args) == 2L) {
        return(c(type = 4, p1 = args[1L], p2 = args[2L]))
      }
    }
  }

  stop("Unsupported prior '", p_str, "'. See brmscuda_supported().", call. = FALSE)
}

.pos_prior_triplet <- function(p_str, default = c(1.0, 3.0, 2.5)) {
  pr <- .parse_scalar_prior_str(p_str, default = c(type = default[1L], p1 = default[2L], p2 = default[3L]))
  tp <- as.integer(pr[["type"]])
  if (tp == 0L) {
    # Exact Half-Normal(0, sd): kernel type 5
    return(c(5.0, 0.0, as.numeric(pr[["p2"]])))
  }
  c(as.numeric(tp), as.numeric(pr[["p1"]]), as.numeric(pr[["p2"]]))
}

.map_family_id <- function(family) {
  if (is.character(family)) {
    fname <- tolower(family[1L])
    link <- NULL
  } else if (is.function(family)) {
    fobj <- family()
    fname <- tolower(fobj$family)
    link <- tolower(fobj$link)
  } else {
    fname <- tolower(family$family)
    link <- tolower(family$link)
  }

  if (fname == "bernoulli") {
    if (!is.null(link) && link != "logit") stop("bernoulli family requires logit link.", call. = FALSE)
    list(family_id = 0L, has_sigma = 0L, brms_family = brms::bernoulli())
  } else if (fname == "binomial") {
    if (!is.null(link) && link != "logit") stop("binomial family requires logit link.", call. = FALSE)
    list(family_id = 1L, has_sigma = 0L, brms_family = stats::binomial())
  } else if (fname == "gaussian") {
    if (!is.null(link) && link != "identity") stop("gaussian family requires identity link.", call. = FALSE)
    list(family_id = 2L, has_sigma = 1L, brms_family = stats::gaussian())
  } else if (fname == "poisson") {
    if (!is.null(link) && link != "log") stop("poisson family requires log link.", call. = FALSE)
    list(family_id = 3L, has_sigma = 0L, brms_family = stats::poisson())
  } else {
    stop("Unsupported family '", fname, "'. Supported: bernoulli, binomial, gaussian, poisson.",
         call. = FALSE)
  }
}

.assemble_design_from_standata <- function(sdata, means_X = NULL, is_newdata = FALSE) {
  N <- as.integer(sdata[["N"]])
  blocks <- list()
  groups <- integer(0)
  col_names <- character(0)
  sd_labels <- character(0)

  # 1. Fixed effects X[, -1] centered by training means_X
  K <- as.integer(sdata[["K"]] %||% 0L)
  if (K > 1L && !is.null(sdata[["X"]])) {
    X_raw <- as.matrix(sdata[["X"]][, -1L, drop = FALSE])
    if (is.null(means_X)) means_X <- colMeans(X_raw)
    Xc <- sweep(X_raw, 2L, means_X, `-`)
    blocks[[length(blocks) + 1L]] <- Xc
    groups <- c(groups, rep(0L, ncol(Xc)))
    c_nms <- colnames(X_raw) %||% paste0("x", seq_len(ncol(Xc)))
    col_names <- c(col_names, paste0("b_", c_nms))
  } else if (is.null(means_X)) {
    means_X <- numeric(0)
  }

  # 2. Unpenalized smooth null-space Xs
  Ks <- as.integer(sdata[["Ks"]] %||% 0L)
  if (Ks > 0L && !is.null(sdata[["Xs"]])) {
    Xs <- as.matrix(sdata[["Xs"]])
    blocks[[length(blocks) + 1L]] <- Xs
    groups <- c(groups, rep(0L, ncol(Xs)))
    col_names <- c(col_names, paste0("bs_", seq_len(ncol(Xs))))
  }

  # 3. Penalized smooth random-effect matrices Zs_k_j
  n_sd <- 0L
  sm_idx <- 1L
  while (!is.null(sdata[[paste0("nb_", sm_idx)]])) {
    nb_k <- as.integer(sdata[[paste0("nb_", sm_idx)]])
    for (j in seq_len(nb_k)) {
      n_sd <- n_sd + 1L
      if (n_sd > 6L) stop("At most 6 hierarchical SD groups are supported per model.", call. = FALSE)
      Z_kj <- as.matrix(sdata[[paste0("Zs_", sm_idx, "_", j)]])
      blocks[[length(blocks) + 1L]] <- Z_kj
      groups <- c(groups, rep(n_sd, ncol(Z_kj)))
      sd_labels <- c(sd_labels, paste0("sds_", sm_idx, "_", j))
      col_names <- c(col_names, paste0("zs_", sm_idx, "_", j, "[", seq_len(ncol(Z_kj)), "]"))
    }
    sm_idx <- sm_idx + 1L
  }

  # 4. Group-level random intercepts / uncorrelated slopes (J_g, Z_g_m)
  re_idx <- 1L
  while (!is.null(sdata[[paste0("J_", re_idx)]])) {
    M_g <- as.integer(sdata[[paste0("M_", re_idx)]] %||% 1L)
    # brms sets NC_<id> > 0 for (1 + x || g) too; correlated terms are rejected
    # earlier by .check_formula() using brms's own cor flag.
    N_levels <- as.integer(sdata[[paste0("N_", re_idx)]])
    J_g <- as.integer(sdata[[paste0("J_", re_idx)]])
    for (m in seq_len(M_g)) {
      n_sd <- n_sd + 1L
      if (n_sd > 6L) stop("At most 6 hierarchical SD groups are supported per model.", call. = FALSE)
      z_vals <- as.numeric(sdata[[paste0("Z_", re_idx, "_", m)]])
      Z_ind <- matrix(0.0, nrow = N, ncol = N_levels)
      Z_ind[cbind(seq_len(N), J_g)] <- z_vals
      blocks[[length(blocks) + 1L]] <- Z_ind
      groups <- c(groups, rep(n_sd, N_levels))
      sd_labels <- c(sd_labels, paste0("sd_", re_idx, "_", m))
      col_names <- c(col_names, paste0("r_", re_idx, "_", m, "[", seq_len(N_levels), "]"))
    }
    re_idx <- re_idx + 1L
  }

  # 5. Approximate Hilbert-Space GP (`gp(..., k = k, c = c)`)
  has_gp <- 0L
  D_gp <- 0L
  sq_slambda <- NULL
  if (!is.null(sdata[["NBgp_1"]])) {
    if (!is.null(sdata[["NBgp_2"]])) {
      stop("At most one `gp()` term per formula is currently supported.", call. = FALSE)
    }
    has_gp <- 1L
    D_gp <- as.integer(sdata[["Dgp_1"]])
    Xgp <- as.matrix(sdata[["Xgp_1"]])
    if (!is.null(sdata[["Jgp_1"]]) && nrow(Xgp) != N) {
      Xgp <- Xgp[as.integer(sdata[["Jgp_1"]]), , drop = FALSE]
    }
    blocks[[length(blocks) + 1L]] <- Xgp
    groups <- c(groups, rep(100L, ncol(Xgp)))
    col_names <- c(col_names, paste0("zgp[", seq_len(ncol(Xgp)), "]"))
    sl_mat <- as.matrix(sdata[["slambda_1"]])
    sq_slambda <- rowSums(sl_mat * sl_mat)
  } else if (!is.null(sdata[["Dgp_1"]]) && is.null(sdata[["NBgp_1"]])) {
    stop("Exact O(N^3) GP (`gp()` without basis size `k`) is not supported; specify `gp(..., k = 12, c = 1.5)`.",
         call. = FALSE)
  }

  X_full <- if (length(blocks) > 0L) do.call(cbind, blocks) else matrix(0.0, nrow = N, ncol = 0L)
  M <- ncol(X_full)
  col_aux <- numeric(M)
  if (has_gp == 1L && length(sq_slambda) > 0L) {
    col_aux[groups == 100L] <- sq_slambda
  }

  list(
    N = N,
    M = M,
    X = X_full,
    means_X = means_X,
    K_fixed = if (K > 1L) (K - 1L) else 0L,
    Ks = Ks,
    n_sd = n_sd,
    sd_labels = sd_labels,
    has_gp = has_gp,
    D_gp = D_gp,
    col_group = as.integer(groups),
    col_aux = col_aux,
    col_names = col_names,
    Y = if (!is_newdata && !is.null(sdata[["Y"]])) as.numeric(sdata[["Y"]]) else NULL,
    trials = if (!is.null(sdata[["trials"]])) as.integer(sdata[["trials"]]) else NULL
  )
}

#' Parse a `brms` formula, family, and priors into a `brmscuda` execution plan
#'
#' Validates the model with `brms::brm(..., empty = TRUE)` and extracts exact
#' `brms` design matrices, smooth penalties, group-level indicators, HSGP
#' eigenfunctions, and prior hyperparameters.
#'
#' @param formula A formula or `brms::brmsformula` object.
#' @param data A `data.frame` containing model variables.
#' @param family Model family: `brms::bernoulli()`, `stats::binomial()`,
#'   `stats::gaussian()`, or `stats::poisson()`. `NULL` (default) uses the family
#'   given in a `brms::bf(..., family = )` formula, else `bernoulli()`. A family
#'   given both in the formula and here must agree.
#' @param prior Optional `brmsprior` object created via `brms::prior()`.
#' @param newdata Optional `data.frame` for on-GPU posterior prediction.
#' @return A structured list describing the compiled model layout and matrices.
#' @export
brmscuda_parse_model <- function(
    formula,
    data,
    family = NULL,
    prior = NULL,
    newdata = NULL
) {
  .build_plan(formula, data, family = family, prior = prior, newdata = newdata)
}

# The execution plan, or (collect = TRUE) list(plan, problems) with every problem found.
.build_plan <- function(formula, data, family = NULL, prior = NULL, newdata = NULL,
                        default_family = brms::bernoulli(), collect = FALSE, what = "data") {
  probs <- character(0)
  fail <- function(p) {
    if (collect) return(list(plan = NULL, problems = unique(c(probs, p))))
    .stop_unsupported(p)
  }
  fam_info <- tryCatch(.resolve_family(formula, family, default_family), error = function(e) e)
  if (inherits(fam_info, "error")) return(fail(conditionMessage(fam_info)))
  if (inherits(formula, "mvbrmsformula")) return(fail("multivariate models are not supported"))
  bf_obj <- if (inherits(formula, "brmsformula")) formula else brms::bf(formula)

  # Silence brms chatter, but pass on warnings that mean a user prior is being ignored
  # (e.g. a global `lscale` prior shadowed by brms's per-coefficient default).
  skel <- tryCatch(suppressMessages(withCallingHandlers(
    brms::brm(formula = bf_obj, data = data, family = fam_info$brms_family, prior = prior, empty = TRUE),
    warning = function(w) {
      if (collect || !grepl("will not be used", conditionMessage(w), fixed = TRUE)) invokeRestart("muffleWarning")
    }
  )), error = function(e) e)
  if (inherits(skel, "error")) {
    if (!collect) stop(skel)
    return(fail(paste("brms could not build the model:", conditionMessage(skel))))
  }
  # The family brms built must be the one the kernel runs.
  sk <- .family_key(skel$family)
  if (!identical(unname(sk), unname(.family_key(fam_info$brms_family)))) {
    return(fail(sprintf("internal: brms built %s but the kernel would run %s", .fmt_family(sk),
                        .fmt_family(.family_key(fam_info$brms_family)))))
  }

  sdata_tr <- brms::standata(skel)
  psum <- brms::prior_summary(skel)
  probs <- c(.check_formula(skel, sdata_tr), .check_priors(psum))
  if (length(probs)) return(fail(probs))
  des_tr <- tryCatch(.assemble_design_from_standata(sdata_tr, is_newdata = FALSE), error = function(e) e)
  if (inherits(des_tr, "error")) return(fail(conditionMessage(des_tr)))
  if (des_tr$N > 1024L) probs <- c(probs, sprintf("N = %d rows exceeds the limit of 1024 per dataset", des_tr$N))
  if (des_tr$M > 700L) probs <- c(probs, sprintf("M = %d coefficient columns exceeds the limit of 700", des_tr$M))
  if (length(probs)) return(fail(probs))

  # GP settings from brms's resolved model frame (never a guessed default).
  gp_cov <- 0L
  gp_c0 <- 1.0
  gp_k_1d <- 0L
  if (des_tr$has_gp == 1L) {
    gp <- .resolve_gp(skel, sdata_tr, des_tr$D_gp)
    if (is.character(gp)) return(fail(gp))
    spc <- hsgp_spectral_constant(gp$cov, D = des_tr$D_gp)
    gp_cov <- spc$gp_cov
    gp_c0 <- spc$gp_c0
    gp_k_1d <- gp$k
  }

  # Unpenalised coefficients (fixed effects and smooth null-space columns) with brms's
  # improper flat prior get normal(0, 5): the kernel needs a proper prior.
  M <- des_tr$M
  x_cols_all <- colnames(sdata_tr[["X"]])[-1L]
  ps_df <- as.data.frame(psum)
  ps_df$coef[is.na(ps_df$coef)] <- ""
  odd_b <- ps_df$class == "b" & nzchar(ps_df$coef) & !ps_df$coef %in% x_cols_all &
    nzchar(ps_df$prior) & ps_df$prior != "(flat)"
  if (any(odd_b)) {
    return(fail(sprintf("coefficient-specific b prior on '%s' (a smooth term) is not supported; use a class-wide b prior",
                        unique(ps_df$coef[odd_b]))))
  }
  flat_cols <- .flat_b_columns(psum, des_tr, x_cols_all)
  if (length(flat_cols)) {
    policy <- match.arg(getOption("brmscuda.flat_b", "normal_0_5"), c("normal_0_5", "error"))
    if (policy == "error") {
      return(fail(paste0("brms's flat (improper) prior on ", paste(flat_cols, collapse = ", "),
                         " is not supported with options(brmscuda.flat_b = 'error'); set prior(normal(...), class = b)")))
    }
    key <- paste(flat_cols, collapse = ",")
    if (!collect && isTRUE(getOption("brmscuda.verbose", TRUE)) && !identical(.BRMSCUDA_ENV$flat_b_msg, key)) {
      .BRMSCUDA_ENV$flat_b_msg <- key
      message("brmscuda: brms's flat prior on b replaced by normal(0, 5) for: ",
              paste(flat_cols, collapse = ", "),
              ". Set prior(normal(...), class = b) to choose it, or options(brmscuda.flat_b = 'error') ",
              "to make this an error.")
    }
  }
  fixed_priors <- rep(c(0.0, 5.0), times = M) # default Normal(0, 5) for unpenalized cols

  # Preserve the legacy location/scale layout for normal-only models.
  # For Student-t priors append one df per column (zero denotes normal).
  fixed_df <- numeric(M)
  b_global <- .first_prior(psum$prior[psum$class == "b" & psum$coef == ""], "")
  for (j in which(des_tr$col_group == 0L)) {
    prior_j <- b_global
    if (j <= des_tr$K_fixed) {
      prior_j <- .first_prior(psum$prior[psum$class == "b" & psum$coef == x_cols_all[j]], b_global)
    }
    if (!nzchar(prior_j)) next
    pr <- .parse_scalar_prior_str(prior_j)
    student <- pr[["type"]] == 1
    fixed_priors[2L * j - 1L] <- if (student) pr[["loc"]] else pr[["p1"]]
    fixed_priors[2L * j] <- pr[["p2"]]
    if (student) fixed_df[j] <- pr[["p1"]]
  }
  if (any(fixed_df > 0)) fixed_priors <- c(fixed_priors, fixed_df)

  # Hyperparameter prior array [32]
  hyper_priors <- numeric(32L)
  p_int <- .first_prior(psum$prior[psum$class == "Intercept"], "student_t(3, 0, 2.5)")
  pr_int <- .parse_scalar_prior_str(p_int, default = c(type = 1, p1 = 3.0, p2 = 2.5, loc = 0.0))
  if (pr_int[["type"]] == 0) {
    hyper_priors[1L] <- pr_int[["p1"]]
    hyper_priors[2L] <- pr_int[["p2"]]
    hyper_priors[31L] <- 0.0
  } else {
    hyper_priors[1L] <- pr_int[["loc"]] %||% 0.0
    hyper_priors[2L] <- pr_int[["p2"]]
    hyper_priors[31L] <- pr_int[["p1"]]
  }

  # Smooth / RE SD priors (up to 6)
  p_sds_def <- .first_prior(psum$prior[psum$class == "sds" & psum$coef == ""], "student_t(3, 0, 2.5)")
  p_sd_def  <- .first_prior(psum$prior[psum$class == "sd"  & psum$coef == ""], "student_t(3, 0, 2.5)")
  for (g in seq_len(6L)) {
    off <- 2L + (g - 1L) * 3L
    if (g <= des_tr$n_sd) {
      lbl <- des_tr$sd_labels[g]
      p_use <- if (startsWith(lbl, "sds_")) p_sds_def else p_sd_def
      hyper_priors[(off + 1L):(off + 3L)] <- .pos_prior_triplet(p_use)
    } else {
      hyper_priors[(off + 1L):(off + 3L)] <- c(1.0, 3.0, 2.5)
    }
  }

  # GP priors (indices 21..27 in 1-based R => 20..26 in 0-based C++)
  p_sdgp <- .first_prior(
    c(psum$prior[psum$class == "sdgp" & psum$coef != ""],
      psum$prior[psum$class == "sdgp" & psum$coef == ""]),
    "student_t(3, 0, 2.5)"
  )
  p_lsc <- .first_prior(
    c(psum$prior[psum$class == "lscale" & psum$coef != ""],
      psum$prior[psum$class == "lscale" & psum$coef == ""]),
    "inv_gamma(2.0, 0.5)"
  )
  hyper_priors[21L:23L] <- .pos_prior_triplet(p_sdgp, default = c(1.0, 3.0, 2.5))
  hyper_priors[24L:26L] <- .pos_prior_triplet(p_lsc,  default = c(4.0, 2.0, 0.5))
  hyper_priors[27L]     <- gp_c0
  # Sampler flags read by the kernel (bit 0: Stan step-size re-init, bit 1: Stan extra U-turn checks)
  hyper_priors[32L] <- as.numeric(getOption("brmscuda.nuts_flags", 0L))

  # Gaussian residual sigma prior (indices 28..30 in 1-based R => 27..29 in 0-based C++)
  p_sigy <- .first_prior(psum$prior[psum$class == "sigma"], "student_t(3, 0, 2.5)")
  hyper_priors[28L:30L] <- .pos_prior_triplet(p_sigy, default = c(1.0, 3.0, 2.5))
  probs <- .check_prior_descriptors(fixed_priors, hyper_priors, M)
  if (length(probs)) return(fail(probs))

  idx_gp    <- 1L + des_tr$n_sd
  idx_sig_y <- idx_gp + (if (des_tr$has_gp == 1L) 2L else 0L)
  idx_z     <- idx_sig_y + (if (fam_info$has_sigma == 1L) 1L else 0L)
  D_state   <- idx_z + M

  spec_ints <- as.integer(c(
    fam_info$family_id,
    des_tr$n_sd,
    des_tr$has_gp,
    gp_cov,
    des_tr$D_gp,
    fam_info$has_sigma,
    idx_gp,
    idx_z
  ))

  scalar_names <- "Intercept"
  if (des_tr$n_sd > 0L) scalar_names <- c(scalar_names, des_tr$sd_labels)
  if (des_tr$has_gp == 1L) scalar_names <- c(scalar_names, "sdgp", "lscale")
  if (fam_info$has_sigma == 1L) scalar_names <- c(scalar_names, "sigma")

  X_new <- NULL
  if (!is.null(newdata)) {
    sdata_nd <- tryCatch(brms::standata(skel, newdata = newdata, check_response = FALSE), error = function(e) e)
    if (inherits(sdata_nd, "error")) return(fail(paste("brms could not build newdata:", conditionMessage(sdata_nd))))
    des_nd <- tryCatch(.assemble_design_from_standata(sdata_nd, means_X = des_tr$means_X, is_newdata = TRUE),
                       error = function(e) e)
    if (inherits(des_nd, "error")) return(fail(conditionMessage(des_nd)))
    X_new <- des_nd$X
  }
  probs <- .check_finite_design(des_tr, what, X_new)
  if (length(probs)) {
    if (collect) return(fail(probs))
    stop(paste(probs, collapse = "\n"), call. = FALSE) # a data problem, not an unsupported model
  }

  plan <- list(
    flat_cols = flat_cols,
    skel = skel,
    formula = bf_obj,
    family_info = fam_info,
    spec_ints = spec_ints,
    D = D_state,
    M = M,
    N = des_tr$N,
    X = des_tr$X,
    Y = des_tr$Y,
    trials = des_tr$trials,
    means_X = des_tr$means_X,
    K_fixed = des_tr$K_fixed,
    col_group = des_tr$col_group,
    col_aux = des_tr$col_aux,
    col_names = des_tr$col_names,
    scalar_names = scalar_names,
    fixed_priors = fixed_priors,
    hyper_priors = hyper_priors,
    gp_k_1d = gp_k_1d,
    X_new = X_new
  )
  if (collect) list(plan = plan, problems = character(0)) else plan
}
