# Map a brmscuda unconstrained vector to Stan's named constrained parameters.
.to_stan_list <- function(q, nm) {
  v <- stats::setNames(q, nm); out <- list()
  put <- function(name, idx, val) { cur <- out[[name]]; if (is.null(cur)) cur <- numeric(0); cur[idx] <- val; out[[name]] <<- cur }
  for (k in seq_along(nm)) {
    n <- nm[k]; x <- v[[k]]
    if (n == "Intercept") out$Intercept <- x
    else if (n == "log_sigma") out$sigma <- exp(x)
    else if (n == "log_sdgp") out$sdgp_1 <- exp(x)
    else if (n == "log_lscale") out$lscale_1 <- matrix(exp(x), 1, 1)
    else if (grepl("^log_sds_", n)) { ij <- as.integer(strsplit(sub("^log_sds_", "", n), "_")[[1]]); put(paste0("sds_", ij[1]), ij[2], exp(x)) }
    else if (grepl("^log_sd_", n))  { ij <- as.integer(strsplit(sub("^log_sd_", "", n), "_")[[1]]);  put(paste0("sd_", ij[1]), ij[2], exp(x)) }
    else if (grepl("^b_", n)) put("b", length(out$b) + 1L, x)
    else if (grepl("^bs_", n)) put("bs", length(out$bs) + 1L, x)
    else if (grepl("^zs_", n)) { key <- sub("\\[.*", "", n); put(key, length(out[[key]]) + 1L, x) }
    else if (grepl("^zgp\\[", n)) put("zgp_1", length(out$zgp_1) + 1L, x)
    else if (grepl("^r_", n)) {           # r_<g>_<m>[level]  ->  z_<g> matrix [M_g x N_g], row m
      ij <- as.integer(strsplit(sub("\\[.*", "", sub("^r_", "", n)), "_")[[1]])
      lev <- as.integer(sub(".*\\[(\\d+)\\]$", "\\1", n)); key <- paste0("z_", ij[1])
      cur <- out[[key]]; if (is.null(cur)) cur <- matrix(0, 0, 0)
      if (nrow(cur) < ij[2] || ncol(cur) < lev) { nc <- max(ncol(cur), lev); nr <- max(nrow(cur), ij[2])
        m2 <- matrix(0, nr, nc); if (length(cur)) m2[seq_len(nrow(cur)), seq_len(ncol(cur))] <- cur; cur <- m2 }
      cur[ij[2], lev] <- x; out[[key]] <- cur
    } else stop("unmapped parameter ", n)
  }
  out
}

#' Compare CUDA and Stan at identical unconstrained parameter points
#'
#' Requires cmdstanr and CmdStan with model methods. Compiles the brms model
#' and uses a fixed-parameter run to initialise it. No posterior sampling.
#' @param formula,data,family,prior Model inputs as in [brmscuda_log_prob()].
#'   Supply proper priors for all slopes so the Stan and CUDA targets match.
#' @param q Numeric matrix with at least two distinct rows, in the order
#'   returned by [brmscuda_param_names()]. Defaults to 25 reproducible probes.
#' @param include_fp32 Also report single precision errors for comparison.
#' @return One row with the mean and SD of Stan minus CUDA log densities,
#'   maximum absolute and scaled gradient errors, and `pass` when both the
#'   offset SD and maximum scaled error are below 1e-8 in double precision.
#'   Gradient errors are scaled by the larger of 1 and the absolute Stan gradient.
#' @export
brmscuda_check_density <- function(formula, data, family = brms::bernoulli(),
                                   prior = NULL, q = NULL, include_fp32 = FALSE) {
  if (!requireNamespace("cmdstanr", quietly = TRUE))
    stop("Install cmdstanr and CmdStan to check densities.")
  include_fp32 <- .validate_flag(include_fp32, "include_fp32")
  plan <- brmscuda_parse_model(formula, data, family, prior)
  if (length(plan$flat_cols)) stop("Supply proper priors for all slopes.")
  pn <- .param_names(plan)
  D <- length(pn)
  if (is.null(q)) {
    q <- withr::with_seed(424242L, matrix(stats::rnorm(25L * D, sd = 0.7), 25L, D))
  }
  if (!is.matrix(q) || !is.numeric(q) || ncol(q) != D || any(!is.finite(q)) ||
      nrow(q) < 2L || nrow(unique(q)) < 2L)
    stop("Provide at least two distinct finite rows with ", D, " columns.")
  if (!is.null(colnames(q)) && !identical(colnames(q), unname(pn)))
    stop("Column names must follow brmscuda_param_names().")
  Q <- q
  cu <- brmscuda_log_prob(formula, data, family, prior, q = Q, fp32 = FALSE)
  sc <- brms::stancode(formula, data = data, family = family, prior = prior)
  sdat <- brms::standata(formula, data = data, family = family, prior = prior)
  # Plain -O2 reference build: a make/local with -march=native (+ STAN_CPP_OPTIMS) makes MinGW
  # emit misaligned AVX stack accesses, and the GP executables abort with heap corruption.
  # A preceding brm() call may have cached an executable without model methods.
  # Keep it intact and compile the validation model separately.
  build_dir <- tempfile("brmscuda_density_")
  dir.create(build_dir)
  mod <- cmdstanr::cmdstan_model(
    cmdstanr::write_stan_file(sc, dir = build_dir),
    compile_model_methods = TRUE, force_recompile = TRUE, quiet = TRUE,
    cpp_options = list(CXXFLAGS_OPTIM = "-O2", STAN_CPP_OPTIMS = "false"))
  fit <- mod$sample(data = unclass(sdat), chains = 1, iter_sampling = 1, fixed_param = TRUE, refresh = 0,
                    show_messages = FALSE, init = 0, seed = 123L)
  stopifnot(all(fit$return_codes() == 0))
  fit$init_model_methods()

  # Permutation from brmscuda coordinates to Stan's unconstrained vector
  probe <- seq(0.11, by = 0.0137, length.out = D)
  u_probe <- fit$unconstrain_variables(.to_stan_list(probe, pn))
  perm <- vapply(probe, function(v) which.min(abs(u_probe - v)), 1L)
  stopifnot(!anyDuplicated(perm), max(abs(u_probe[perm] - probe)) < 1e-12, length(u_probe) == D)

  lp_s <- numeric(nrow(Q)); g_s <- matrix(0, nrow(Q), D)
  for (i in seq_len(nrow(Q))) {
    u <- numeric(D); u[perm] <- Q[i, ]
    lp_s[i] <- fit$log_prob(u, jacobian = TRUE)
    g_s[i, ] <- as.numeric(fit$grad_log_prob(u, jacobian = TRUE))[perm]
  }
  dlp <- lp_s - cu$lp
  scaled <- function(g) max(abs(g_s - g) / pmax(1, abs(g_s)))
  out <- data.frame(params = D, lp_offset = mean(dlp), lp_offset_sd = stats::sd(dlp),
                    grad_max_abs_diff = max(abs(g_s - cu$grad)),
                    grad_max_rel_diff = scaled(cu$grad))
  if (include_fp32) {
    cu32 <- brmscuda_log_prob(formula, data, family, prior, q = Q, fp32 = TRUE)
    out$fp32_lp_sd <- stats::sd(lp_s - cu32$lp)
    out$fp32_grad_max_rel <- scaled(cu32$grad)
  }
  out$pass <- isTRUE(out$lp_offset_sd < 1e-8 && out$grad_max_rel_diff < 1e-8)
  out
}
