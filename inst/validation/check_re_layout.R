# ==============================================================================
# check_re_layout.R — stage-3 check (P3.7): the IR parameter layout must match
# the CmdStan model's variable_skeleton() for y ~ x + (1|g).
#
# This is a stage check, not a gate: it compiles a fresh Stan oracle, samples
# briefly, and compares
#   (a) parameter names + sizes (reconciling z_1's flat M_1*N_1 IR layout with
#       the skeleton's array[M_1] vector[N_1] structure via `dim`), and
#   (b) the FULL skeleton ordering, pinning the transformed-parameter order
#       (r_1_1 before lprior) that the stage-5 converter needs.
#
# Usage (container): Rscript inst/validation/check_re_layout.R
# Exit status: 0 = layout matches, 1 = mismatch or error.
# ==============================================================================

suppressMessages({
  library(brms)
  library(cmdstanr)
})

fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(fa) == 0L) stop("run with Rscript <path>/check_re_layout.R",
                            call. = FALSE)
script_path <- sub("^--file=", "", fa[[1L]])
val_dir <- dirname(script_path)
pkg_root <- normalizePath(file.path(val_dir, "..", ".."))

pkgload::load_all(pkg_root, quiet = TRUE)
source(file.path(val_dir, "g2_harness.R"))  # .g2_sample_with_retry
source(file.path(val_dir, "g2_mirrors.R"))  # .g2_skel_names

n_fail <- 0L
ok <- function(label, cond, detail = "") {
  if (isTRUE(cond)) {
    cat(sprintf("  [PASS] %s %s\n", label, detail))
  } else {
    cat(sprintf("  [FAIL] %s %s\n", label, detail))
    n_fail <<- n_fail + 1L
  }
  flush.console()
}

set.seed(20261211L)
N <- 80
d <- data.frame(y = rnorm(N), x = rnorm(N),
                g = factor(sample(letters[1:5], N, replace = TRUE)))
fml <- bf(y ~ x + (1 | g))
fam <- stats::gaussian()

# ---- 1. IR --------------------------------------------------------------------
ir <- brmscuda::brmscuda_ir(fml, data = d, family = fam)
cat("IR params:\n")
for (p in ir$params) {
  cat(sprintf("  %-10s size=%-3d q_offset=%-3d transform=%d lb=%s is_vector=%s%s\n",
              p$name, p$size, p$q_offset, p$transform,
              format(p$lb), as.integer(isTRUE(p$is_vector)),
              if (is.null(p$dim)) "" else sprintf(" dim=[%d,%d]", p$dim[1], p$dim[2])))
}
cat(sprintf("IR D=%d  re: M_1=%d N_1=%d\n", ir$D, ir$re$M_1, ir$re$N_1))
flush.console()

# ---- 2. Stan program + data (same spec) ---------------------------------------
sc <- brms::stancode(fml, data = d, family = fam)
sd <- brms::standata(fml, data = d, family = fam)
stan_dir <- file.path(pkg_root, "dev", "logs", "re_layout")
dir.create(stan_dir, showWarnings = FALSE, recursive = TRUE)
stan_file <- file.path(stan_dir, "re_layout.stan")
writeLines(sc, stan_file)

# ---- 3. Fresh compile + short sample (skeleton oracle) -------------------------
cat("Compiling Stan oracle...\n"); flush.console()
exe_file <- sub("\\.stan$", ".exe", stan_file)
if (file.exists(exe_file)) file.remove(exe_file)
mod <- cmdstanr::cmdstan_model(stan_file, compile_model_methods = TRUE)
sres <- .g2_sample_with_retry(mod, sd, 20261211L,
                              file.path(stan_dir, "sample"))
fit <- sres$fit
stopifnot(fit$metadata()$stan_variables |> length() > 0L)

# ---- 4a. parameter skeleton vs IR ----------------------------------------------
skel <- fit$variable_skeleton(FALSE, FALSE)
cat("Stan parameter skeleton:\n")
for (nm in names(skel)) {
  v <- skel[[nm]]
  if (is.list(v) && !is.numeric(v))
    cat(sprintf("  %-10s array[%d] vector[%s]\n", nm, length(v),
                paste(vapply(v, length, integer(1)), collapse = ",")))
  else
    cat(sprintf("  %-10s length %d\n", nm, length(v)))
}
flush.console()

exp_names <- vapply(ir$params, function(p) p$name, character(1))
ok("param_names", identical(names(skel), exp_names),
   sprintf("stan=[%s] ir=[%s]", paste(names(skel), collapse = " "),
           paste(exp_names, collapse = " ")))

for (p in ir$params) {
  sk <- skel[[p$name]]
  if (is.null(p$dim)) {
    # scalar or flat vector: skeleton length == IR size
    ok(sprintf("size:%s", p$name),
       identical(length(sk), as.integer(p$size)),
       sprintf("stan=%d ir=%d", length(sk), p$size))
  } else {
    # array[M_1] vector[N_1]: the IR stores it flat (row-major over
    # dim = [M_1, N_1], size = M_1 * N_1). cmdstanr presents it either flat
    # (observed for M_1 == 1: array[1] vector[N_1] -> plain numeric vector)
    # or as a list of M_1 vectors of length N_1; accept both, but the flat
    # length must always equal the IR size.
    if (is.list(sk) && !is.numeric(sk)) {
      inner <- vapply(sk, length, integer(1))
      form_ok <- identical(length(sk), as.integer(p$dim[1])) &&
        all(inner == as.integer(p$dim[2]))
      form <- sprintf("array[%d]x[%s]", length(sk),
                      paste(inner, collapse = ","))
    } else {
      form_ok <- length(sk) == prod(p$dim)
      form <- sprintf("flat %d", length(sk))
    }
    ok(sprintf("size:%s", p$name),
       form_ok && identical(length(sk), as.integer(p$size)),
       sprintf("stan=%s ir=flat %d dim=[%d,%d]", form, p$size,
               p$dim[1], p$dim[2]))
  }
}

# ---- 4b. full skeleton ordering (pins the transformed-parameter order) ---------
skel_full_names <- .g2_skel_names(fit$variable_skeleton())
cat("Full skeleton vars:", paste(skel_full_names, collapse = " "), "\n")
want <- c(exp_names, "r_1_1", "lprior", "b_Intercept")
ok("full_vars", all(want %in% skel_full_names),
   sprintf("want all of [%s]", paste(want, collapse = " ")))
# stage-5 pin: transformed parameters come after the parameters, and r_1_1
# (the group-level effect) is declared before lprior.
i_r <- match("r_1_1", skel_full_names)
i_lp <- match("lprior", skel_full_names)
ok("tpar_order", !is.na(i_r) && !is.na(i_lp) && i_r < i_lp &&
     i_r > length(exp_names),
   sprintf("r_1_1 at %d, lprior at %d, params end %d", i_r, i_lp,
           length(exp_names)))

cat("\n")
if (n_fail == 0L) {
  cat("RE LAYOUT CHECK PASS\n")
  quit(status = 0L)
} else {
  cat(sprintf("RE LAYOUT CHECK FAIL (%d)\n", n_fail))
  quit(status = 1L)
}