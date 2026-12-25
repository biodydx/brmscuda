# Per-dataset design through brms (the "brms" prep route). Used for models whose newdata
# design depends on each dataset's own fit (smooths, GPs, group levels, poly(), scale()).
.slow_design_one <- function(b, data, newdata, a) {
  if (a$need_skel) {
    pb <- .build_plan(a$formula, data, family = a$family, prior = a$prior,
                      newdata = newdata, what = paste("Dataset", b))
    return(list(N = pb$N, Y = pb$Y, trials = pb$trials, X = pb$X, col_aux = pb$col_aux, M = pb$M,
                X_new = pb$X_new, col_names = pb$col_names, col_group = pb$col_group,
                K_fixed = pb$K_fixed))
  }
  sd_b <- suppressMessages(brms::make_standata(a$formula, data = data, family = a$family, prior = a$prior))
  des_b <- .assemble_design_from_standata(sd_b, is_newdata = FALSE)
  if (a$has_nd && a$M > 0L) {
    sd_nd_b <- suppressMessages(brms::standata(a$skel, newdata = newdata, check_response = FALSE))
    des_b$X_new <- .assemble_design_from_standata(sd_nd_b, means_X = des_b$means_X, is_newdata = TRUE)$X
  } else if (a$has_nd) {
    des_b$X_new <- matrix(0.0, nrow = nrow(newdata), ncol = 0L)
  }
  des_b
}

# Number of CPU workers for the brms prep route. options(brmscuda.prep_workers = n) sets it
# (1 = serial); by default workers are used from 64 datasets, at most 16 and one core spare.
.prep_workers <- function(n_jobs) {
  w <- getOption("brmscuda.prep_workers", NULL)
  if (is.null(w)) {
    if (n_jobs < 64L) return(1L)
    cores <- suppressWarnings(parallel::detectCores(logical = FALSE))
    if (!is.finite(cores) || is.na(cores)) cores <- 2L
    w <- min(16L, cores - 1L, (n_jobs + 15L) %/% 16L)
  }
  w <- suppressWarnings(as.integer(w))
  if (length(w) != 1L || is.na(w)) stop("options(brmscuda.prep_workers) must be a single whole number.", call. = FALSE)
  max(1L, min(w, n_jobs))
}

# Designs for datasets `idx` in parallel (PSOCK, works on Windows). The same code runs in
# each worker, so the designs are identical to the serial route. Returns NULL to fall back
# to the serial route (one worker, cluster failure, or any error, which the serial route
# then reports with its usual message).
.par_slow_designs <- function(idx, data_list, newdata_list, args) {
  w <- .prep_workers(length(idx))
  if (w <= 1L) return(NULL)
  cl <- tryCatch(.batch_cluster(w), error = function(e) NULL)
  if (is.null(cl)) return(NULL)
  on.exit(parallel::stopCluster(cl), add = TRUE)
  verbose <- isTRUE(getOption("brmscuda.verbose", TRUE))
  if (verbose) message(sprintf("brmscuda: preparing %d datasets through brms on %d CPU workers.", length(idx), w))
  opts <- options()[grep("^brmscuda\\.", names(options()))]
  chunks <- split(idx, cut(seq_along(idx), min(length(idx), 4L * w), labels = FALSE))
  jobs <- lapply(chunks, function(ii) list(
    b = ii, data = data_list[ii],
    newdata = if (isTRUE(args$has_nd)) newdata_list[ii] else vector("list", length(ii))
  ))
  res <- tryCatch({
    # Set .libPaths() on workers using a baseenv() closure BEFORE sending any
    # brmscuda namespace function, otherwise deserialising the namespace function
    # loads whatever brmscuda sits in the default library first.
    set_libs <- function(libs) { .libPaths(libs); NULL }
    environment(set_libs) <- baseenv()
    parallel::clusterCall(cl, set_libs, .libPaths())
    parallel::clusterCall(cl, .prep_worker_init, opts, args)
    out <- parallel::clusterApplyLB(cl, jobs, .prep_worker_job)
    unlist(out, recursive = FALSE)
  }, error = function(e) {
    if (verbose) message("brmscuda: parallel preparation failed (", conditionMessage(e), "); preparing serially.")
    NULL
  })
  if (is.null(res) || length(res) != length(idx)) return(NULL)
  res
}

# Worker-side helpers. Top-level (namespace) functions, so serialising them sends a
# reference to the brmscuda namespace, not the calling frame and its data.
# The shared arguments (formula, priors, skeleton) are sent once per worker.
.prep_worker_init <- function(o, a) {
  options(o)
  suppressPackageStartupMessages(loadNamespace("brmscuda"))
  .BRMSCUDA_ENV$prep_args <- a
  NULL
}

.prep_worker_job <- function(job) {
  a <- .BRMSCUDA_ENV$prep_args
  lapply(seq_along(job$b), function(k) .slow_design_one(job$b[k], job$data[[k]], job$newdata[[k]], a))
}
