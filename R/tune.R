# Per-GPU tuning: NUTS kernel variant (chains per SM) and multi-GPU split.
#
# The kernel is compiled in three variants that differ only in how many chains
# (blocks) per SM the compiler must make room for (4, 8, 12): more chains per SM
# means fewer registers per thread. Which is fastest depends on the card and on
# the model size. Variants never change the arithmetic, so draws are identical
# whichever variant runs; tuning changes speed only.

.TUNE_VARIANTS <- c(4L, 8L, 12L)

.tune_file <- function() file.path(brmscuda_cache_dir(), "tune.rds")

.tune_read <- function() {
  f <- .tune_file()
  if (file.exists(f)) tryCatch(readRDS(f), error = function(e) list()) else list()
}

# Model-shape key: tuning is reused for models of a similar size and kind.
.tune_shape <- function(family_id, has_gp, prec, M, N_max) {
  m_b <- if (M <= 16L) "M<=16" else if (M <= 64L) "M<=64" else if (M <= 256L) "M<=256" else "M>256"
  n_b <- if (N_max <= 256L) "N<=256" else if (N_max <= 512L) "N<=512" else "N>512"
  paste(paste0("fam", family_id), if (has_gp) "gp" else "nogp", paste0("prec", prec), m_b, n_b, sep = "|")
}

.tune_key <- function(device_name, shape) paste(device_name, shape, sep = " || ")

.set_variant <- function(device, minb) {
  .Call(.BRMSCUDA_ENV$sym_set_variant, as.integer(device), as.integer(minb))
  invisible(NULL)
}

#' Resident NUTS chains per SM for each kernel variant
#'
#' For the kernel of `engine = "legacy"`: asks the GPU how many chains of each variant fit on one SM
#' of a device for a model with `M` design columns and `N_max` rows.
#'
#' @param device Integer 0-based CUDA device.
#' @param M,N_max Model size (design columns, rows).
#' @param fp32_gemv Precision, as in [brm_cuda()].
#' @return A data frame with `variant`, `chains_per_sm`, `sm_count`,
#'   `chains_on_gpu`.
#' @export
brmscuda_occupancy <- function(device = 0L, M = 10L, N_max = 200L, fp32_gemv = "mixed") {
  brmscuda_compile(quiet = TRUE)
  prec <- .precision_code(fp32_gemv)
  do.call(rbind, lapply(.TUNE_VARIANTS, function(v) {
    r <- .Call(.BRMSCUDA_ENV$sym_occupancy, as.integer(device),
               as.integer(c(M, N_max, prec, v)))
    data.frame(variant = v, chains_per_sm = r[1L], sm_count = r[2L], chains_on_gpu = r[1L] * r[2L])
  }))
}

#' Tune the 0.1 kernel for the GPUs in this machine
#'
#' Times a short run of your model on each GPU with each kernel variant
#' (4, 8 or 12 chains per SM), keeps the fastest per GPU, and measures each
#' GPU's throughput so multi-GPU runs split datasets by real speed. Results
#' are cached per GPU model and model shape (family, GP or not, precision,
#' size class) in `brmscuda_cache_dir()`, and [brm_cuda_draws()],
#' [brmscuda_run_raw()] and [brm_cuda_batch()] with `engine = "legacy"` use them
#' automatically (set `options(brmscuda.tune = FALSE)` to ignore the cache).
#' The other engines need no tuning: their GPUs take work as they become free.
#'
#' Tuning never changes results: variants differ only in register allocation,
#' so draws are bit-identical whichever variant runs. Precision
#' (`fp32_gemv`) is not tuned because it does change the numbers.
#'
#' @param formula,data,family,prior A representative model and dataset, as
#'   for [brm_cuda()].
#' @param devices CUDA devices to tune: `NULL` (default) the GPU a batch uses by
#'   default (the fastest), `"all"` every GPU, or a vector of 0-based device ids.
#' @param fp32_gemv Precision to tune for, as in [brm_cuda()].
#' @param n_datasets Datasets per timing run. Default: enough to fill each
#'   GPU twice at the highest variant.
#' @param chains,warmup,iter Short MCMC settings used only for timing.
#' @param adapt_delta,max_treedepth As in [brm_cuda()]; use the values you
#'   will run with, since they change tree sizes.
#' @param save Store the result in the cache (default `TRUE`).
#' @param verbose Print progress.
#' @return Invisibly, a data frame with one row per device and variant:
#'   `chains_per_sm`, `gpu_s`, `fits_per_s`, `best`.
#' @export
brmscuda_tune <- function(formula, data, family = NULL, prior = NULL,
                          devices = NULL, fp32_gemv = "mixed", n_datasets = NULL,
                          chains = 3L, warmup = 150L, iter = 250L,
                          adapt_delta = 0.95, max_treedepth = 12L,
                          save = TRUE, verbose = TRUE) {
  brmscuda_compile(quiet = TRUE)
  devs <- .BRMSCUDA_ENV$devices_df
  prec <- .precision_code(fp32_gemv)
  p <- brmscuda_parse_model(formula, data, family = family, prior = prior)
  M <- as.integer(p$M); N_max <- as.integer(p$N)
  shape <- .tune_shape(p$spec_ints[1L], p$spec_ints[3L] > 0L, prec, M, N_max)
  devices <- .resolve_devices(devices, devs, shape)

  out <- list()
  old_opt <- options(brmscuda.tune = FALSE, brmscuda.verbose = FALSE)
  on.exit(options(old_opt), add = TRUE)
  for (d in devices) {
    nm <- devs$name[match(d, devs$device_id)]
    occ <- brmscuda_occupancy(d, M, N_max, fp32_gemv)
    B <- n_datasets %||% as.integer(ceiling(2 * max(occ$chains_on_gpu) / chains))
    dl <- rep(list(data), B)
    seeds <- 7919L * seq_len(B)
    run <- function() {
      r <- suppressWarnings(brm_cuda_batch(
        formula, data_list = dl, family = family, prior = prior, chains = chains,
        warmup = warmup, iter = iter, adapt_delta = adapt_delta,
        max_treedepth = max_treedepth, fp32_gemv = fp32_gemv, seeds = seeds,
        devices = d, diagnostics = "summary", check_default_priors = FALSE, engine = "legacy"
      ))
      max(r$gpu_ms) / 1000
    }
    .set_variant(d, 8L); invisible(run())  # warm-up: compile, load, prepare data
    for (v in .TUNE_VARIANTS) {
      cps <- occ$chains_per_sm[occ$variant == v]
      if (cps < 1L) next
      .set_variant(d, v)
      s <- run()
      out[[length(out) + 1L]] <- data.frame(device_id = d, name = nm, variant = v, chains_per_sm = cps,
                                            datasets = B, gpu_s = s, fits_per_s = B / s)
      if (verbose) message(sprintf("GPU %d %s: %2d chains/SM -> %.2f s for %d fits (%.1f fits/s)",
                                   d, nm, v, s, B, B / s))
    }
    .set_variant(d, 0L)
  }
  res <- do.call(rbind, out)
  res$best <- FALSE
  for (d in unique(res$device_id)) {
    i <- which(res$device_id == d)
    res$best[i[which.max(res$fits_per_s[i])]] <- TRUE
  }
  if (save) {
    cache <- .tune_read()
    for (i in which(res$best)) {
      cache[[.tune_key(res$name[i], shape)]] <- list(variant = res$variant[i], fits_per_s = res$fits_per_s[i],
                                                    tuned = Sys.time())
    }
    dir.create(dirname(.tune_file()), recursive = TRUE, showWarnings = FALSE)
    saveRDS(cache, .tune_file())
  }
  if (verbose) {
    b <- res[res$best, ]
    message("Best: ", paste(sprintf("GPU %d = %d chains/SM", b$device_id, b$variant), collapse = "; "),
            if (length(devices) > 1L) paste0("; split ",
              paste(sprintf("%.0f%%", 100 * b$fits_per_s / sum(b$fits_per_s)), collapse = "/")) else "")
  }
  invisible(res)
}

#' Show or clear cached tuning results
#'
#' @param clear If `TRUE`, delete the cache.
#' @return The cached entries as a data frame (invisibly `NULL` after clearing).
#' @export
brmscuda_tuning <- function(clear = FALSE) {
  if (isTRUE(clear)) { unlink(.tune_file()); return(invisible(NULL)) }
  cache <- .tune_read()
  if (!length(cache)) return(data.frame(gpu = character(), shape = character(), variant = integer(),
                                        fits_per_s = numeric()))
  k <- strsplit(names(cache), " || ", fixed = TRUE)
  data.frame(gpu = vapply(k, `[`, "", 1L), shape = vapply(k, `[`, "", 2L),
             variant = vapply(cache, `[[`, 1L, "variant"),
             fits_per_s = vapply(cache, `[[`, 1, "fits_per_s"), row.names = NULL)
}

# Called before each run: set each device's variant from the cache and, if every
# device has a cached throughput for this shape, return measured device weights.
.apply_tuning <- function(devices, spec_ints, prec, M, N_max) {
  for (d in devices) .set_variant(d, 0L)
  if (isFALSE(getOption("brmscuda.tune", TRUE))) return(NULL)
  cache <- .tune_read()
  if (!length(cache)) return(NULL)
  devs <- .BRMSCUDA_ENV$devices_df
  shape <- .tune_shape(spec_ints[1L], spec_ints[3L] > 0L, prec, M, N_max)
  fps <- numeric(length(devices))
  for (j in seq_along(devices)) {
    nm <- devs$name[match(devices[j], devs$device_id)]
    e <- cache[[.tune_key(nm, shape)]]
    if (is.null(e)) { fps[j] <- NA; next }
    .set_variant(devices[j], e$variant)
    fps[j] <- e$fits_per_s
  }
  if (anyNA(fps)) NULL else fps / sum(fps)
}
