# AMD GPUs: finding the HIP compiler and the cards -------------------------------

.HIP <- new.env(parent = emptyenv())

.find_hipcc <- function() {
  opt <- getOption("brmscuda.hipcc", Sys.getenv("HIPCC", unset = ""))
  if (nzchar(opt) && file.exists(opt)) return(opt)
  w <- unname(Sys.which("hipcc"))
  if (nzchar(w)) return(w)
  cand <- c(file.path(Sys.getenv("ROCM_PATH", "/opt/rocm"), "bin", "hipcc"), "/opt/rocm/bin/hipcc")
  c(cand[file.exists(cand)], "")[1L]
}

# Decimal string of a 64-bit number in hexadecimal; R has no such integers.
.dec_to_hex <- function(x) {
  d <- as.integer(strsplit(x, "")[[1L]])
  out <- character()
  while (length(d)) {
    r <- 0L
    for (i in seq_along(d)) { r <- r * 10L + d[i]; d[i] <- r %/% 16L; r <- r %% 16L }
    out <- c(sprintf("%x", r), out)
    d <- d[cumsum(d) > 0L]
  }
  paste(out, collapse = "")
}

# Which of the cards (given by their UUIDs) HIP shows, and in which order: first
# ROCR_VISIBLE_DEVICES, then HIP_VISIBLE_DEVICES or else CUDA_VISIBLE_DEVICES
# picks from what is left. Each is a list of positions or UUIDs that ends at the
# first entry that is not a card.
.hip_visible <- function(uuid, env = Sys.getenv(c("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"), unset = NA)) {
  pick <- function(ids, x) {
    if (is.na(x)) return(ids)
    x <- trimws(strsplit(x, ",", fixed = TRUE)[[1L]])
    k <- ifelse(grepl("^[0-9]+$", x), suppressWarnings(as.integer(x)) + 1L, match(tolower(x), tolower(uuid[ids])))
    bad <- which(is.na(k) | k > length(ids))
    if (length(bad)) k <- k[seq_len(bad[1L] - 1L)]
    ids[unique(k)]
  }
  pick(pick(seq_along(uuid), env[[1L]]), if (is.na(env[[2L]])) env[[3L]] else env[[2L]])
}

# The AMD cards this process can use, from the kernel driver: name, memory and
# gfx target, in HIP's order.
.hip_devices <- function() {
  if (!is.null(.HIP$devices)) return(.HIP$devices)
  nodes <- list.files("/sys/class/kfd/kfd/topology/nodes", full.names = TRUE)
  nodes <- nodes[order(as.integer(basename(nodes)))]
  rows <- lapply(nodes, function(d) {
    p <- tryCatch(readLines(file.path(d, "properties"), warn = FALSE), error = function(e) character())
    v <- function(k) { x <- grep(paste0("^", k, " "), p, value = TRUE); if (length(x)) sub("^\\S+ ", "", x[1L]) else NA }
    g <- suppressWarnings(as.integer(v("gfx_target_version")))
    if (is.na(g) || g == 0L) return(NULL)
    mem <- tryCatch(as.numeric(sub("^\\S+ ", "", grep("^size_in_bytes", readLines(file.path(d, "mem_banks", "0", "properties")), value = TRUE)[1L])), error = function(e) NA_real_)
    data.frame(uuid = if (is.na(v("unique_id"))) "" else { h <- .dec_to_hex(v("unique_id")); paste0("GPU-", strrep("0", max(0L, 16L - nchar(h))), h) },
               name = tryCatch(readLines(file.path(d, "name"), warn = FALSE)[1L], error = function(e) ""), memory_mb = mem / 2^20,
               gfx = sprintf("gfx%d%x%x", g %/% 10000L, (g %/% 100L) %% 100L, g %% 100L), cus = as.integer(v("simd_count")) %/% as.integer(v("simd_per_cu")))
  })
  out <- do.call(rbind, rows)
  if (!is.null(out)) out <- out[.hip_visible(out$uuid), , drop = FALSE]
  if (!NROW(out)) return(NULL)
  .HIP$devices <- out
  out
}

# Is there an AMD GPU with a HIP compiler?
.hip_available <- function() .Platform$OS.type == "unix" && !is.null(.hip_devices()) && nzchar(.find_hipcc())
