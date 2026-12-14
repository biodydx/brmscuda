# Shared reporting for the scripts in inst/validation ---------------------------

# Software and hardware versions recorded with every validation result.
.validation_versions <- function() {
  pv <- function(p) tryCatch(as.character(utils::packageVersion(p)), error = function(e) NA_character_)
  gpus <- tryCatch({
    d <- cuda_devices()
    paste(sprintf("%s (sm_%s, %d MB)", d$name, d$sm_arch, as.integer(d$vram_mb)), collapse = "; ")
  }, error = function(e) NA_character_)
  nvcc <- tryCatch({
    v <- suppressWarnings(system2(getOption("brmscuda.nvcc", "nvcc"), "--version", stdout = TRUE, stderr = TRUE))
    sub(".*release ([0-9.]+).*", "\\1", grep("release", v, value = TRUE)[1L])
  }, error = function(e) NA_character_)
  c(date = format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z"),
    R = paste(R.version$major, R.version$minor, sep = "."),
    platform = R.version$platform,
    brmscuda = pv("brmscuda"), brms = pv("brms"), rstan = pv("rstan"), cmdstanr = pv("cmdstanr"),
    posterior = pv("posterior"), mgcv = pv("mgcv"),
    cmdstan = tryCatch(as.character(getExportedValue("cmdstanr", "cmdstan_version")()), error = function(e) NA_character_),
    nvcc = nvcc, gpus = gpus)
}

.json_escape <- function(x) {
  x <- gsub("\\\\", "\\\\\\\\", x); x <- gsub("\"", "\\\\\"", x); gsub("\n", "\\\\n", x)
}

.to_json <- function(x) {
  if (is.null(x)) return("null")
  if (is.data.frame(x)) {
    rows <- lapply(seq_len(nrow(x)), function(i) .to_json(as.list(x[i, , drop = FALSE])))
    return(paste0("[", paste(rows, collapse = ","), "]"))
  }
  if (is.list(x)) {
    nm <- names(x)
    body <- vapply(seq_along(x), function(i) .to_json(x[[i]]), "")
    if (is.null(nm)) return(paste0("[", paste(body, collapse = ","), "]"))
    return(paste0("{", paste0("\"", .json_escape(nm), "\":", body, collapse = ","), "}"))
  }
  one <- function(v) {
    if (is.na(v)) return("null")
    if (is.logical(v)) return(if (v) "true" else "false")
    if (is.numeric(v)) return(if (is.finite(v)) format(v, digits = 15) else paste0("\"", v, "\""))
    paste0("\"", .json_escape(as.character(v)), "\"")
  }
  if (length(x) == 1L && is.null(names(x))) return(one(x))
  vals <- vapply(seq_along(x), function(i) one(x[[i]]), "")
  if (!is.null(names(x))) return(paste0("{", paste0("\"", .json_escape(names(x)), "\":", vals, collapse = ","), "}"))
  paste0("[", paste(vals, collapse = ","), "]")
}

# Writes <name>.csv and <name>.json (results, pass flag, criteria, versions) to `out_dir`
# and, when run non-interactively, exits with status 1 if `pass` is FALSE.
.validation_report <- function(name, results, pass, criteria = "", out_dir = ".", extra = list()) {
  dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
  results <- as.data.frame(results)
  utils::write.csv(results, file.path(out_dir, paste0(name, ".csv")), row.names = FALSE)
  js <- .to_json(c(list(validation = name, pass = isTRUE(pass), criteria = criteria,
                        versions = as.list(.validation_versions()), results = results), extra))
  writeLines(js, file.path(out_dir, paste0(name, ".json")))
  cat(sprintf("\n%s: %s  (results in %s)\n", name, if (isTRUE(pass)) "PASS" else "FAIL",
              normalizePath(file.path(out_dir, paste0(name, ".csv")), mustWork = FALSE)))
  if (!isTRUE(pass) && !interactive()) quit(save = "no", status = 1L)
  invisible(isTRUE(pass))
}
