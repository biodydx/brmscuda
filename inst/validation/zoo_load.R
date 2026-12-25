# zoo_load.R — load every validation corpus in inst/validation.
#
# Each corpus file is named zoo_<id>.R and defines a function zoo_<id>() that
# returns a list of model specs (fields: name/tier/family/formula/prior/
# data_fn/N_default/notes, see zoo_a0.R). New corpora (e.g. zoo_a2_re.R ->
# zoo_a2_re()) are picked up by every gate script without editing them.
# Model names must be unique across all corpora.
.zoo_load_all <- function(val_dir) {
  files <- sort(list.files(val_dir, pattern = "^zoo_[A-Za-z0-9_]+\\.R$",
                           full.names = TRUE))
  files <- files[basename(files) != "zoo_load.R"]
  zoo <- list()
  for (f in files) {
    source(f)
    fn <- sub("\\.R$", "", basename(f))
    if (!exists(fn, mode = "function")) {
      stop("zoo file ", basename(f), " must define function ", fn, "()",
           call. = FALSE)
    }
    zoo <- c(zoo, get(fn, mode = "function")())
  }
  nms <- vapply(zoo, function(m) m$name, character(1))
  if (anyDuplicated(nms)) {
    stop("duplicate zoo model names: ",
         paste(unique(nms[duplicated(nms)]), collapse = ", "), call. = FALSE)
  }
  zoo
}

# Parse "--shard k/K" (k = 0 .. K - 1).
.gate_shard <- function(ca) {
  i <- match("--shard", ca)
  if (is.na(i)) return(list(suffix = "", pick = identity))
  v <- as.integer(strsplit(ca[[i + 1L]], "/", fixed = TRUE)[[1L]])
  stopifnot(length(v) == 2L, !anyNA(v), v[1L] >= 0L, v[1L] < v[2L])
  list(suffix = sprintf("_shard%d", v[1L]),
       pick = function(z) z[(seq_along(z) - 1L) %% v[2L] == v[1L]])
}
