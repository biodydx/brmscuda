# Combine the result files of a sharded gate run.
# Usage: Rscript inst/validation/merge_shards.R g2 [g3 ...]
fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
logs <- normalizePath(file.path(dirname(sub("^--file=", "", fa[[1L]])), "..", "..", "dev", "logs"))
for (g in commandArgs(TRUE)) {
  f <- list.files(logs, sprintf("^%s_results_shard[0-9]+[.]rds$", g), full.names = TRUE)
  r <- do.call(c, lapply(f, readRDS))
  stopifnot(length(r) > 0L, !anyDuplicated(names(r)))
  saveRDS(r, file.path(logs, sprintf("%s_results.rds", g)))
  ok <- vapply(r, function(x) isTRUE(x$pass), logical(1))
  bl <- vapply(r, function(x) isTRUE(x$blocked), logical(1))
  cat(sprintf("%s: %d models, %d pass, %d blocked, %d fail\n", g, length(r), sum(ok), sum(bl & !ok), sum(!ok & !bl)))
  if (any(!ok)) cat("  not passing:", paste(names(r)[!ok], collapse = ", "), "\n")
}
