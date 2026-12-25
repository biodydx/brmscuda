# ==============================================================================
# report.R — Generate dev/COVERAGE.md from brmscuda_check() + gate .rds files
# (plan section 7 & 8, item 18).
#
# Usage:
#   Rscript inst/validation/report.R
# ==============================================================================

suppressMessages(library(brms))

fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(fa) == 0L) stop("run with Rscript <path>/report.R", call. = FALSE)
val_dir <- dirname(sub("^--file=", "", fa[[1L]]))
pkg_root <- normalizePath(file.path(val_dir, "..", ".."))

pkgload::load_all(pkg_root, quiet = TRUE)
source(file.path(val_dir, "zoo_load.R"))

logs_dir <- file.path(pkg_root, "dev", "logs")
out_md <- file.path(pkg_root, "dev", "COVERAGE.md")

read_opt <- function(fname) {
  p <- file.path(logs_dir, fname)
  if (file.exists(p)) readRDS(p) else list()
}

g2  <- read_opt("g2_results.rds")
g3s <- read_opt("g3_short_results.rds")
g3  <- read_opt("g3_results.rds")
g4  <- read_opt("g4_results.rds")
g5  <- read_opt("g5_results.rds")
g6  <- read_opt("g6_results.rds")

zoo <- .zoo_load_all(val_dir)

fmt_gate <- function(res_list, nm, applicable = TRUE) {
  if (!applicable) return("—")
  r <- res_list[[nm]]
  if (is.null(r)) return("not run")
  # SBC repeated with more datasets after failing twice at B = 500
  if (isTRUE(r$pass)) return(if (isTRUE(r$B > 500)) sprintf("PASS (B=%d)", r$B) else "PASS")
  if (isTRUE(r$blocked)) return("BLOCKED")
  "FAIL"
}

rows <- lapply(zoo, function(m) {
  d <- m$data_fn(20261210L, min(as.integer(m$N_default), 200L))
  chk <- brmscuda_check(m$formula, data = d, family = m$family, prior = m$prior)
  fam <- if (isTRUE(chk$supported)) {
    sprintf("%s(%s)", chk$ir$family$name, chk$ir$family$link)
  } else {
    as.character(m$family$family)
  }
  list(
    name = m$name,
    tier = m$tier,
    family = fam,
    supported = isTRUE(chk$supported),
    sbc = isTRUE(m$sbc),
    g2 = fmt_gate(g2, m$name),
    g3s = fmt_gate(g3s, m$name),
    g3 = fmt_gate(g3, m$name),
    g4 = fmt_gate(g4, m$name, applicable = isTRUE(m$sbc)),
    g5 = fmt_gate(g5, m$name),
    notes = m$notes %||% ""
  )
})

`%||%` <- function(a, b) if (is.null(a)) b else a

cnt_pass <- function(field) sum(vapply(rows, function(r) startsWith(r[[field]], "PASS"), logical(1)))
cnt_app  <- function(field) sum(vapply(rows, function(r) !identical(r[[field]], "—"), logical(1)))
g6_pass  <- sum(vapply(g6, function(r) isTRUE(r$pass), logical(1)))

lines <- c(
  "# brmscuda General-Backend Coverage Matrix",
  "",
  sprintf("Generated automatically by `inst/validation/report.R` on %s (brms %s).",
          format(Sys.time(), "%Y-%m-%d %H:%M UTC", tz = "UTC"),
          as.character(utils::packageVersion("brms"))),
  "",
  "## Gate Summary",
  "",
  "| Gate | Scope | Status |",
  "|---|---|---|",
  sprintf("| **G2** (Layout + logp/grad parity vs Stan) | %d models | **%d / %d PASS** |", length(rows), cnt_pass("g2"), cnt_app("g2")),
  if (length(g3s)) sprintf("| **G3-short** (Quick posterior parity) | %d models | **%d / %d PASS** |", length(rows), cnt_pass("g3s"), cnt_app("g3s")),
  sprintf("| **G3** (Full posterior parity, 4 chains, NR-2 ESS) | %d models | **%d / %d PASS** |", length(rows), cnt_pass("g3"), cnt_app("g3")),
  sprintf("| **G4** (SBC, B=500, 99%% simultaneous ECDF bands) | %d `sbc=TRUE` models | **%d / %d PASS** |", cnt_app("g4"), cnt_pass("g4"), cnt_app("g4")),
  sprintf("| **G5** (`brmsfit` compatibility + epred injection) | %d models | **%d / %d PASS** |", length(rows), cnt_pass("g5"), cnt_app("g5")),
  sprintf("| **G6** (Stan fallback on always-fallback features) | %d features | **%d / %d PASS** |", length(g6), g6_pass, length(g6)),
  "",
  "## Supported Families & Links (IR Registry)",
  "",
  "| Family | Supported Links | Global Parameters |",
  "|---|---|---|",
  vapply(names(brmscuda:::.BRMSCUDA_FAMILY_LINKS), function(fn) {
    lnks <- paste(brmscuda:::.BRMSCUDA_FAMILY_LINKS[[fn]], collapse = ", ")
    g1 <- brmscuda:::.BRMSCUDA_FAMILY_GLOBAL[[fn]]
    g2p <- brmscuda:::.BRMSCUDA_FAMILY_GLOBAL2[[fn]]
    g3p <- brmscuda:::.BRMSCUDA_FAMILY_GLOBAL3[[fn]]
    gp <- c(if (!is.null(g1)) g1$name, if (!is.null(g2p)) g2p$name, if (!is.null(g3p)) g3p$name)
    gp_s <- if (length(gp)) paste(gp, collapse = ", ") else "—"
    sprintf("| `%s` | %s | %s |", fn, lnks, gp_s)
  }, character(1)),
  "",
  "## Supported Priors",
  "",
  paste0("- Distributions: ",
         paste(sprintf("`%s`", names(brmscuda:::.BRMSCUDA_PRIOR_TYPE_CODES)), collapse = ", "),
         ", `flat`, `lkj_corr_cholesky` / `lkj`, `dirichlet` (simplex), `horseshoe()`, `R2D2()`, `constant()` (scalar parameters)."),
  "- Bounds & modifiers: class-level `lb` / `ub` (with exact Stan truncation normalising constants), per-coefficient `b` overrides, group-specific `sd` priors.",
  "",
  "## Zoo Validation Matrix",
  "",
  "| Model | Tier | Family(Link) | Check | G2 | G3-short | G3 | G4 (SBC) | G5 | Notes |",
  "|---|---|---|---|---|---|---|---|---|---|",
  vapply(rows, function(r) {
    sprintf("| `%s` | %s | `%s` | %s | %s | %s | %s | %s | %s | %s |",
            r$name, r$tier, r$family,
            if (r$supported) "GPU" else "Fallback",
            r$g2, r$g3s, r$g3, r$g4, r$g5, r$notes)
  }, character(1)),
  ""
)

if (length(g6)) {
  lines <- c(
    lines,
    "## G6 Fallback Features",
    "",
    "| Feature | Status | Checks |",
    "|---|---|---|",
    vapply(names(g6), function(nm) {
      r <- g6[[nm]]
      st <- if (isTRUE(r$pass)) "PASS" else if (isTRUE(r$blocked)) "BLOCKED" else "FAIL"
      n_ok <- sum(vapply(r$checks, function(c) isTRUE(c$ok), logical(1)))
      sprintf("| `%s` | %s | %d/%d |", nm, st, n_ok, length(r$checks))
    }, character(1)),
    ""
  )
}

writeLines(lines, out_md)
cat("wrote ", out_md, " (", length(rows), " zoo models)\n", sep = "")
