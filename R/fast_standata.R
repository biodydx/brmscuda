# Fast per-dataset Stan data for brm_cuda_batch().
#
# brms::make_standata() re-parses the formula and re-validates the priors on every
# call, which costs ~0.1 s per dataset and dominated batch wall time (94% at 4050
# blrm fits). In a batch the formula and priors never change, only the data, so we
# parse once (from the dataset-1 skeleton) and per dataset run only brms's
# data-building steps (validate_data -> brmsframe -> .standata).
#
# These are brms internals; the factory returns NULL if any is missing, and
# brm_cuda_batch() checks the fast output against the full brms route on two
# datasets before using it, falling back to the slow route on any mismatch.

.brms_internal <- function(name) {
  tryCatch(utils::getFromNamespace(name, "brms"), error = function(e) NULL)
}

.make_fast_standata <- function(skel) {
  fns <- lapply(stats::setNames(nm = c("validate_data", "brmsframe", ".standata",
                                       "frame_basis", "validate_threads")), .brms_internal)
  if (any(vapply(fns, is.null, TRUE))) return(NULL)
  bt <- tryCatch(brms::brmsterms(skel$formula), error = function(e) NULL)
  if (is.null(bt)) return(NULL)
  prior <- skel$prior
  threads <- fns$validate_threads(NULL)
  resp_vars <- all.vars(bt$respform)

  build <- function(data, basis = NULL, check_response = TRUE, attr_terms = NULL) {
    d <- if (is.null(attr_terms)) {
      fns$validate_data(as.data.frame(data), bterms = bt, data2 = list(), knots = NULL)
    } else {
      # newdata, as brms's validate_newdata(): keep unused factor levels and take the
      # training data's predvars, so poly(), scale() etc. use the training parameters
      fns$validate_data(as.data.frame(data), bterms = bt, data2 = list(), knots = NULL, na_action = stats::na.pass,
                        drop_unused_levels = FALSE, attr_terms = attr_terms)
    }
    bf <- fns$brmsframe(bt, data = d, basis = basis)
    list(sdata = fns$.standata(bf, data = d, prior = prior, data2 = list(), stanvars = NULL,
                               threads = threads, check_response = check_response),
         bframe = bf, data = d)
  }

  function(data, newdata = NULL) {
    tr <- build(data)
    nd_sdata <- NULL
    if (!is.null(newdata)) {
      newdata <- as.data.frame(newdata)
      # Response columns are not needed for prediction; brms's newdata path adds
      # placeholders too. Use 1 so trials()/bernoulli checks pass.
      for (v in setdiff(resp_vars, names(newdata))) newdata[[v]] <- 1L
      # Categorical predictors take the training model frame's levels, ordering and
      # contrasts, as in brms's own newdata path (a level absent from newdata still
      # gets its column).
      mf <- tr$data
      for (v in intersect(setdiff(names(mf), resp_vars), names(newdata))) {
        x <- mf[[v]]
        if (is.character(x) || is.logical(x)) x <- factor(x)
        if (!is.factor(x) || nlevels(x) <= 1L) next
        nv <- as.character(newdata[[v]])
        if (any(!is.na(nv) & !nv %in% levels(x))) stop("newdata has levels of `", v, "` not in the data", call. = FALSE)
        f <- factor(nv, levels = levels(x), ordered = is.ordered(x))
        attr(f, "contrasts") <- stats::contrasts(x)
        newdata[[v]] <- f
      }
      # Smooth and GP bases for newdata must come from *this* dataset's training data.
      basis <- fns$frame_basis(tr$bframe, data = tr$data)
      at <- attributes(attr(tr$data, "terms"))[c("variables", "predvars")]
      nd_sdata <- build(newdata, basis = basis, check_response = FALSE, attr_terms = at)$sdata
    }
    list(train = tr$sdata, new = nd_sdata)
  }
}

# Assemble a dataset's design from the fast route, in the same form fill_dataset() takes.
.fast_design <- function(fast, data, newdata = NULL) {
  s <- fast(data, newdata)
  des <- .assemble_design_from_standata(s$train, is_newdata = FALSE)
  if (!is.null(s$new)) {
    des$X_new <- .assemble_design_from_standata(s$new, means_X = des$means_X, is_newdata = TRUE)$X
  }
  des
}

# TRUE when the fast route reproduces the full brms route for dataset `b`.
.fast_matches <- function(des_fast, slow) {
  same <- function(a, b) {
    if (is.null(a) && is.null(b)) return(TRUE)
    if (is.null(a) || is.null(b)) return(FALSE)
    isTRUE(all.equal(unname(as.matrix(a)), unname(as.matrix(b)), tolerance = 1e-10))
  }
  isTRUE(des_fast$N == slow$N) && same(des_fast$X, slow$X) && same(des_fast$Y, slow$Y) &&
    same(des_fast$trials, slow$trials) && same(des_fast$col_aux, slow$col_aux) &&
    same(des_fast$X_new, slow$X_new)
}

# ---- Stacked route -------------------------------------------------------------
# For models whose only terms are population-level ("fixed") effects, every dataset's
# design is built in a single brms call on all datasets stacked, then centred per
# dataset. This replaces B per-dataset brms calls. It is used only when
#   * the model has no smooth, group-level, gp or other special terms;
#   * the fixed-effect formula uses only row-wise functions (no poly(), scale(),
#     ns(), factor() ...: those depend on the data they see);
#   * every categorical variable has the same class and the same set of values (and
#     levels) in every dataset;
# and brm_cuda_batch() checks its result against the per-dataset route on datasets
# 1, 2 and B. Returns NULL when not applicable.
.ROWWISE_FNS <- c("~", "+", "-", "*", "/", ":", "^", "(", "I", "%in%", "log", "exp", "sqrt",
                  "abs", "log1p", "expm1", "log2", "log10")

.stackable <- function(skel) {
  bt <- tryCatch(brms::brmsterms(skel$formula), error = function(e) NULL)
  if (is.null(bt) || !identical(names(bt$dpars), "mu")) return(FALSE)
  mu <- bt$dpars$mu
  allowed <- c("formula", "fe", "allvars", "family", "dpar", "resp", "respform", "transform")
  if (!all(names(mu) %in% c(allowed, "adforms")) || is.null(mu$fe)) return(FALSE)
  if (!all(names(mu$adforms) %in% "trials")) return(FALSE)
  if ("." %in% all.vars(mu$fe)) return(FALSE)   # y ~ . expands from the data
  fns <- setdiff(all.names(mu$fe), all.vars(mu$fe))
  all(fns %in% .ROWWISE_FNS)
}

.same_categories <- function(data_list, vars) {
  d1 <- data_list[[1L]]
  for (v in vars) {
    if (!is.null(dim(d1[[v]])) || is.list(d1[[v]])) return(FALSE)  # matrix or list columns
    cls <- class(d1[[v]])
    if (!all(vapply(data_list, function(d) identical(class(d[[v]]), cls), logical(1)))) return(FALSE)
    if (is.factor(d1[[v]]) || is.character(d1[[v]]) || is.logical(d1[[v]])) {
      vals <- sort(unique(as.character(d1[[v]])))
      lev <- levels(d1[[v]])
      same <- vapply(data_list, function(d) {
        identical(sort(unique(as.character(d[[v]]))), vals) && identical(levels(d[[v]]), lev)
      }, logical(1))
      if (!all(same)) return(FALSE)
      if (is.factor(d1[[v]]) && !all(vapply(data_list, function(d) {
        is.ordered(d[[v]]) == is.ordered(d1[[v]]) && identical(attr(d[[v]], "contrasts"), attr(d1[[v]], "contrasts"))
      }, logical(1)))) return(FALSE)
    }
  }
  TRUE
}

# Stack the model variables of several datasets. c() on factors keeps the levels but
# drops the contrasts attribute, so dataset 1's coding (ordered or not, contrasts) is
# put back; .check_factor_coding() has made it the same in every dataset.
.stack_rows <- function(dl, vars) {
  cols <- lapply(stats::setNames(nm = vars), function(v) {
    x <- do.call(c, lapply(dl, `[[`, v))
    x1 <- dl[[1L]][[v]]
    if (is.factor(x1)) {
      x <- factor(as.character(x), levels = levels(x1), ordered = is.ordered(x1))
      if (!is.null(attr(x1, "contrasts"))) attr(x, "contrasts") <- attr(x1, "contrasts")
    }
    x
  })
  as.data.frame(cols, stringsAsFactors = FALSE, optional = TRUE)
}

# Returns the stacked design (N_vec, ds, Y, trials, Xc) and, with newdata, g_in1 in
# the kernel's [dataset, newdata row, column] layout; or NULL.
.stacked_designs <- function(fast, skel, data_list, newdata_list, vars, M) {
  if (M < 1L || !.stackable(skel) || !.same_categories(data_list, vars)) return(NULL)
  B <- length(data_list)
  N_in <- vapply(data_list, nrow, integer(1))
  long <- .stack_rows(data_list, vars)
  nd_vars <- if (!is.null(newdata_list)) intersect(vars, names(newdata_list[[1L]])) else NULL
  nd_one <- !is.null(newdata_list) &&
    all(vapply(newdata_list, identical, logical(1), newdata_list[[1L]]))
  nd <- if (is.null(newdata_list)) NULL else if (nd_one) newdata_list[[1L]] else
    .stack_rows(newdata_list, nd_vars)
  s <- tryCatch(fast(long, nd), error = function(e) NULL)
  if (is.null(s)) return(NULL)
  tr <- s$train
  if (!isTRUE(as.integer(tr[["N"]]) == sum(N_in)) || is.null(tr[["X"]]) ||
      ncol(tr[["X"]]) != M + 1L) return(NULL)
  ds <- rep.int(seq_len(B), N_in)
  X_raw <- as.matrix(tr[["X"]][, -1L, drop = FALSE])
  # Per-dataset means with colMeans(), exactly as the per-dataset route computes
  # them, so a dataset gives bit-identical draws in any batch (rowsum() rounds
  # differently in the last bit).
  rows <- split(seq_len(nrow(X_raw)), ds)
  means <- matrix(vapply(rows, function(i) colMeans(X_raw[i, , drop = FALSE]), numeric(M)),
                  nrow = B, ncol = M, byrow = TRUE)                # [B x M]
  Xc <- X_raw - means[ds, , drop = FALSE]
  out <- list(N_vec = N_in, ds = ds, Y = as.numeric(tr[["Y"]]), trials = tr[["trials"]], Xc = Xc,
              means = means, X_new = NULL, g_in1 = NULL)
  if (!is.null(nd)) {
    Xn <- as.matrix(s$new[["X"]][, -1L, drop = FALSE])
    G <- nrow(newdata_list[[1L]])
    if (ncol(Xn) != M) return(NULL)
    if (nd_one) {
      if (nrow(Xn) != G) return(NULL)
      tm <- t(means)                                            # [M x B]
      j <- rep.int(seq_len(M), G)
      out$g_in1 <- rep(as.numeric(t(Xn)), B) - tm[rep(j, B) + rep((seq_len(B) - 1L) * M, each = M * G)]
    } else {
      if (nrow(Xn) != B * G) return(NULL)
      Xnc <- Xn - means[rep(seq_len(B), each = G), , drop = FALSE]
      out$g_in1 <- as.numeric(t(Xnc))
    }
  }
  out
}

# Dataset b of a stacked design, in the form .fast_matches() compares.
.stacked_one <- function(stk, b, M, G) {
  rows <- which(stk$ds == b)
  des <- list(N = length(rows), X = stk$Xc[rows, , drop = FALSE], Y = stk$Y[rows],
              trials = if (is.null(stk$trials)) NULL else stk$trials[rows], col_aux = numeric(M))
  if (!is.null(stk$g_in1)) {
    des$X_new <- matrix(stk$g_in1[((b - 1L) * G * M + 1L):(b * G * M)], nrow = G, ncol = M, byrow = TRUE)
  }
  des
}
