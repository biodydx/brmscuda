# ==============================================================================
# R/nl_compile.R — AST compiler for brms non-linear formulas (nl = TRUE, Item 34)
#
# Lowers bt$dpars$mu$formula over a strict, documented op set into SSA form and
# emits straight-line C++ forward + exact reverse-mode adjoint code, plus an R
# evaluator for posterior_epred parity (G5).
#
# Supported ops:
#   Unary : ( ), +, -, exp, log, sqrt, inv_logit, logit, log1p, expm1,
#           sin, cos, tanh, square, inv
#   Binary: +, -, *, /, ^, pow
# Any other function call or unknown symbol errors cleanly so brm_cuda() falls
# back to Stan.
# ==============================================================================

.BRMSCUDA_NL_UNARY_OPS <- c(
  "(", "+", "-", "exp", "log", "sqrt", "inv_logit", "logit",
  "log1p", "expm1", "sin", "cos", "tanh", "square", "inv"
)

.BRMSCUDA_NL_BINARY_OPS <- c("+", "-", "*", "/", "^", "pow")

# Compile an R formula (~ expr) into an SSA list of nodes.
# Each node is a list(id, kind, op, a, b, idx, val):
#   kind = "const" : val (numeric scalar)
#   kind = "nlpar" : idx (0-based index into nlpars)
#   kind = "covar" : idx (0-based index into covars)
#   kind = "unary" : op, a (0-based node id)
#   kind = "binary": op, a, b (0-based node ids)
.brmscuda_nl_compile_ast <- function(nl_formula, nlpar_names, covar_names) {
  if (!inherits(nl_formula, "formula")) {
    stop("brmscuda: nl formula must be an R formula", call. = FALSE)
  }
  expr <- nl_formula[[length(nl_formula)]]
  nodes <- list()

  add_node <- function(nd) {
    id <- length(nodes) # 0-based
    nd$id <- id
    nodes[[id + 1L]] <<- nd
    id
  }

  walk <- function(e) {
    if (is.numeric(e) && length(e) == 1L && is.finite(e)) {
      return(add_node(list(kind = "const", val = as.numeric(e))))
    }
    if (is.symbol(e)) {
      nm <- as.character(e)
      p_idx <- match(nm, nlpar_names)
      if (!is.na(p_idx)) {
        return(add_node(list(kind = "nlpar", idx = as.integer(p_idx - 1L), name = nm)))
      }
      c_idx <- match(nm, covar_names)
      if (!is.na(c_idx)) {
        return(add_node(list(kind = "covar", idx = as.integer(c_idx - 1L), name = nm)))
      }
      if (identical(nm, "pi")) {
        return(add_node(list(kind = "const", val = pi)))
      }
      stop("brmscuda: unsupported symbol '", nm, "' in nl formula", call. = FALSE)
    }
    if (!is.call(e)) {
      stop("brmscuda: unsupported AST node in nl formula: ",
           paste(deparse(e), collapse = " "), call. = FALSE)
    }
    op <- as.character(e[[1L]])
    if (length(op) != 1L) {
      stop("brmscuda: unsupported call head in nl formula: ",
           paste(deparse(e[[1L]]), collapse = " "), call. = FALSE)
    }
    nargs <- length(e) - 1L
    if (identical(op, "(") && nargs == 1L) {
      return(walk(e[[2L]]))
    }
    if (nargs == 1L && op %in% .BRMSCUDA_NL_UNARY_OPS) {
      if (identical(op, "+")) return(walk(e[[2L]]))
      a_id <- walk(e[[2L]])
      return(add_node(list(kind = "unary", op = op, a = as.integer(a_id))))
    }
    if (nargs == 2L && op %in% .BRMSCUDA_NL_BINARY_OPS) {
      a_id <- walk(e[[2L]])
      b_id <- walk(e[[3L]])
      norm_op <- if (identical(op, "^")) "pow" else op
      return(add_node(list(kind = "binary", op = norm_op,
                           a = as.integer(a_id), b = as.integer(b_id))))
    }
    stop("brmscuda: unsupported operator '", op, "' (arity ", nargs,
         ") in nl formula", call. = FALSE)
  }

  out_id <- walk(expr)
  if (length(nodes) > 128L) {
    stop("brmscuda: nl expression too large (", length(nodes), " SSA nodes > 128)",
         call. = FALSE)
  }
  list(
    nodes = nodes,
    out_id = as.integer(out_id),
    n_nodes = length(nodes),
    expr_str = paste(deparse(expr), collapse = " ")
  )
}

# Format a double constant with full IEEE-754 round-trip precision for C++.
.brmscuda_nl_fmt_dbl <- function(x) {
  s <- sprintf("%.17g", as.numeric(x))
  if (!grepl("[.eE]", s)) s <- paste0(s, ".0")
  s
}

# Emit C++ nl_forward and nl_backward functions from a compiled SSA graph.
.brmscuda_nl_emit_cpp <- function(compiled, P_nl) {
  nodes <- compiled$nodes
  M <- compiled$n_nodes
  out_id <- compiled$out_id

  fwd <- c(
    "  __host__ __device__ static inline bool nl_forward(",
    "      const double* nlp, const double* cov, double& mu_out, double* v) {"
  )
  for (nd in nodes) {
    i <- nd$id
    if (nd$kind == "const") {
      fwd <- c(fwd, sprintf("    v[%d] = %s;", i, .brmscuda_nl_fmt_dbl(nd$val)))
    } else if (nd$kind == "nlpar") {
      fwd <- c(fwd, sprintf("    v[%d] = nlp[%d];", i, nd$idx))
    } else if (nd$kind == "covar") {
      fwd <- c(fwd, sprintf("    v[%d] = cov[%d];", i, nd$idx))
    } else if (nd$kind == "unary") {
      a <- nd$a
      line <- switch(
        nd$op,
        "-"         = sprintf("    v[%d] = -v[%d];", i, a),
        "exp"       = sprintf("    v[%d] = exp(v[%d]);", i, a),
        "log"       = sprintf("    if (v[%d] <= 0.0) return false; v[%d] = log(v[%d]);", a, i, a),
        "sqrt"      = sprintf("    if (v[%d] < 0.0) return false; v[%d] = sqrt(v[%d]);", a, i, a),
        "inv_logit" = sprintf("    v[%d] = nl_inv_logit(v[%d]);", i, a),
        "logit"     = sprintf("    if (v[%d] <= 0.0 || v[%d] >= 1.0) return false; v[%d] = log(v[%d] / (1.0 - v[%d]));", a, a, i, a, a),
        "log1p"     = sprintf("    if (v[%d] <= -1.0) return false; v[%d] = log1p(v[%d]);", a, i, a),
        "expm1"     = sprintf("    v[%d] = expm1(v[%d]);", i, a),
        "sin"       = sprintf("    v[%d] = sin(v[%d]);", i, a),
        "cos"       = sprintf("    v[%d] = cos(v[%d]);", i, a),
        "tanh"      = sprintf("    v[%d] = tanh(v[%d]);", i, a),
        "square"    = sprintf("    v[%d] = v[%d] * v[%d];", i, a, a),
        "inv"       = sprintf("    if (v[%d] == 0.0) return false; v[%d] = 1.0 / v[%d];", a, i, a),
        stop("brmscuda: internal error unknown unary nl op ", nd$op)
      )
      fwd <- c(fwd, line)
    } else if (nd$kind == "binary") {
      a <- nd$a; b <- nd$b
      line <- switch(
        nd$op,
        "+"   = sprintf("    v[%d] = v[%d] + v[%d];", i, a, b),
        "-"   = sprintf("    v[%d] = v[%d] - v[%d];", i, a, b),
        "*"   = sprintf("    v[%d] = v[%d] * v[%d];", i, a, b),
        "/"   = sprintf("    if (v[%d] == 0.0) return false; v[%d] = v[%d] / v[%d];", b, i, a, b),
        "pow" = sprintf("    v[%d] = pow(v[%d], v[%d]); if (!nl_is_finite(v[%d])) return false;", i, a, b, i),
        stop("brmscuda: internal error unknown binary nl op ", nd$op)
      )
      fwd <- c(fwd, line)
    }
  }
  fwd <- c(
    fwd,
    sprintf("    mu_out = v[%d];", out_id),
    "    return nl_is_finite(mu_out);",
    "  }"
  )

  bwd <- c(
    "  __host__ __device__ static inline void nl_backward(",
    "      const double* v, double dmu, double* dnlp) {",
    sprintf("    double dv[%d];", M),
    sprintf("    for (int i = 0; i < %d; ++i) dv[i] = 0.0;", M),
    sprintf("    for (int p = 0; p < %d; ++p) dnlp[p] = 0.0;", P_nl),
    sprintf("    dv[%d] = dmu;", out_id)
  )
  for (k in rev(seq_len(M))) {
    nd <- nodes[[k]]
    i <- nd$id
    if (nd$kind == "const" || nd$kind == "covar") {
      next
    } else if (nd$kind == "nlpar") {
      bwd <- c(bwd, sprintf("    dnlp[%d] += dv[%d];", nd$idx, i))
    } else if (nd$kind == "unary") {
      a <- nd$a
      line <- switch(
        nd$op,
        "-"         = sprintf("    dv[%d] -= dv[%d];", a, i),
        "exp"       = sprintf("    dv[%d] += dv[%d] * v[%d];", a, i, i),
        "log"       = sprintf("    dv[%d] += dv[%d] / v[%d];", a, i, a),
        "sqrt"      = sprintf("    dv[%d] += (v[%d] > 0.0) ? (dv[%d] * 0.5 / v[%d]) : 0.0;", a, i, i, i),
        "inv_logit" = sprintf("    dv[%d] += dv[%d] * v[%d] * (1.0 - v[%d]);", a, i, i, i),
        "logit"     = sprintf("    dv[%d] += dv[%d] / (v[%d] * (1.0 - v[%d]));", a, i, a, a),
        "log1p"     = sprintf("    dv[%d] += dv[%d] / (1.0 + v[%d]);", a, i, a),
        "expm1"     = sprintf("    dv[%d] += dv[%d] * (v[%d] + 1.0);", a, i, i),
        "sin"       = sprintf("    dv[%d] += dv[%d] * cos(v[%d]);", a, i, a),
        "cos"       = sprintf("    dv[%d] -= dv[%d] * sin(v[%d]);", a, i, a),
        "tanh"      = sprintf("    dv[%d] += dv[%d] * (1.0 - v[%d] * v[%d]);", a, i, i, i),
        "square"    = sprintf("    dv[%d] += dv[%d] * 2.0 * v[%d];", a, i, a),
        "inv"       = sprintf("    dv[%d] -= dv[%d] * v[%d] * v[%d];", a, i, i, i),
        stop("brmscuda: internal error unknown unary nl op ", nd$op)
      )
      bwd <- c(bwd, line)
    } else if (nd$kind == "binary") {
      a <- nd$a; b <- nd$b
      lines <- switch(
        nd$op,
        "+" = c(sprintf("    dv[%d] += dv[%d];", a, i),
                sprintf("    dv[%d] += dv[%d];", b, i)),
        "-" = c(sprintf("    dv[%d] += dv[%d];", a, i),
                sprintf("    dv[%d] -= dv[%d];", b, i)),
        "*" = c(sprintf("    dv[%d] += dv[%d] * v[%d];", a, i, b),
                sprintf("    dv[%d] += dv[%d] * v[%d];", b, i, a)),
        "/" = c(sprintf("    dv[%d] += dv[%d] / v[%d];", a, i, b),
                sprintf("    dv[%d] -= dv[%d] * v[%d] / v[%d];", b, i, i, b)),
        "pow" = {
          # Guard both derivatives cleanly when base <= 0 or exponent == 0
          nd_b <- nodes[[b + 1L]]
          if (nd_b$kind == "const") {
            c(sprintf("    if (v[%d] != 0.0) dv[%d] += dv[%d] * v[%d] * pow(v[%d], v[%d] - 1.0);",
                      b, a, i, b, a, b))
          } else {
            c(sprintf("    if (v[%d] != 0.0) dv[%d] += dv[%d] * v[%d] * pow(v[%d], v[%d] - 1.0);",
                      b, a, i, b, a, b),
              sprintf("    if (v[%d] > 0.0) dv[%d] += dv[%d] * v[%d] * log(v[%d]);",
                      a, b, i, i, a))
          }
        },
        stop("brmscuda: internal error unknown binary nl op ", nd$op)
      )
      bwd <- c(bwd, lines)
    }
  }
  bwd <- c(bwd, "  }")
  c(fwd, bwd)
}

# Vectorized R evaluator for compiled SSA graph (used by G5 epred_direct).
# nlp_mats: list of length P, each an [S x N] numeric matrix
# cov_mat : [N x C] numeric matrix (or NULL if C == 0)
# Returns [S x N] numeric matrix of mu values.
.brmscuda_nl_eval_r <- function(compiled, nlp_mats, cov_mat) {
  S <- nrow(nlp_mats[[1L]])
  N <- ncol(nlp_mats[[1L]])
  nodes <- compiled$nodes
  vals <- vector("list", compiled$n_nodes)
  for (nd in nodes) {
    k <- nd$id + 1L
    if (nd$kind == "const") {
      vals[[k]] <- matrix(nd$val, nrow = S, ncol = N)
    } else if (nd$kind == "nlpar") {
      vals[[k]] <- nlp_mats[[nd$idx + 1L]]
    } else if (nd$kind == "covar") {
      vals[[k]] <- matrix(cov_mat[, nd$idx + 1L], nrow = S, ncol = N, byrow = TRUE)
    } else if (nd$kind == "unary") {
      a <- vals[[nd$a + 1L]]
      vals[[k]] <- switch(
        nd$op,
        "-"         = -a,
        "exp"       = exp(a),
        "log"       = log(a),
        "sqrt"      = sqrt(a),
        "inv_logit" = stats::plogis(a),
        "logit"     = stats::qlogis(a),
        "log1p"     = log1p(a),
        "expm1"     = expm1(a),
        "sin"       = sin(a),
        "cos"       = cos(a),
        "tanh"      = tanh(a),
        "square"    = a * a,
        "inv"       = 1 / a,
        stop("unknown unary nl op ", nd$op)
      )
    } else if (nd$kind == "binary") {
      a <- vals[[nd$a + 1L]]
      b <- vals[[nd$b + 1L]]
      vals[[k]] <- switch(
        nd$op,
        "+"   = a + b,
        "-"   = a - b,
        "*"   = a * b,
        "/"   = a / b,
        "pow" = a ^ b,
        stop("unknown binary nl op ", nd$op)
      )
    }
  }
  vals[[compiled$out_id + 1L]]
}
