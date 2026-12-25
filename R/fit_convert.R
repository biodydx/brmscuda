# brmsfit converter (plan section 5 Phase 2; BRMS_NOTES section 7).
#
# Path: constrain the GPU's UNCONSTRAINED draws with the IR transforms ->
# compute the generated quantities brms's Stan program emits (lprior,
# b_Intercept) -> write one CmdStan-format CSV per chain -> brms's own
# read_csv_as_stanfit() -> attach to a brm(empty = TRUE) skeleton ->
# brms::rename_pars(). This mirrors brms's cmdstanr backend
# (.fit_model_cmdstanr in brms R/backends.R), so the resulting brmsfit is
# structurally identical to a Stan-fitted one (same stanfit @sim layout,
# same parameter names after renaming); only the draw values differ.
#
# CSV format pinned against real CmdStan 2.38 output:
#   - '#' metadata head (method/adapt/algorithm/engine/metric/id/init/seed/
#     output blocks — the fields cmdstanr's read_csv_metadata parses),
#   - column header in CmdStan order: lp__, the six sampler diagnostics,
#     then variables in Stan skeleton order with dot-flattened names
#     (b[1] -> b.1),
#   - draws, no warmup section (save_warmup = false).
# read_csv_as_stanfit(model = NULL) works: the compiled-model argument is
# only stored as attributes(fit)$CmdStanModel (needed for update-by-model,
# which this converter does not support). Verified in
# probe_readcsv_stanfit.{R,out}.
#
# Known limitation: coefficient names containing '.' would collide with the
# dot-flattening of array indices in the CSV header (Tier A0 zoo uses x1/x2;
# revisit in Phase 3 if needed).

# CmdStan sampler diagnostics, in CSV column order.
.BRMSCUDA_DIAG_NAMES <- c("accept_stat__", "stepsize__", "treedepth__",
                          "n_leapfrog__", "divergent__", "energy__")

# Variable names in the CSV header: parameters in IR (== Stan skeleton)
# order, dot-flattened for arrays, then the RE transformed parameter r_1_1
# (P3.7), then lprior and generated quantities (b_Intercept). The RE tpar
# order (r_1_1 before lprior) is pinned against the oracle's
# variable_skeleton() by inst/validation/check_re_layout.R.
# TRUE when the Stan declaration is a vector/array (named b.1/b[1] even when it
# has a single element). `size == 1` alone is NOT enough: `vector[1] b` (one
# predictor, e.g. y ~ x) must still be written as b.1, otherwise brms's
# rename_pars() cannot map it to b_x and fixef() silently drops the slope.
.brmscuda_param_is_vector <- function(p) {
  isTRUE(p$is_vector) || p$size > 1L
}

# Per-element Stan-style variable names for one parameter (BRACKET form),
# in the IR's FLAT q order:
#   scalar                    -> "Intercept"
#   vector[K]                 -> "b[1]" ... "b[K]"
#   array[M] vector[N]        -> "z_1[1][1]" ... "z_1[1][N]" "z_1[2][1]" ...
#     (p$dim = c(M, N); FIRST index slowest — the q layout order: element
#     (m, n) sits at q offset (m-1)*N + n, which is both the IR's flat q
#     order and Stan's own unconstrained-q order for array[M] vector[N],
#     pinned by the G2 constrain_params parity after the M x N transpose).
# NOTE: this is NOT CmdStan's CSV COLUMN order for dim'd params with M > 1
# — CmdStan writes the FIRST index fastest (z_1.1.1 z_1.2.1 z_1.1.2 ...,
# pinned against the oracle's CSV header
# 2026-12-11). The CSV emission path uses .brmscuda_param_csv_names()
# instead; this function is the q-order reference used by the G2/G3 gates'
# name-based CSV reads (order-independent) and run_g3's flat-order match.
.brmscuda_param_vnames <- function(p) {
  if (!.brmscuda_param_is_vector(p)) {
    return(p$name)
  }
  if (!is.null(p$csv_dim)) {
    # item 5 matrix-valued param whose comparison order IS column-major
    # (correlated z_t: matrix[M, N], q order == CSV order; L_t: the
    # CONSTRAINED K x K factor — K^2 comparison entries, not the K(K-1)/2
    # free q values). Element k (column-major, i fastest) is (i, j) with
    # i = (k-1) %% M + 1, j = (k-1) %/% M + 1.
    M <- p$csv_dim[1]
    N <- p$csv_dim[2]
    n_el <- if (identical(as.integer(p$transform), 4L)) M * N else p$size
    nm <- character(0)
    for (k in seq_len(n_el)) {
      nm <- c(nm, sprintf("%s[%d][%d]", p$name,
                          (k - 1L) %% M + 1L, (k - 1L) %/% M + 1L))
    }
    return(nm)
  }
  if (is.null(p$dim)) {
    n_c <- if (!is.null(p$constrained_size)) p$constrained_size else p$size
    return(paste0(p$name, "[", seq_len(n_c), "]"))
  }
  nm <- character(0)
  for (m in seq_len(p$dim[1])) {
    for (n in seq_len(p$dim[2])) {
      nm <- c(nm, sprintf("%s[%d][%d]", p$name, m, n))
    }
  }
  nm
}

# Per-element CSV COLUMN names for one parameter, in CmdStan's CSV order
# (dot-flattened): scalars as-is; vector[K] -> name.1 ... name.K;
# array[M] vector[N] -> FIRST index fastest:
#   z_1.1.1 z_1.2.1 ... z_1.M.1 z_1.1.2 ... z_1.M.N
# (pinned against the oracle's CSV header: probe_g5_inject4.R,
# 2026-12-11 — Stan's CSV column order differs from its q order for
# dim'd params with M > 1).
.brmscuda_param_csv_names <- function(p) {
  if (!.brmscuda_param_is_vector(p)) {
    return(p$name)
  }
  if (!is.null(p$csv_dim)) {
    # item 5 matrix-valued param (correlated z_t: matrix[M, N]; L_t: the
    # CONSTRAINED K x K cholesky factor, not the K(K-1)/2 free q values):
    # two-index dot names, FIRST index fastest — for the correlated z_t
    # that order coincides with the q order (both column-major; pinned
    # against the oracle CSV header).
    M <- p$csv_dim[1]
    N <- p$csv_dim[2]
    nm <- character(0)
    for (j in seq_len(N)) {
      for (i in seq_len(M)) {
        nm <- c(nm, sprintf("%s.%d.%d", p$name, i, j))
      }
    }
    return(nm)
  }
  if (is.null(p$dim)) {
    n_c <- if (!is.null(p$constrained_size)) p$constrained_size else p$size
    return(paste0(p$name, ".", seq_len(n_c)))
  }
  nm <- character(0)
  for (n in seq_len(p$dim[2])) {
    for (m in seq_len(p$dim[1])) {
      nm <- c(nm, sprintf("%s.%d.%d", p$name, m, n))
    }
  }
  nm
}

# q index of each CmdStan-ordered CSV column of a dim'd param: CSV position
# k = (n-1)*M + m holds element (m, n), which sits at q index (m-1)*N + n.
.brmscuda_param_csv_qidx <- function(p) {
  M <- p$dim[1]
  N <- p$dim[2]
  m_seq <- rep(seq_len(M), times = N)
  n_seq <- rep(seq_len(N), each = M)
  (m_seq - 1L) * N + n_seq
}

.brmscuda_csv_varnames <- function(ir) {
  vn <- character(0)
  for (p in ir$params) {
    # CmdStan CSV column order (dim'd params: first index fastest — see
    # .brmscuda_param_csv_names); matches the oracle's CSV header.
    vn <- c(vn, .brmscuda_param_csv_names(p))
  }
  # Item 27: shrinkage transformed parameters (Stan order: b, sdb, [R2D2_tau2], scales)
  if (!is.null(ir$shrinkage)) {
    Ks <- as.integer(ir$shrinkage$Kscales)
    vn <- c(vn,
            sprintf("b.%d", seq_len(ir$Kc)),
            sprintf("sdb.%d", seq_len(ir$Kc)),
            if (identical(ir$shrinkage$type, "R2D2")) "R2D2_tau2",
            sprintf("scales.%d", seq_len(Ks)))
  }
  # Item 12: constant() scalar parameters are declared in transformed
  # parameters (before RE r_t_m and lprior), in Stan order: Intercept, global, global2.
  if (!is.null(ir$constants)) {
    vn <- c(vn, names(ir$constants))
  }
  # Item 20: smooth transformed parameters s_i_j = sds_i[j] * zs_i_j (before RE & lprior)
  if (!is.null(ir$smooth)) {
    for (i in seq_len(ir$smooth$S)) {
      ti <- ir$smooth$terms[[i]]
      for (j in seq_len(ti$nb)) {
        vn <- c(vn, sprintf("s_%d_%d.%d", i, j, seq_len(ti$knots[j])))
      }
    }
  }
  # P3.7 + item 4: the transformed parameters r_t_m (group-level effects,
  # r_t_m = sd_t[m] * z_t[m], one vector[N_t] per diagonal coefficient m —
  # Stan declares them in order r_t_1, r_t_2, ...) sit between the
  # parameters and lprior, in Stan term order — pinned against the oracle's
  # variable_skeleton() by inst/validation/check_re_layout.R and
  # probe_re_multi_layout.out (multi/nested: r_1_1 before r_2_1).
  # item 5 (correlated): Stan declares matrix[N_t, M_t] r_t FIRST (CSV:
  # first index = group fastest), then the coefficient vectors r_t_1, r_t_2
  # (probe_csv5.R header order).
  if (!is.null(ir$re)) {
    for (t in seq_len(ir$re$T)) {
      M_t <- ir$re[[sprintf("M_%d", t)]]
      N_t <- ir$re[[sprintf("N_%d", t)]]
      if (isTRUE(ir$re$corr_t[t])) {
        for (m in seq_len(M_t)) {
          vn <- c(vn, sprintf("r_%d.%d.%d", t, seq_len(N_t), m))
        }
      }
      dpar_nm_t <- if (!is.null(ir$re$dpar_name_t)) ir$re$dpar_name_t[[t]] else rep("", M_t)
      for (m in seq_len(M_t)) {
        pfx <- if (nzchar(dpar_nm_t[m])) sprintf("r_%d_%s_%d", t, dpar_nm_t[m], m) else sprintf("r_%d_%d", t, m)
        vn <- c(vn, sprintf("%s.%d", pfx, seq_len(N_t)))
      }
    }
  }
  # Item 30: me() transformed parameters Xme_1..M = meanme_1[m] + sdme_1[m] * zme_m
  if (!is.null(ir$me)) {
    for (m in seq_len(ir$me$Mme)) {
      vn <- c(vn, sprintf("Xme_%d.%d", m, seq_len(ir$me$N)))
    }
  }
  # Item 35: mixture() transformed parameters ([Intercept_mu1..K], theta1..K)
  if (!is.null(ir$mixture)) {
    if (isTRUE(ir$mixture$ordered)) {
      vn <- c(vn, sprintf("Intercept_mu%d", seq_len(ir$mixture$K)))
    }
    vn <- c(vn, sprintf("theta%d", seq_len(ir$mixture$K)))
  }
  vn <- c(vn, "lprior",
          if (!is.null(ir$ordinal)) {
            sprintf("b_Intercept.%d", seq_len(ir$ordinal$nthres))
          } else if (isTRUE(ir$has_intercept)) {
            "b_Intercept"
          })
  if (!is.null(ir$dpar1) && isTRUE(ir$dpar1$has_intercept)) {
    vn <- c(vn, sprintf("b_%s_Intercept", ir$dpar1$name))
  }
  if (!is.null(ir$dpar2) && isTRUE(ir$dpar2$has_intercept)) {
    vn <- c(vn, sprintf("b_%s_Intercept", ir$dpar2$name))
  }
  if (!is.null(ir$dpar3) && isTRUE(ir$dpar3$has_intercept)) {
    vn <- c(vn, sprintf("b_%s_Intercept", ir$dpar3$name))
  }
  if (!is.null(ir$categorical)) {
    for (dp in ir$categorical$dpars) {
      if (isTRUE(dp$has_intercept)) {
        vn <- c(vn, sprintf("b_%s_Intercept", dp$name))
      }
    }
  }
  if (!is.null(ir$mixture)) {
    for (cp in ir$mixture$comps) {
      if (isTRUE(cp$has_intercept)) {
        vn <- c(vn, sprintf("b_%s_Intercept", cp$dp_name))
      }
    }
  }
  if (!is.null(ir$mv)) {
    for (rp in ir$mv$resps) {
      if (isTRUE(rp$has_intercept)) {
        vn <- c(vn, sprintf("b_%s_Intercept", rp$name))
      }
    }
    if (isTRUE(ir$mv$has_rescor)) {
      R <- as.integer(ir$mv$R)
      for (j in seq_len(R)) {
        for (i in seq_len(R)) {
          vn <- c(vn, sprintf("Rescor.%d.%d", i, j))
        }
      }
      vn <- c(vn, sprintf("rescor.%d", seq_len((R * (R - 1L)) %/% 2L)))
    }
  }
  # item 5 generated quantities (Stan declaration order: Cor_t =
  # multiply_lower_tri_self_transpose(L_t) — CSV column-major K x K — then
  # cor_t, the lower-triangular off-diagonals, vector[choose(K, 2)]).
  if (!is.null(ir$re) && any(ir$re$corr_t %in% TRUE)) {
    for (t in seq_len(ir$re$T)) {
      if (isTRUE(ir$re$corr_t[t])) {
        K <- ir$re[[sprintf("M_%d", t)]]
        for (j in seq_len(K)) {
          for (i in seq_len(K)) {
            vn <- c(vn, sprintf("Cor_%d.%d.%d", t, i, j))
          }
        }
        vn <- c(vn, sprintf("cor_%d.%d", t,
                            seq_len((K * (K - 1L)) %/% 2L)))
      }
    }
  }
  vn
}

# CSV number formatting: 15 significant digits round-trips doubles within
# ~1e-15 relative — far inside every gate tolerance; plain as.character()
# would do too but stays decimal (no scientific notation) for readability.
# NOTE: distinct name from codegen's .brmscuda_fmt_num (C++ literals) —
# package-internal function names share one namespace (collision broke
# codegen's Inf spelling once; do not reuse names across R/ files).
.brmscuda_fmt_csv_num <- function(x) {
  sprintf("%.17g", x)
}

# Full draws table in CSV column order (chain-major rows): lp__, the six
# diagnostics, then the constrained parameters + generated quantities.
# Built as a named list of vectors so column names are exact (as.data.frame
# on a list containing matrices would mangle "b.1" into "b1").
.brmscuda_draws_table <- function(ir, sample) {
  X <- .brmscuda_constrain_draws(ir, sample$draws_q)
  lprior <- .brmscuda_lprior_draws(ir, X)
  n_draws_tot <- nrow(sample$draws_q)
  shr_tp <- if (!is.null(ir$shrinkage)) .brmscuda_shrinkage_tpars(ir, X) else NULL
  b_mat <- if (!is.null(shr_tp)) shr_tp$b else X$b
  b_int <- if (!is.null(ir$ordinal)) {
    shift <- if (ir$Kc > 0L) as.numeric(b_mat %*% ir$data$means_X) else numeric(n_draws_tot)
    sweep(X$Intercept, 1L, shift, "+")
  } else if (isTRUE(ir$has_intercept)) {
    int_v <- if (!is.null(ir$constants) && !is.null(ir$constants[["Intercept"]])) {
      rep(as.numeric(ir$constants[["Intercept"]]), n_draws_tot)
    } else {
      X$Intercept[, 1L]
    }
    if (ir$Kc > 0L) int_v - as.numeric(b_mat %*% ir$data$means_X) else int_v
  } else {
    NULL
  }
  cols <- list(
    lp__ = sample$lp,
    accept_stat__ = sample$accept,
    stepsize__ = sample$stepsize,
    treedepth__ = as.integer(sample$treedepth),
    n_leapfrog__ = as.integer(sample$n_leapfrog),
    divergent__ = as.integer(sample$divergent),
    energy__ = sample$energy
  )
  for (p in ir$params) {
    Xp <- X[[p$name]]
    if (!.brmscuda_param_is_vector(p)) {
      cols[[p$name]] <- Xp[, 1L]
    } else if (!is.null(p$csv_dim)) {
      # matrix-valued param: correlated z_t (transform 0) or by sd matrix
      # (item 6, transform 1) — both CSV order == q order (column-major);
      # L_t (transform 4 — the CONSTRAINED K x K factor; X$L_t is n x K x K,
      # CSV column-major L_t.i.j).
      nms_p <- .brmscuda_param_csv_names(p)
      if (identical(as.integer(p$transform), 4L)) {
        K <- p$K
        for (j in seq_len(K)) {
          for (i in seq_len(K)) {
            cols[[sprintf("%s.%d.%d", p$name, i, j)]] <- Xp[, i, j]
          }
        }
      } else {
        for (k in seq_len(p$size)) {
          cols[[nms_p[k]]] <- Xp[, k]
        }
      }
    } else if (is.null(p$dim)) {
      # plain vector[K] or simplex[K]: CSV order == column order (name.1 ... name.K)
      nms_p <- .brmscuda_param_csv_names(p)
      n_c <- if (!is.null(p$constrained_size)) p$constrained_size else p$size
      for (k in seq_len(n_c)) {
        cols[[nms_p[k]]] <- Xp[, k]
      }
    } else {
      # array[M] vector[N]: CmdStan CSV column order is FIRST index
      # fastest (z_1.1.1 z_1.2.1 ...), but Xp's columns are in q order
      # (first index slowest, element (m, n) at (m-1)*N + n) — pair each
      # CSV column with its q index (item 4 fix; pinned against the
      # oracle's CSV header).
      nms_p <- .brmscuda_param_csv_names(p)
      qidx <- .brmscuda_param_csv_qidx(p)
      for (k in seq_len(p$size)) {
        cols[[nms_p[k]]] <- Xp[, qidx[k]]
      }
    }
  }
  # Item 27: shrinkage transformed parameters (b, sdb, [R2D2_tau2], scales)
  if (!is.null(shr_tp)) {
    for (k in seq_len(ir$Kc)) cols[[sprintf("b.%d", k)]] <- shr_tp$b[, k]
    for (k in seq_len(ir$Kc)) cols[[sprintf("sdb.%d", k)]] <- shr_tp$sdb[, k]
    if (!is.null(shr_tp$R2D2_tau2)) cols$R2D2_tau2 <- shr_tp$R2D2_tau2
    for (k in seq_len(ir$shrinkage$Kscales)) cols[[sprintf("scales.%d", k)]] <- shr_tp$scales[, k]
  }
  # Item 12: constant() scalar parameters sit in transformed parameters before RE/lprior.
  if (!is.null(ir$constants)) {
    n_draws_tot <- nrow(sample$draws_q)
    for (cnm in names(ir$constants)) {
      cols[[cnm]] <- rep(as.numeric(ir$constants[[cnm]]), n_draws_tot)
    }
  }
  # Item 20: smooth transformed parameters s_i_j = sds_i[j] * zs_i_j
  if (!is.null(ir$smooth)) {
    for (i in seq_len(ir$smooth$S)) {
      ti <- ir$smooth$terms[[i]]
      if (ti$nb > 0L) {
        sds_i <- X[[sprintf("sds_%d", i)]]
        for (j in seq_len(ti$nb)) {
          zs_ij <- X[[sprintf("zs_%d_%d", i, j)]]
          s_ij <- zs_ij * sds_i[, j]
          for (k in seq_len(ti$knots[j])) {
            cols[[sprintf("s_%d_%d.%d", i, j, k)]] <- s_ij[, k]
          }
        }
      }
    }
  }
  # P3.7 + item 4: transformed parameters r_t_m (Stan: r_t_m = sd_t[m] .*
  # z_t[m], one vector[N_t] per coefficient m), between the params and
  # lprior, in Stan term order (pinned by
  # probe_re_multi_layout.out). X$z_t is the flat row-major q
  # layout: column (m, level) sits at column index (m - 1) * N_t + level.
  gq <- list()  # item 5 generated quantities (appended after b_Intercept)
  if (!is.null(ir$re)) {
    for (t in seq_len(ir$re$T)) {
      M_t <- ir$re[[sprintf("M_%d", t)]]
      N_t <- ir$re[[sprintf("N_%d", t)]]
      sd_t <- X[[sprintf("sd_%d", t)]]
      z_t <- X[[sprintf("z_%d", t)]]
      if (isTRUE(ir$re$corr_t[t])) {
        # item 5 / item 32: r_t = scale_r_cor(z_t, sd_t, L_t) = transpose(
        # diag_pre_multiply(SD, L) * z_t) for general K = M_t >= 2.
        L_t <- X[[sprintf("L_%d", t)]]
        r1 <- array(0, dim = c(nrow(z_t), N_t, M_t))
        for (g in seq_len(N_t)) {
          for (m in seq_len(M_t)) {
            acc <- numeric(nrow(z_t))
            for (l in seq_len(m)) {
              acc <- acc + L_t[, m, l] * z_t[, (g - 1L) * M_t + l]
            }
            r1[, g, m] <- sd_t[, m] * acc
          }
        }
        dpar_nm_t <- if (!is.null(ir$re$dpar_name_t)) ir$re$dpar_name_t[[t]] else rep("", M_t)
        for (m in seq_len(M_t)) {
          for (g in seq_len(N_t)) {
            cols[[sprintf("r_%d.%d.%d", t, g, m)]] <- r1[, g, m]
          }
        }
        for (m in seq_len(M_t)) {
          pfx <- if (nzchar(dpar_nm_t[m])) sprintf("r_%d_%s_%d", t, dpar_nm_t[m], m) else sprintf("r_%d_%d", t, m)
          for (g in seq_len(N_t)) {
            cols[[sprintf("%s.%d", pfx, g)]] <- r1[, g, m]
          }
        }
        # generated quantities (Stan order: Cor_t then cor_t): Cor_t =
        # multiply_lower_tri_self_transpose(L_t) = L L^T (CSV column-major);
        # cor_t extracts the lower-triangular off-diagonals (Stan: for k, j
        # < k: cor[choose(k-1, 2) + j] = Cor[j, k]).
        n_draw <- nrow(z_t)
        K <- M_t
        Cor <- array(0, dim = c(n_draw, K, K))
        for (i in seq_len(K)) {
          for (j in seq_len(K)) {
            Cor[, i, j] <- rowSums(L_t[, i, ] * L_t[, j, ])
          }
        }
        for (j in seq_len(K)) {
          for (i in seq_len(K)) {
            gq[[sprintf("Cor_%d.%d.%d", t, i, j)]] <- Cor[, i, j]
          }
        }
        kk <- 0L
        for (k in seq.int(2L, K)) {
          for (j in seq_len(k - 1L)) {
            kk <- kk + 1L
            gq[[sprintf("cor_%d.%d", t, kk)]] <- Cor[, j, k]
          }
        }
      } else {
        # item 6 (by): sd_t is matrix[M_t, Nby_t] (column-major q); group g
        # uses sd_t[m, Jby[g]] (q index (Jby[g]-1)*M_t + m). Non-by: sd_t[m].
        Jby <- ir$re$Jby_t[[t]]
        dpar_nm_t <- if (!is.null(ir$re$dpar_name_t)) ir$re$dpar_name_t[[t]] else rep("", M_t)
        for (m in seq_len(M_t)) {
          if (is.null(Jby)) {
            sd_m <- sd_t[, m]
          } else {
            sd_m <- sd_t[, (Jby - 1L) * M_t + m]
          }
          r <- sd_m * z_t[, ((m - 1L) * N_t + 1L):(m * N_t)]
          pfx <- if (nzchar(dpar_nm_t[m])) sprintf("r_%d_%s_%d", t, dpar_nm_t[m], m) else sprintf("r_%d_%d", t, m)
          for (n in seq_len(N_t)) {
            cols[[sprintf("%s.%d", pfx, n)]] <- r[, n]
          }
        }
      }
    }
  }
  # Item 30: me() transformed parameters Xme_m = meanme_1[m] + sdme_1[m] * zme_m
  if (!is.null(ir$me)) {
    for (m in seq_len(ir$me$Mme)) {
      zm <- X[[sprintf("zme_%d", m)]]
      xm <- sweep(zm * X$sdme_1[, m], 1L, X$meanme_1[, m], "+")
      for (n in seq_len(ir$me$N)) {
        cols[[sprintf("Xme_%d.%d", m, n)]] <- xm[, n]
      }
    }
  }
  # Item 35: mixture() transformed parameters ([Intercept_mu1..K], theta1..K)
  if (!is.null(ir$mixture)) {
    if (isTRUE(ir$mixture$ordered)) {
      for (k in seq_len(ir$mixture$K)) {
        cols[[sprintf("Intercept_mu%d", k)]] <- X$ordered_Intercept[, k]
      }
    }
    for (k in seq_len(ir$mixture$K)) {
      cols[[sprintf("theta%d", k)]] <- X$theta[, k]
    }
  }
  cols$lprior <- lprior
  if (!is.null(ir$ordinal)) {
    for (k in seq_len(ir$ordinal$nthres)) {
      cols[[sprintf("b_Intercept.%d", k)]] <- b_int[, k]
    }
  } else if (!is.null(b_int)) {
    cols$b_Intercept <- b_int
  }
  cat_dpars <- if (!is.null(ir$categorical)) ir$categorical$dpars else list()
  for (dp in c(list(ir$dpar1, ir$dpar2, ir$dpar3), cat_dpars)) {
    if (!is.null(dp) && isTRUE(dp$has_intercept)) {
      i_nm <- paste0("Intercept_", dp$name)
      b_nm <- paste0("b_", dp$name)
      iv <- if (!is.null(dp$const_int)) {
        rep(as.numeric(dp$const_int), n_draws_tot)
      } else {
        X[[i_nm]][, 1L]
      }
      cols[[sprintf("b_%s_Intercept", dp$name)]] <-
        if (dp$Kc > 0L) iv - as.numeric(X[[b_nm]] %*% dp$means_X) else iv
    }
  }
  if (!is.null(ir$mixture)) {
    for (cp in ir$mixture$comps) {
      if (isTRUE(cp$has_intercept)) {
        iv <- if (isTRUE(ir$mixture$ordered)) {
          X$ordered_Intercept[, cp$k]
        } else {
          X[[paste0("Intercept_", cp$dp_name)]][, 1L]
        }
        b_nm <- paste0("b_", cp$dp_name)
        cols[[sprintf("b_%s_Intercept", cp$dp_name)]] <-
          if (cp$Kc > 0L) iv - as.numeric(X[[b_nm]] %*% cp$means_X) else iv
      }
    }
  }
  if (!is.null(ir$mv)) {
    for (rp in ir$mv$resps) {
      if (isTRUE(rp$has_intercept)) {
        i_nm <- paste0("Intercept_", rp$name)
        b_nm <- paste0("b_", rp$name)
        iv <- X[[i_nm]][, 1L]
        cols[[sprintf("b_%s_Intercept", rp$name)]] <-
          if (rp$Kc > 0L) iv - as.numeric(X[[b_nm]] %*% rp$means_X) else iv
      }
    }
    if (isTRUE(ir$mv$has_rescor)) {
      R <- as.integer(ir$mv$R)
      Lr <- X[["Lrescor"]]
      Resc <- array(0, dim = c(n_draws_tot, R, R))
      for (i in seq_len(R)) {
        for (j in seq_len(R)) {
          Resc[, i, j] <- rowSums(Lr[, i, ] * Lr[, j, ])
        }
      }
      for (j in seq_len(R)) {
        for (i in seq_len(R)) {
          gq[[sprintf("Rescor.%d.%d", i, j)]] <- Resc[, i, j]
        }
      }
      kk <- 0L
      for (k in seq.int(2L, R)) {
        for (j in seq_len(k - 1L)) {
          kk <- kk + 1L
          gq[[sprintf("rescor.%d", kk)]] <- Resc[, j, k]
        }
      }
    }
  }
  for (nm in names(gq)) {
    cols[[nm]] <- gq[[nm]]
  }
  stopifnot(identical(names(cols),
                      c("lp__", .BRMSCUDA_DIAG_NAMES,
                        .brmscuda_csv_varnames(ir))))
  as.data.frame(cols)
}

# One CmdStan-format CSV for one chain.
.brmscuda_write_chain_csv <- function(M, varnames, sample, chain,
                                      path, name, start_dt) {
  m <- sample$meta
  hdr <- c(
    "# stan_version_major = 2",
    "# stan_version_minor = 38",
    "# stan_version_patch = 0",
    sprintf("# model = %s", name),
    sprintf("# start_datetime = %s", start_dt),
    "# method = sample",
    "#   sample",
    sprintf("#     num_samples = %d", m$draws * m$thin),   # CmdStan counts before thinning
    sprintf("#     num_warmup = %d", m$warmup),
    "#     save_warmup = false",
    sprintf("#     thin = %d", m$thin),
    "#     adapt",
    "#       engaged = true",
    "#       gamma = 0.05",
    sprintf("#       delta = %s", .brmscuda_fmt_csv_num(m$adapt_delta)),
    "#       kappa = 0.75",
    "#       t0 = 10",
    "#       init_buffer = 75",
    "#       term_buffer = 50",
    "#       window = 25",
    "#       save_metric = false",
    "#     algorithm = hmc",
    "#       hmc",
    "#         engine = nuts",
    "#           nuts",
    sprintf("#             max_depth = %d", m$max_treedepth),
    sprintf("#         metric = %s", m$metric %||% "diag_e"),
    "#         metric_file = ",
    "#         stepsize = 1",
    "#         stepsize_jitter = 0",
    sprintf("#     num_chains = %d", m$chains),
    sprintf("# id = %d", chain),
    "# init = 0",
    "# random",
    sprintf("#   seed = %d", .brmscuda_chain_seeds(m$seed, m$chains)[chain]),
    "# output",
    sprintf("#   file = %s", path),
    "#   diagnostic_file = ",
    "#   refresh = 0",
    "#   sig_figs = 8",
    "#   profile_file = ",
    "#   save_cmdstan_config = false",
    "# num_threads = 1"
  )
  colnames_M <- c("lp__", .BRMSCUDA_DIAG_NAMES, varnames)
  stopifnot(identical(names(M), colnames_M))
  rows <- ((chain - 1L) * m$draws + 1L):(chain * m$draws)
  Mc <- M[rows, , drop = FALSE]
  # format each column once, then paste rows
  fmt <- lapply(Mc, function(v) {
    if (is.integer(v)) as.character(v) else .brmscuda_fmt_csv_num(v)
  })
  body <- do.call(paste, c(as.data.frame(fmt, stringsAsFactors = FALSE),
                           list(sep = ",")))
  writeLines(c(hdr, paste(colnames_M, collapse = ","), body), path)
}

# brms::read_csv_as_stanfit() stops with more than four chains whose files hold no mass
# matrix, so read four at a time.
.read_stanfit <- function(files, adapt_delta, max_treedepth) {
  # The reader draws a random order for rstan::extract(permuted = TRUE). A fixed one keeps
  # equal fits equal, and the random numbers of the session as they were.
  withr::local_seed(1L)
  part <- (seq_along(files) - 1L) %/% 4L
  fit <- lapply(unique(part), function(i) brms::read_csv_as_stanfit(files[part == i]))
  fit <- if (length(fit) == 1L) fit[[1L]] else rstan::sflist2stanfit(fit)
  # control_params() and the advice about divergent transitions read the settings here
  for (ch in seq_along(files)) {
    a <- attr(fit@sim$samples[[ch]], "args")
    a$chain_id <- ch
    a$control <- list(adapt_delta = adapt_delta, max_treedepth = max_treedepth)
    attr(fit@sim$samples[[ch]], "args") <- a
  }
  fit
}

#' Convert GPU draws to a brmsfit object
#'
#' Converts the output of [brmscuda_sample()] into a brmsfit by emitting
#' CmdStan-format CSVs (constrained draws + generated quantities + sampler
#' diagnostics) and running them through brms's own `read_csv_as_stanfit()` +
#' `rename_pars()` — the same path brms's cmdstanr backend uses, so the
#' result is structurally identical to a Stan-fitted brmsfit and all brms
#' post-processing (summary, fixef, posterior_epred, ...) works on it.
#'
#' No compiled Stan model is attached. [brm_cuda()] gives its fits a class whose
#' [update()][update.brmsfit_cuda] runs on the GPU.
#'
#' @param formula A brms formula (`brms::bf()` or plain formula) — exactly as
#'   passed to [brmscuda_ir()].
#' @param data Data frame — exactly as passed to [brmscuda_ir()].
#' @param ir An IR list from [brmscuda_ir()] — the same one `sample` was
#'   produced from (its transforms define the constrained scale).
#' @param sample A list from [brmscuda_sample()].
#' @param family,prior Passed to `brms::brm(empty = TRUE)` for the brmsfit
#'   skeleton; must match the IR build (default `NULL` = brms defaults).
#' @param dir Directory for the emitted CSVs (default:
#'   `file.path(tempdir(), "brmscuda")`).
#' @param name Model tag for the CSV file names (default:
#'   `brmscuda_<structure hash>`); also becomes the stanfit `model_name`.
#' @param exclude Names of the Stan variables to leave out. By default the ones that
#'   `brm()` leaves out, such as the standardized group-level effects `z_1`, which
#'   `save_pars = save_pars(all = TRUE)` keeps.
#' @param ... Passed on to `brms::brm(empty = TRUE)`.
#' @return A brmsfit with the GPU draws; `attributes(fit)$brmscuda` records
#'   the structure hash, run metadata, and CSV paths.
#' @export
as_brmsfit <- function(formula, data, ir, sample, family = NULL,
                       prior = NULL, dir = NULL, name = NULL, exclude = NULL, ...) {
  if (!is.list(ir) || is.null(ir$structure_hash)) {
    stop("brmscuda: 'ir' must be a brmscuda_ir() result", call. = FALSE)
  }
  if (!is.list(sample) || is.null(sample$draws_q) ||
      is.null(sample$meta)) {
    stop("brmscuda: 'sample' must be a brmscuda_sample() result", call. = FALSE)
  }
  data <- .plain_data(data)
  if (!is.null(sample$meta$structure_hash) &&
      !identical(sample$meta$structure_hash, ir$structure_hash)) {
    stop("brmscuda: 'sample' was produced from a different IR (structure ",
         "hash mismatch); re-sample with this IR", call. = FALSE)
  }
  if (any(sample$init_fail != 0L)) {
    stop("brmscuda: ", sum(sample$init_fail), " of ",
         length(sample$init_fail),
         " chain(s) failed initialisation; re-sample with a different seed",
         call. = FALSE)
  }
  m <- sample$meta
  n_out <- m$chains * m$draws
  if (nrow(sample$draws_q) != n_out) {
    stop("brmscuda: sample draws (", nrow(sample$draws_q), " rows) do not ",
         "match meta (", m$chains, " x ", m$draws, " = ", n_out, ")",
         call. = FALSE)
  }

  # constrain + generated quantities + CSV column layout (.brmscuda_draws_table
  # asserts the exact column order)
  varnames <- .brmscuda_csv_varnames(ir)
  M <- .brmscuda_draws_table(ir, sample)
  skel <- .brms_empty(formula, data = data, family = family, prior = prior, ...)
  if (is.null(exclude)) exclude <- .excluded_pars(skel)
  drop <- sub("[.].*$", "", varnames) %in% exclude
  if (any(drop)) {
    M <- M[!names(M) %in% varnames[drop]]
    varnames <- varnames[!drop]
  }

  # emit one CmdStan-format CSV per chain
  if (is.null(dir)) {
    dir <- file.path(tempdir(), "brmscuda")
  }
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  if (is.null(name)) {
    name <- paste0("brmscuda_", substr(ir$structure_hash, 1L, 8L))
  }
  # unique per call, so that two fits never write to the same files
  ts <- sub("^t", "", basename(tempfile("t", tmpdir = dir)))
  start_dt <- format(Sys.time(), "%Y-%m-%d %H:%M:%S UTC")
  files <- file.path(dir, sprintf("%s-%s-%d.csv", name, ts,
                                  seq_len(m$chains)))
  for (ch in seq_len(m$chains)) {
    .brmscuda_write_chain_csv(M, varnames, sample, ch, files[[ch]],
                              name, start_dt)
  }

  # CmdStan CSVs -> stanfit (brms's own reader; model = NULL is fine — it is
  # only stored for update-by-model, which we do not support)
  stanfit <- .read_stanfit(files, m$adapt_delta, m$max_treedepth)

  # attach to the brm(empty = TRUE) skeleton and rename Stan names -> brms names
  skel$fit <- stanfit
  skel <- brms::rename_pars(skel)
  attr(skel, "brmscuda") <- list(structure_hash = ir$structure_hash,
                                 meta = m, csv_files = files)
  skel
}