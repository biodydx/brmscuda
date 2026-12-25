// ============================================================================
// brmscuda_gp.cuh — Gaussian Process (HSGP & Exact small-N GP) math (Item 21)
//
// Included ONLY by models with gp() terms, keeping non-GP generated
// model_<hash>.cuh files byte-identical.
//
// Supports:
//   - HSGP (approximate GP with k=, c=, by=, gr=, iso=TRUE/FALSE) for all 4
//     brms covariance kernels: exp_quad, matern32, matern52, exponential.
//   - Exact small-N GP (Cholesky decomposition + exact reverse-mode Cholesky
//     adjoint, Murray 2016) with iso=TRUE/FALSE, by=, gr= (Nsubgp <= 64).
// ============================================================================

#ifndef BRMSCUDA_GP_HPP_
#define BRMSCUDA_GP_HPP_

#include "brmscuda_engine.cuh"

namespace brmscuda {
namespace gp {

enum : int {
  GP_COV_EXP_QUAD    = 0,
  GP_COV_MATERN32    = 1,
  GP_COV_MATERN52    = 2,
  GP_COV_EXPONENTIAL = 3
};

__host__ __device__ __forceinline__ double
std_normal_lpdf1(double z, double* dz) {
  static constexpr double kHalfLog2Pi = 0.91893853320467274178;
  if (dz != nullptr) *dz = -z;
  return -0.5 * z * z - kHalfLog2Pi;
}

// Spectral density constant factor (excluding sdgp^2 and lscale product).
__host__ __device__ __forceinline__ double
spd_base_const(int cov_code, int D) {
  const double d = (double)D;
  if (cov_code == GP_COV_EXP_QUAD) {
    return pow(2.0 * engine::kPi, 0.5 * d);
  }
  if (cov_code == GP_COV_MATERN32) {
    return (pow(2.0, d) * pow(engine::kPi, 0.5 * d) *
            tgamma(0.5 * (d + 3.0)) * pow(3.0, 1.5)) /
           (0.5 * sqrt(engine::kPi));
  }
  if (cov_code == GP_COV_MATERN52) {
    return (pow(2.0, d) * pow(engine::kPi, 0.5 * d) *
            tgamma(0.5 * (d + 5.0)) * pow(5.0, 2.5)) /
           (0.75 * sqrt(engine::kPi));
  }
  // GP_COV_EXPONENTIAL (Matern 1/2)
  return (pow(2.0, d) * pow(engine::kPi, 0.5 * d) *
          tgamma(0.5 * (d + 1.0))) /
         sqrt(engine::kPi);
}

// Forward HSGP: compute sqrt_spd[m] and rgp[m] = sqrt_spd[m] * zgp[m] for m=0..NB-1.
// slambda is [NB x Dgp] row-major in aux_d.
__host__ __device__ __forceinline__ bool
hsgp_forward(int cov_code, int Dgp, int Dls, int NB,
             const double* slambda, double sdgp, const double* lscale,
             const double* zgp, double* sqrt_spd, double* rgp) {
  if (!(sdgp > 0.0 && sdgp < engine::kInf)) return false;
  double ls_prod = 1.0;
  if (Dls == 1) {
    if (!(lscale[0] > 0.0 && lscale[0] < engine::kInf)) return false;
    ls_prod = pow(lscale[0], (double)Dgp);
  } else {
    for (int d = 0; d < Dls; ++d) {
      if (!(lscale[d] > 0.0 && lscale[d] < engine::kInf)) return false;
      ls_prod *= lscale[d];
    }
  }
  const double c_all = sdgp * sdgp * spd_base_const(cov_code, Dgp) * ls_prod;
  if (!(c_all >= 0.0 && c_all < engine::kInf)) return false;

  const double c_m = (cov_code == GP_COV_MATERN32) ? 3.0 :
                     (cov_code == GP_COV_MATERN52) ? 5.0 : 1.0;
  const double expo = (cov_code == GP_COV_MATERN32) ? -0.5 * (Dgp + 3.0) :
                      (cov_code == GP_COV_MATERN52) ? -0.5 * (Dgp + 5.0) :
                                                      -0.5 * (Dgp + 1.0);
  for (int m = 0; m < NB; ++m) {
    const double* sl = slambda + m * Dgp;
    double qform = 0.0;
    if (Dls == 1) {
      const double ls2 = lscale[0] * lscale[0];
      double ds = 0.0;
      for (int d = 0; d < Dgp; ++d) ds += sl[d] * sl[d];
      qform = ls2 * ds;
    } else {
      for (int d = 0; d < Dgp; ++d) {
        const double t = lscale[d] * sl[d];
        qform += t * t;
      }
    }
    double spd_m;
    if (cov_code == GP_COV_EXP_QUAD) {
      spd_m = c_all * exp(-0.5 * qform);
    } else {
      spd_m = c_all * pow(c_m + qform, expo);
    }
    const double ss = sqrt(spd_m);
    sqrt_spd[m] = ss;
    rgp[m] = ss * zgp[m];
  }
  return true;
}

// Backward HSGP: from g_rgp[NB] accumulate gradients into *g_sdgp, g_lscale[Dls],
// and g_zgp[NB] (in CONSTRAINED space; caller multiplies by dx/dq).
__host__ __device__ __forceinline__ void
hsgp_backward(int cov_code, int Dgp, int Dls, int NB,
              const double* slambda, double sdgp, const double* lscale,
              const double* sqrt_spd, const double* rgp, const double* g_rgp,
              double* g_sdgp, double* g_lscale, double* g_zgp) {
  const double c_m = (cov_code == GP_COV_MATERN32) ? 3.0 :
                     (cov_code == GP_COV_MATERN52) ? 5.0 : 1.0;
  const double expo = (cov_code == GP_COV_MATERN32) ? -0.5 * (Dgp + 3.0) :
                      (cov_code == GP_COV_MATERN52) ? -0.5 * (Dgp + 5.0) :
                                                      -0.5 * (Dgp + 1.0);
  const double inv_sdgp = 1.0 / sdgp;
  for (int m = 0; m < NB; ++m) {
    const double gr = g_rgp[m];
    g_zgp[m] += gr * sqrt_spd[m];
    const double gr_r = gr * rgp[m];
    *g_sdgp += gr_r * inv_sdgp;
    const double* sl = slambda + m * Dgp;
    if (Dls == 1) {
      double ds = 0.0;
      for (int d = 0; d < Dgp; ++d) ds += sl[d] * sl[d];
      const double ls = lscale[0];
      double dlog_dls = (double)Dgp / ls;
      if (cov_code == GP_COV_EXP_QUAD) {
        dlog_dls -= ls * ds;
      } else {
        const double denom = c_m + ls * ls * ds;
        dlog_dls += expo * (2.0 * ls * ds) / denom;
      }
      g_lscale[0] += 0.5 * gr_r * dlog_dls;
    } else {
      double qform = 0.0;
      for (int d = 0; d < Dgp; ++d) {
        const double t = lscale[d] * sl[d];
        qform += t * t;
      }
      const double denom = c_m + qform;
      for (int d = 0; d < Dgp; ++d) {
        const double ls = lscale[d];
        const double s2 = sl[d] * sl[d];
        double dlog_dls = 1.0 / ls;
        if (cov_code == GP_COV_EXP_QUAD) {
          dlog_dls -= ls * s2;
        } else {
          dlog_dls += expo * (2.0 * ls * s2) / denom;
        }
        g_lscale[d] += 0.5 * gr_r * dlog_dls;
      }
    }
  }
}

// Parallel-cooperative HSGP helpers (zero per-thread local-memory spill):
//   1. hsgp_forward_setup() validates sdgp/lscale and computes constants once.
//   2. hsgp_forward_elem() computes a single basis index m (called for m = tid..NB).
//   3. hsgp_backward_elem() accumulates a single basis index m into g_sdgp / g_lscale.
__host__ __device__ __forceinline__ bool
hsgp_forward_setup(int cov_code, int Dgp, int Dls,
                   double sdgp, const double* lscale,
                   double* c_all_out, double* c_m_out, double* expo_out) {
  if (!(sdgp > 0.0 && sdgp < engine::kInf)) return false;
  double ls_prod = 1.0;
  if (Dls == 1) {
    if (!(lscale[0] > 0.0 && lscale[0] < engine::kInf)) return false;
    ls_prod = pow(lscale[0], (double)Dgp);
  } else {
    for (int d = 0; d < Dls; ++d) {
      if (!(lscale[d] > 0.0 && lscale[d] < engine::kInf)) return false;
      ls_prod *= lscale[d];
    }
  }
  const double c_all = sdgp * sdgp * spd_base_const(cov_code, Dgp) * ls_prod;
  if (!(c_all >= 0.0 && c_all < engine::kInf)) return false;
  *c_all_out = c_all;
  *c_m_out = (cov_code == GP_COV_MATERN32) ? 3.0 :
             (cov_code == GP_COV_MATERN52) ? 5.0 : 1.0;
  *expo_out = (cov_code == GP_COV_MATERN32) ? -0.5 * (Dgp + 3.0) :
              (cov_code == GP_COV_MATERN52) ? -0.5 * (Dgp + 5.0) :
                                              -0.5 * (Dgp + 1.0);
  return true;
}

__host__ __device__ __forceinline__ void
hsgp_forward_elem(int cov_code, int Dgp, int Dls,
                  const double* sl, const double* lscale,
                  double c_all, double c_m, double expo, double z_m,
                  double* ss_out, double* rgp_out) {
  double qform = 0.0;
  if (Dls == 1) {
    const double ls2 = lscale[0] * lscale[0];
    double ds = 0.0;
    for (int d = 0; d < Dgp; ++d) ds += sl[d] * sl[d];
    qform = ls2 * ds;
  } else {
    for (int d = 0; d < Dgp; ++d) {
      const double t = lscale[d] * sl[d];
      qform += t * t;
    }
  }
  double spd_m;
  if (cov_code == GP_COV_EXP_QUAD) {
    spd_m = c_all * exp(-0.5 * qform);
  } else {
    spd_m = c_all * pow(c_m + qform, expo);
  }
  const double ss = sqrt(spd_m);
  *ss_out = ss;
  *rgp_out = ss * z_m;
}

__host__ __device__ __forceinline__ void
hsgp_backward_elem(int cov_code, int Dgp, int Dls,
                   const double* sl, double sdgp, const double* lscale,
                   double rgp_m, double g_rgp_m,
                   double* g_sdgp, double* g_lscale) {
  const double c_m = (cov_code == GP_COV_MATERN32) ? 3.0 :
                     (cov_code == GP_COV_MATERN52) ? 5.0 : 1.0;
  const double expo = (cov_code == GP_COV_MATERN32) ? -0.5 * (Dgp + 3.0) :
                      (cov_code == GP_COV_MATERN52) ? -0.5 * (Dgp + 5.0) :
                                                      -0.5 * (Dgp + 1.0);
  const double gr_r = g_rgp_m * rgp_m;
  *g_sdgp += gr_r / sdgp;
  if (Dls == 1) {
    double ds = 0.0;
    for (int d = 0; d < Dgp; ++d) ds += sl[d] * sl[d];
    const double ls = lscale[0];
    double dlog_dls = (double)Dgp / ls;
    if (cov_code == GP_COV_EXP_QUAD) {
      dlog_dls -= ls * ds;
    } else {
      const double denom = c_m + ls * ls * ds;
      dlog_dls += expo * (2.0 * ls * ds) / denom;
    }
    g_lscale[0] += 0.5 * gr_r * dlog_dls;
  } else {
    double qform = 0.0;
    for (int d = 0; d < Dgp; ++d) {
      const double t = lscale[d] * sl[d];
      qform += t * t;
    }
    const double denom = c_m + qform;
    for (int d = 0; d < Dgp; ++d) {
      const double ls = lscale[d];
      const double s2 = sl[d] * sl[d];
      double dlog_dls = 1.0 / ls;
      if (cov_code == GP_COV_EXP_QUAD) {
        dlog_dls -= ls * s2;
      } else {
        dlog_dls += expo * (2.0 * ls * s2) / denom;
      }
      g_lscale[d] += 0.5 * gr_r * dlog_dls;
    }
  }
}

__host__ __device__ __forceinline__ bool
hsgp_forward_setup_fast(int cov_code, int Dgp, int Dls, double spd_base,
                        double sdgp, const double* lscale,
                        double* sqrt_c_all_out, double* c_m_out, double* half_expo_out) {
  if (!(sdgp > 0.0 && sdgp < engine::kInf)) return false;
  double ls_prod = 1.0;
  if (Dls == 1) {
    const double ls = lscale[0];
    if (!(ls > 0.0 && ls < engine::kInf)) return false;
    if (Dgp == 1)      ls_prod = ls;
    else if (Dgp == 2) ls_prod = ls * ls;
    else if (Dgp == 3) ls_prod = ls * ls * ls;
    else               ls_prod = pow(ls, (double)Dgp);
  } else {
    for (int d = 0; d < Dls; ++d) {
      if (!(lscale[d] > 0.0 && lscale[d] < engine::kInf)) return false;
      ls_prod *= lscale[d];
    }
  }
  const double c_all = sdgp * sdgp * spd_base * ls_prod;
  if (!(c_all >= 0.0 && c_all < engine::kInf)) return false;
  *sqrt_c_all_out = sqrt(c_all);
  *c_m_out = (cov_code == GP_COV_MATERN32) ? 3.0 :
             (cov_code == GP_COV_MATERN52) ? 5.0 : 1.0;
  *half_expo_out = (cov_code == GP_COV_MATERN32) ? -0.25 * (Dgp + 3.0) :
                   (cov_code == GP_COV_MATERN52) ? -0.25 * (Dgp + 5.0) :
                                                   -0.25 * (Dgp + 1.0);
  return true;
}

__host__ __device__ __forceinline__ void
hsgp_forward_elem_fast(int cov_code, int Dgp, int Dls,
                       const double* sl, const double* lscale,
                       double sqrt_c_all, double c_m, double half_expo, double z_m,
                       double* ss_out, double* rgp_out) {
  double qform = 0.0;
  if (Dls == 1) {
    const double ls2 = lscale[0] * lscale[0];
    double ds = 0.0;
    for (int d = 0; d < Dgp; ++d) ds += sl[d] * sl[d];
    qform = ls2 * ds;
  } else {
    for (int d = 0; d < Dgp; ++d) {
      const double t = lscale[d] * sl[d];
      qform += t * t;
    }
  }
  double ss;
  if (cov_code == GP_COV_EXP_QUAD) {
    ss = sqrt_c_all * exp(-0.25 * qform);
  } else {
    ss = sqrt_c_all * pow(c_m + qform, half_expo);
  }
  *ss_out = ss;
  *rgp_out = ss * z_m;
}

__host__ __device__ __forceinline__ void
hsgp_backward_elem_fast(int cov_code, int Dgp, int Dls,
                        double c_m, double expo,
                        double inv_sdgp, double inv_ls0,
                        const double* sl, const double* lscale,
                        double rgp_m, double g_rgp_m,
                        double* g_sdgp, double* g_lscale) {
  const double gr_r = g_rgp_m * rgp_m;
  *g_sdgp += gr_r * inv_sdgp;
  if (Dls == 1) {
    double ds = 0.0;
    for (int d = 0; d < Dgp; ++d) ds += sl[d] * sl[d];
    const double ls = lscale[0];
    double dlog_dls = (double)Dgp * inv_ls0;
    if (cov_code == GP_COV_EXP_QUAD) {
      dlog_dls -= ls * ds;
    } else {
      const double denom = c_m + ls * ls * ds;
      dlog_dls += expo * (2.0 * ls * ds) / denom;
    }
    g_lscale[0] += 0.5 * gr_r * dlog_dls;
  } else {
    double qform = 0.0;
    for (int d = 0; d < Dgp; ++d) {
      const double t = lscale[d] * sl[d];
      qform += t * t;
    }
    const double denom = c_m + qform;
    for (int d = 0; d < Dgp; ++d) {
      const double ls = lscale[d];
      const double s2 = sl[d] * sl[d];
      double dlog_dls = 1.0 / ls;
      if (cov_code == GP_COV_EXP_QUAD) {
        dlog_dls -= ls * s2;
      } else {
        dlog_dls += expo * (2.0 * ls * s2) / denom;
      }
      g_lscale[d] += 0.5 * gr_r * dlog_dls;
    }
  }
}

// Packed lower-triangular index (i >= j)
__host__ __device__ __forceinline__ int tri_idx(int i, int j) {
  return (i * (i + 1)) / 2 + j;
}

// Cholesky factor of K + jitter * I (exp_quad) in L_pack[M*(M+1)/2]. Returns false
// if the matrix is not positive definite.
__host__ __device__ __forceinline__ bool
exact_gp_chol_exp_quad(int M, int Dgp, int Dls, const double* Xgp, double sd2,
                       const double* lscale, double jitter, double* L_pack) {
  for (int i = 0; i < M; ++i) {
    const double* xi = Xgp + i * Dgp;
    for (int j = 0; j <= i; ++j) {
      double kij;
      if (i == j) {
        kij = sd2 + jitter;
      } else {
        const double* xj = Xgp + j * Dgp;
        double qf = 0.0;
        if (Dls == 1) {
          const double inv_l2 = 1.0 / (lscale[0] * lscale[0]);
          for (int d = 0; d < Dgp; ++d) {
            const double diff = xi[d] - xj[d];
            qf += diff * diff;
          }
          qf *= inv_l2;
        } else {
          for (int d = 0; d < Dgp; ++d) {
            const double diff = (xi[d] - xj[d]) / lscale[d];
            qf += diff * diff;
          }
        }
        kij = sd2 * exp(-0.5 * qf);
      }
      // Cholesky row i, col j
      double s = kij;
      const int row_i = (i * (i + 1)) / 2;
      const int row_j = (j * (j + 1)) / 2;
      for (int p = 0; p < j; ++p) s -= L_pack[row_i + p] * L_pack[row_j + p];
      if (i == j) {
        if (!(s > 0.0 && s < engine::kInf)) return false;
        L_pack[row_i + j] = sqrt(s);
      } else {
        L_pack[row_i + j] = s / L_pack[row_j + j];
      }
    }
  }
  return true;
}

// Jitter of an exact GP: the 1e-12 of the Stan code for sdgp <= 10. For a large sdgp
// that is less than the rounding error of sdgp^2; it rises to 1e-12 sdgp^2 at 100.
// L depends strongly on it, so brmscuda_gproot.cu (conversion of the draws) and
// .gp_jitter() in R (prediction) use the same rule.
__host__ __device__ __forceinline__ double exact_gp_jitter(double sd2) {
  const double r = 1e-4 * sd2 * sd2;
  const double m = r < sd2 ? r : sd2;
  return 1e-12 * (m > 1.0 ? m : 1.0);
}

// Exact small-N GP forward: Cholesky factor L and f[M] = L * zgp. The jitter grows if
// the matrix is not positive definite. Returns false if that fails too.
__host__ __device__ __forceinline__ bool
exact_gp_forward_exp_quad(int M, int Dgp, int Dls,
                          const double* Xgp, double sdgp, const double* lscale,
                          const double* zgp, double* L_pack, double* f_out) {
  if (!(sdgp > 0.0 && sdgp < engine::kInf)) return false;
  for (int d = 0; d < Dls; ++d) {
    if (!(lscale[d] > 0.0 && lscale[d] < engine::kInf)) return false;
  }
  const double sd2 = sdgp * sdgp;
  double jitter = exact_gp_jitter(sd2);
  while (!exact_gp_chol_exp_quad(M, Dgp, Dls, Xgp, sd2, lscale, jitter, L_pack)) {
    jitter *= 10.0;
    if (!(jitter < 1e-6 * (sd2 > 1.0 ? sd2 : 1.0))) return false;
  }
  // f = L * zgp
  for (int i = 0; i < M; ++i) {
    const int row_i = (i * (i + 1)) / 2;
    double acc = 0.0;
    for (int j = 0; j <= i; ++j) acc += L_pack[row_i + j] * zgp[j];
    f_out[i] = acc;
  }
  return true;
}

// Exact small-N GP backward: given L_pack (from forward) and g_f[M],
// computes constrained gradients g_zgp[M], *g_sdgp, g_lscale[Dls] using
// exact reverse-mode Cholesky differentiation (Murray 2016 / Giles 2008).
// B_pack must have M*(M+1)/2 doubles of scratch.
__host__ __device__ __forceinline__ void
exact_gp_backward_exp_quad(int M, int Dgp, int Dls,
                           const double* Xgp, double sdgp, const double* lscale,
                           const double* zgp, const double* L_pack,
                           const double* g_f, double* B_pack,
                           double* g_sdgp, double* g_lscale, double* g_zgp) {
  // 1. g_zgp += L^T * g_f, and initialize L_bar[i, j] = g_f[i] * zgp[j]
  for (int i = 0; i < M; ++i) {
    const int row_i = (i * (i + 1)) / 2;
    const double gfi = g_f[i];
    for (int j = 0; j <= i; ++j) {
      g_zgp[j] += L_pack[row_i + j] * gfi;
      B_pack[row_i + j] = gfi * zgp[j];
    }
  }
  // 2. Reverse-mode Cholesky in-place on B_pack -> K_bar (lower tri, i >= j)
  for (int i = M - 1; i >= 0; --i) {
    const int row_i = (i * (i + 1)) / 2;
    const double Lii = L_pack[row_i + i];
    const double s = B_pack[row_i + i] / (2.0 * Lii);
    B_pack[row_i + i] = s;
    for (int p = 0; p < i; ++p) {
      B_pack[row_i + p] -= 2.0 * s * L_pack[row_i + p];
    }
    for (int j = i - 1; j >= 0; --j) {
      const int row_j = (j * (j + 1)) / 2;
      const double Ljj = L_pack[row_j + j];
      const double Lij = L_pack[row_i + j];
      const double t = B_pack[row_i + j] / Ljj;
      B_pack[row_i + j] = t;
      B_pack[row_j + j] -= t * Lij;
      for (int p = 0; p < j; ++p) {
        B_pack[row_i + p] -= t * L_pack[row_j + p];
        B_pack[row_j + p] -= t * L_pack[row_i + p];
      }
    }
  }
  // 3. Chain rule from K_bar (stored in B_pack) to sdgp and lscale
  const double sd2 = sdgp * sdgp;
  const double two_sd = 2.0 * sdgp;
  for (int i = 0; i < M; ++i) {
    const int row_i = (i * (i + 1)) / 2;
    const double* xi = Xgp + i * Dgp;
    // Diagonal i == j: K[i,i] = sdgp^2 + jitter -> dK/dsdgp = 2*sdgp, dK/dlscale = 0
    *g_sdgp += B_pack[row_i + i] * two_sd;
    for (int j = 0; j < i; ++j) {
      const double kb = B_pack[row_i + j];
      const double* xj = Xgp + j * Dgp;
      double qf = 0.0;
      if (Dls == 1) {
        const double inv_l = 1.0 / lscale[0];
        const double inv_l2 = inv_l * inv_l;
        double d2 = 0.0;
        for (int d = 0; d < Dgp; ++d) {
          const double diff = xi[d] - xj[d];
          d2 += diff * diff;
        }
        qf = d2 * inv_l2;
        const double ex = exp(-0.5 * qf);
        *g_sdgp += kb * two_sd * ex;
        g_lscale[0] += kb * (sd2 * ex) * d2 * inv_l2 * inv_l;
      } else {
        for (int d = 0; d < Dgp; ++d) {
          const double diff = (xi[d] - xj[d]) / lscale[d];
          qf += diff * diff;
        }
        const double ex = exp(-0.5 * qf);
        const double kbase = sd2 * ex;
        *g_sdgp += kb * two_sd * ex;
        for (int d = 0; d < Dgp; ++d) {
          const double diff = xi[d] - xj[d];
          const double inv_l = 1.0 / lscale[d];
          g_lscale[d] += kb * kbase * (diff * diff) * inv_l * inv_l * inv_l;
        }
      }
    }
  }
}

}  // namespace gp
}  // namespace brmscuda

#endif  // BRMSCUDA_GP_HPP_
