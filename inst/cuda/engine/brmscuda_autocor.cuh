#pragma once
// ============================================================================
// brmscuda_autocor.cuh — AR / MA / ARMA residual autocorrelation (Item 36)
// Included ONLY by ar()/ma()/arma() models; non-autocor model_<hash>.cuh files
// stay byte-identical.
// ============================================================================

#include "brmscuda_engine.cuh"
#include "brmscuda_families.cuh"

namespace brmscuda {
namespace autocor {

// Advance the lagged residual ring buffer E[0..MAX_LAG-1] and its forward-mode
// Jacobian dE[0..MAX_LAG-1][0..D-1] for observation n -> n + 1 given J_lag[n].
// Matches brms 2.23.0 Stan code:
//   Err[n + 1, i] = (i <= J_lag[n]) ? err[n + 1 - i] : 0.0   (1-based i)
// In 0-based lag index l = i - 1:
//   l = 0 gets err[n], l = 1 gets old E[0] (= err[n-1]), ...,
//   and any l >= J_lag[n] is zeroed (panel group boundary reset).
template <int MAX_LAG, int D_DIM>
__host__ __device__ __forceinline__ void
advance_lag_buf(int j_lag, double err_n, const double* d_err_n,
                double E[MAX_LAG], double dE[MAX_LAG][D_DIM]) {
  for (int l = MAX_LAG - 1; l >= 1; --l) {
    if (l < j_lag) {
      E[l] = E[l - 1];
      for (int d = 0; d < D_DIM; ++d) dE[l][d] = dE[l - 1][d];
    } else {
      E[l] = 0.0;
      for (int d = 0; d < D_DIM; ++d) dE[l][d] = 0.0;
    }
  }
  if (j_lag >= 1) {
    E[0] = err_n;
    for (int d = 0; d < D_DIM; ++d) dE[0][d] = d_err_n[d];
  } else {
    E[0] = 0.0;
    for (int d = 0; d < D_DIM; ++d) dE[0][d] = 0.0;
  }
}

}  // namespace autocor
}  // namespace brmscuda
