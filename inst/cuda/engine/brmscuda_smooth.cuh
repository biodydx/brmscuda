// ============================================================================
// brmscuda_smooth.cuh — Spline smooth (s() / t2()) helpers (Item 20)
//
// Included ONLY by models with smooth terms, keeping non-smooth generated
// model_<hash>.cuh files byte-identical.
// ============================================================================

#ifndef BRMSCUDA_SMOOTH_HPP_
#define BRMSCUDA_SMOOTH_HPP_

#include "brmscuda_engine.cuh"

namespace brmscuda {
namespace smooth {

// Standard normal log-density + derivative for standardized spline coefficients
// zs_i_j (placed in Stan's model block: target += std_normal_lpdf(zs_i_j)).
__host__ __device__ __forceinline__ double
std_normal_lpdf1(double z, double* dz) {
  static constexpr double kHalfLog2Pi = 0.91893853320467274178;
  if (dz != nullptr) *dz = -z;
  return -0.5 * z * z - kHalfLog2Pi;
}

}  // namespace smooth
}  // namespace brmscuda

#endif  // BRMSCUDA_SMOOTH_HPP_
