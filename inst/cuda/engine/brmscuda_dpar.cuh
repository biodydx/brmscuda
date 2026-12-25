// ============================================================================
// brmscuda_dpar.cuh — Distributional parameter (dpar) inverse links (Item 19)
//
// Included ONLY by models with predicted distributional parameters (sigma ~,
// phi ~, shape ~, nu ~, alpha ~), so non-distributional generated code remains
// byte-identical.
// ============================================================================

#ifndef BRMSCUDA_DPAR_HPP_
#define BRMSCUDA_DPAR_HPP_

#include "brmscuda_engine.cuh"

namespace brmscuda {
namespace dpar {

enum : int {
  DPAR_LINK_IDENTITY = 0,
  DPAR_LINK_LOG      = 1,
  DPAR_LINK_LOGM1    = 2,  // expp1(eta) = exp(eta) + 1  (student nu)
  DPAR_LINK_LOGIT    = 3,
  DPAR_LINK_SOFTPLUS   = 4,
  DPAR_LINK_SQUAREPLUS = 5
};

// Inverse link for a distributional parameter: eta -> val, with derivative
// dval/deta written to *dval_deta. Guards overflow so *dval_deta is 0 when
// val is non-finite (preventing 0.0 * Inf = NaN in the chain rule when a
// likelihood rejects an out-of-domain parameter with ll = -kInf, dg = 0).
__host__ __device__ __forceinline__ double
dpar_inv_link(int link_code, double eta, double* dval_deta) {
  switch (link_code) {
    case DPAR_LINK_LOG: {
      const double v = exp(eta);
      if (dval_deta != nullptr) {
        *dval_deta = (v > 0.0 && v < engine::kInf) ? v : 0.0;
      }
      return v;
    }
    case DPAR_LINK_LOGM1: {
      const double e = exp(eta);
      const double v = e + 1.0;
      if (dval_deta != nullptr) {
        *dval_deta = (e >= 0.0 && e < engine::kInf) ? e : 0.0;
      }
      return v;
    }
    case DPAR_LINK_LOGIT: {
      const double v = engine::inv_logit(eta);
      if (dval_deta != nullptr) {
        *dval_deta = v * (1.0 - v);
      }
      return v;
    }
    case DPAR_LINK_SOFTPLUS: {
      if (dval_deta != nullptr) *dval_deta = engine::inv_logit(eta);
      return eta > 0.0 ? eta + log1p(exp(-eta)) : log1p(exp(eta));
    }
    case DPAR_LINK_SQUAREPLUS: {
      const double r = sqrt(eta * eta + 4.0);
      const double v = eta >= 0.0 ? 0.5 * (eta + r) : 2.0 / (r - eta);
      if (dval_deta != nullptr) *dval_deta = v / r;
      return v;
    }
    case DPAR_LINK_IDENTITY:
    default: {
      if (dval_deta != nullptr) *dval_deta = 1.0;
      return eta;
    }
  }
}

}  // namespace dpar
}  // namespace brmscuda

#endif  // BRMSCUDA_DPAR_HPP_
