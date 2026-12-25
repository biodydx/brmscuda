// ============================================================================
// brmscuda_engine.cuh — Shared engine math for the brmscuda general GPU backend
//
// One header set compiled for BOTH host (CPU reference tests, plain g++) and
// device (nvcc), per plan section 3.3: every function is __host__ __device__
// and mirrors the exact Stan Math implementations of CmdStan 2.38 / Stan Math
// (constants, stable branches, cutoffs) so that G2 parity against the cmdstanr
// oracle is achievable at 1e-8 (logp) / 1e-7 (grad) relative in fp64.
//
// Tier A0 scope here: families bernoulli(logit), binomial(logit),
// gaussian(identity), poisson(log); priors flat/normal/student_t/cauchy/
// double_exponential/exponential/gamma/uniform; scalar constraint transforms
// identity / lb / ub / lub / positive(log) with exact log-Jacobians; and the
// truncation normalising constants brms emits (stan_target_prior rule, see
// R/ir.R).
//
// IMPORTANT: where Stan's code has a numerically-irrelevant quirk (e.g. the
// bernoulli_logit partial for ntheta > 20), we mirror Stan exactly — the
// engine contract is "identical to Stan", and G2 compares against Stan.
// ============================================================================

#ifndef BRMSCUDA_ENGINE_HPP_
#define BRMSCUDA_ENGINE_HPP_

// ---- portability: plain C++ (host reference) vs nvcc -----------------------
#ifndef __CUDACC__
#define __host__
#define __device__
#define __forceinline__ inline
#include <cmath>
#include <limits>
#else
#include <cuda_runtime.h>
#include <cmath>
#include <limits>
#endif

// Thread indexing for generated models: the NUTS kernel and the eval kernel
// both run 128 threads per block on device; the CPU reference runs single
// threaded (NTHREADS = 1 makes every observation loop degenerate correctly).
#ifdef __CUDACC__
#define BRMSCUDA_M_TID ((int)threadIdx.x)
#define BRMSCUDA_M_NTHREADS ((int)blockDim.x)
#else
#define BRMSCUDA_M_TID 0
#define BRMSCUDA_M_NTHREADS 1
#endif

// The GPU build of the fast engine turns every `double` in these headers into
// `float` (see .brmscuda_fp32_text in R/linear.R). io_double stays double: it is
// the type of the host-side buffers. `real` is the working precision.
typedef double io_double;
typedef double real;

// An array of a model that does not fit into shared memory: in the chain's workspace
// instead (see .brmscuda_spill() in R/codegen.R).
#ifdef __CUDACC__
#define BRMSCUDA_SCRATCH(type, name, n, offset) type* name = reinterpret_cast<type*>(data.scratch + (offset))
#else
#define BRMSCUDA_SCRATCH(type, name, n, offset) type name[n]
#endif

namespace brmscuda {
namespace engine {

static constexpr double kInf = std::numeric_limits<double>::infinity();
static constexpr double kPi = 3.14159265358979323846;   // M_PI is not standard C++
// Stan Math constants (prim/fun/constants.hpp) used by the probit link.
static constexpr double kSqrtTwo = 1.41421356237309504880;
static constexpr double kInvSqrtTwo = 0.70710678118654752440;
static constexpr double kInvSqrtTwoPi = 0.39894228040143267794;  // 1/sqrt(2*pi)

// ---- prior distribution type codes (must match R/codegen.R) ----------------
enum : int {
  PRIOR_FLAT = 0,
  PRIOR_NORMAL = 1,
  PRIOR_STUDENT_T = 2,
  PRIOR_CAUCHY = 3,
  PRIOR_DOUBLE_EXPONENTIAL = 4,
  PRIOR_EXPONENTIAL = 5,
  PRIOR_GAMMA = 6,
  PRIOR_UNIFORM = 7,
  PRIOR_INV_GAMMA = 8,
  PRIOR_LOGNORMAL = 9,
  PRIOR_BETA = 10,
  PRIOR_LOGISTIC = 11
};

// ---- family type codes (must match R/codegen.R) ----------------------------
enum : int {
  FAMILY_BERNOULLI = 0,
  FAMILY_BINOMIAL = 1,
  FAMILY_GAUSSIAN = 2,
  FAMILY_POISSON = 3
};

// ---- constraint transform codes (must match R/codegen.R) --------------------
enum : int {
  TRANSFORM_IDENTITY = 0,
  TRANSFORM_LB = 1,      // lower-bounded only:  x = lb + exp(q),  logJ = q
  TRANSFORM_UB = 2,      // upper-bounded only:  x = ub - exp(q),  logJ = q
  TRANSFORM_LUB = 3,     // x = lb + (ub-lb)*inv_logit(q)
  TRANSFORM_LOG = 4      // positive:            x = exp(q),       logJ = q
};

// ============================================================================
// Stable primitives — exact ports of Stan Math (prim/fun/*.hpp)
// ============================================================================

// stan/math/prim/fun/log1p_exp.hpp
__host__ __device__ __forceinline__ double log1p_exp(double a) {
  if (a > 0.0) {
    return a + log1p(exp(-a));
  }
  return log1p(exp(a));
}

// stan/math/prim/fun/inv_logit.hpp (scalar)
__host__ __device__ __forceinline__ double inv_logit(double x) {
  if (x >= 0.0) {
    return 1.0 / (1.0 + exp(-x));
  }
  return exp(x) / (1.0 + exp(x));
}

// stan/math/prim/fun/log_inv_logit.hpp
__host__ __device__ __forceinline__ double log_inv_logit(double u) {
  if (u < 0.0) {
    return u - log1p_exp(u);
  }
  return -log1p_exp(-u);
}

// stan/math/prim/fun/log1m_inv_logit.hpp
__host__ __device__ __forceinline__ double log1m_inv_logit(double u) {
  if (u > 0.0) {
    return -u - log1p_exp(-u);
  }
  return -log1p_exp(u);
}

// Finite check for device code. Never call std::isfinite here: with MSVC it is
// a host-only function, nvcc only warns, and the GPU result is undefined.
__host__ __device__ __forceinline__ bool eng_isfinite(double x) {
  return x > -kInf && x < kInf;
}

// lgamma wrapper (CUDA math provides lgamma; host uses std)
__host__ __device__ __forceinline__ double eng_lgamma(double x) {
#ifdef __CUDACC__
  return lgamma(x);
#else
  return std::lgamma(x);
#endif
}

// digamma = d/dx lgamma(x). Stan delegates to boost::math::digamma; we port
// the standard forward recurrence (digamma(x) = digamma(x+1) - 1/x, lifting x
// to >= 6) plus the Bernoulli asymptotic series
//   log(x) - 1/(2x) - 1/(12x^2) + 1/(120x^4) - 1/(252x^6) + 1/(240x^8)
//            - 1/(132x^10) + ...
// (u = 1/x^2, Horner in u). Accurate to ~1e-14 over the positive arguments
// shape-family gradients produce; the recurrence keeps small x exact.
__host__ __device__ __forceinline__ double eng_digamma(double x) {
  double r = 0.0;
  while (x < 6.0) { r -= 1.0 / x; x += 1.0; }
  const double inv_x = 1.0 / x;
  const double u = inv_x * inv_x;
  double poly = -1.0 / 132.0;
  poly = 1.0 / 240.0 + u * poly;
  poly = -1.0 / 252.0 + u * poly;
  poly = 1.0 / 120.0 + u * poly;
  poly = -1.0 / 12.0 + u * poly;
  return r + log(x) - 0.5 * inv_x + u * poly;
}

// stan/math/prim/fun/binomial_coefficient_log.hpp (lchoose):
// Stan computes lgamma(N+1) - lgamma(y+1) - lgamma(N-y+1)
__host__ __device__ __forceinline__ double lchoose(double n, double y) {
  return eng_lgamma(n + 1.0) - eng_lgamma(y + 1.0) - eng_lgamma(n - y + 1.0);
}

// ============================================================================
// Family log-densities + derivatives w.r.t. the linear predictor.
// Exact ports of Stan Math prim/prob/*_lpmf.hpp (scalar paths).
// ============================================================================

// bernoulli_logit_lpmf(y | eta): Stan uses cutoff = 20.0 on ntheta = (2y-1)*eta
// and mirrors its partial-propagator branches exactly (including the >cutoff
// branch's `-exp_m_ntheta` sign, which Stan computes as-is).
__host__ __device__ __forceinline__ double
bernoulli_logit_lpdf(double y, double eta, double* deta) {
  const double signs = 2.0 * y - 1.0;
  const double ntheta = signs * eta;
  const double exp_m_ntheta = exp(-ntheta);
  const double cutoff = 20.0;
  double lp, d;
  if (ntheta > cutoff) {
    lp = -exp_m_ntheta;
    d = -exp_m_ntheta;
  } else if (ntheta < -cutoff) {
    lp = ntheta;
    d = signs;
  } else {
    lp = -log1p(exp_m_ntheta);
    d = signs * exp_m_ntheta / (exp_m_ntheta + 1.0);
  }
  if (deta != nullptr) *deta = d;
  return lp;
}

// binomial_logit_lpmf(y | N, eta): exact Stan form uses log_inv_logit /
// log1m_inv_logit plus the lchoose constant; partial = y - N*inv_logit(eta).
__host__ __device__ __forceinline__ double
binomial_logit_lpdf(double y, double n_trials, double eta, double* deta) {
  const double lila = log_inv_logit(eta);
  const double l1mila = log1m_inv_logit(eta);
  const double lp = y * lila + (n_trials - y) * l1mila
                    + lchoose(n_trials, y);
  if (deta != nullptr) *deta = y - n_trials * exp(lila);
  return lp;
}

// poisson_log_lpmf(y | eta): Stan's poisson_log_lpmf is
//   y*eta - exp(eta) - lgamma(y+1);  partial = y - exp(eta).
// (Stan's poisson_log_lpmf computes exactly this for scalar y.)
__host__ __device__ __forceinline__ double
poisson_log_lpdf(double y, double eta, double* deta) {
  const double mu = exp(eta);
  const double lp = y * eta - mu - eng_lgamma(y + 1.0);
  if (deta != nullptr) *deta = y - mu;
  return lp;
}

// normal_lpdf(y | mu, sigma): Stan's normal_lpdf scalar form is
//   -0.5*((y-mu)/sigma)^2 - log(sigma) - 0.5*log(2*pi)
// partials: w.r.t. mu: (y-mu)/sigma^2 ; w.r.t. sigma: (y-mu)^2/sigma^3 - 1/sigma
static constexpr double kLog2Pi = 1.8378770664093453;  // log(2*pi)
__host__ __device__ __forceinline__ double
normal_lpdf(double y, double mu, double sigma, double* dmu, double* dsigma) {
  if (!(sigma > 0.0 && sigma < kInf)) {
    if (dmu != nullptr) *dmu = 0.0;
    if (dsigma != nullptr) *dsigma = 0.0;
    return -kInf;
  }
  const double inv_sig = 1.0 / sigma;
  const double z = (y - mu) * inv_sig;
  const double lp = -0.5 * z * z - log(sigma) - 0.5 * kLog2Pi;
  if (dmu != nullptr) *dmu = z * inv_sig;
  if (dsigma != nullptr) *dsigma = (z * z - 1.0) * inv_sig;
  return lp;
}

// Fast normal_lpdf when sigma is constant across observations: inv_sig,
// inv_sig2 = inv_sig*inv_sig, and log_c = -log(sigma) - 0.5*kLog2Pi are
// hoisted once outside the observation loop (zero log() and zero / per obs).
__host__ __device__ __forceinline__ double
normal_lpdf_fast(double y, double mu, double inv_sig, double inv_sig2,
                 double log_c, double* dmu, double* dsigma) {
  const double diff = y - mu;
  const double z = diff * inv_sig;
  const double lp = -0.5 * z * z + log_c;
  if (dmu != nullptr) *dmu = diff * inv_sig2;
  if (dsigma != nullptr) *dsigma = (z * z - 1.0) * inv_sig;
  return lp;
}

// gamma_log_lpdf(y | eta, shape): gamma with the LOG link, fused — mirrors
// brms's `mu = exp(eta); target += gamma_lpdf(Y | shape, shape ./ mu)`, i.e.
// rate = shape*exp(-eta). gamma_lpdf(y|a,b) = a*log(b) - lgamma(a)
// + (a-1)*log(y) - b*y. Partials: d/deta = -shape + y*rate ;
// d/dshape = log(rate) + 1 - digamma(shape) + log(y) - y*exp(-eta).
__host__ __device__ __forceinline__ double
gamma_log_lpdf(double y, double eta, double shape, double* deta,
               double* dshape) {
  const double inv_mu = exp(-eta);
  const double rate = shape * inv_mu;
  if (!(shape > 0.0 && shape < kInf && rate > 0.0 && rate < kInf)) {
    if (deta != nullptr) *deta = 0.0;
    if (dshape != nullptr) *dshape = 0.0;
    return -kInf;
  }
  const double lp = shape * log(rate) - eng_lgamma(shape)
                    + (shape - 1.0) * log(y) - rate * y;
  if (deta != nullptr) *deta = -shape + y * rate;
  if (dshape != nullptr)
    *dshape = log(rate) + 1.0 - eng_digamma(shape) + log(y) - y * inv_mu;
  return lp;
}

// ============================================================================
// Inverse link functions (eta -> mu) for NON-canonical links, with the
// derivative d mu / d eta (P3.3, Phase 3). The likelihood is then composed as
// plain_lpdf(Y | mu) with the chain rule d ll / d eta = (d ll / d mu) *
// (d mu / d eta). Canonical links (logit/log/identity) keep their fused
// *_lpdf forms above — they mirror Stan's *_glm primitives, which are
// numerically distinct from the composed form (cutoff branches etc.).
// ============================================================================

// stan/math/prim/prob/normal_cdf.hpp Phi(eta) = Phi(eta | 0, 1) with Stan's
// exact branch structure (scaled_diff = eta / sqrt(2)). Derivative = standard
// normal pdf phi(eta); it underflows to 0 in the extreme branches, matching
// Stan's 0 partial there.
__host__ __device__ __forceinline__ double
link_probit(double eta, double* dmu_deta) {
  const double sd = eta * kInvSqrtTwo;   // scaled_diff = (eta - 0)/(1*sqrt2)
  double mu;
  if (sd < -37.5 * kInvSqrtTwo) {
    mu = 0.0;
  } else if (sd < -5.0 * kInvSqrtTwo) {
    mu = 0.5 * erfc(-sd);
  } else if (sd > 8.25 * kInvSqrtTwo) {
    mu = 1.0;
  } else {
    mu = 0.5 * (1.0 + erf(sd));
  }
  if (dmu_deta != nullptr)
    *dmu_deta = kInvSqrtTwoPi * exp(-0.5 * eta * eta);
  return mu;
}

// stan/math/prim/fun/inv_cloglog.hpp: mu = 1 - exp(-exp(eta)); the documented
// derivative is exp(eta - exp(eta)) (== exp(eta) * exp(-exp(eta))).
__host__ __device__ __forceinline__ double
link_cloglog(double eta, double* dmu_deta) {
  const double ee = exp(eta);
  const double mu = 1.0 - exp(-ee);
  if (dmu_deta != nullptr) *dmu_deta = exp(eta - ee);
  return mu;
}

// ============================================================================
// Plain (non-fused) family log-densities for the composed-link path (P3.3).
// Exact per-observation forms of Stan Math prim/prob/*_lpmf.hpp.
// ============================================================================

// bernoulli_lpmf(y | mu): Stan branches on y == 1 -> log(mu), else
// log1m(mu) = log1p(-mu); partials inv(mu) / inv(mu - 1).
__host__ __device__ __forceinline__ double
bernoulli_lpdf(double y, double mu, double* dmu) {
  const double lp = (y == 1.0) ? log(mu) : log1p(-mu);
  if (dmu != nullptr) *dmu = (y == 1.0) ? 1.0 / mu : 1.0 / (mu - 1.0);
  return lp;
}

// binomial_lpmf(y | n, mu): lchoose(n, y) + y*log(mu) + (n-y)*log1m(mu),
// with Stan's exact branch structure (prim/prob/binomial_lpmf.hpp): N == 0
// adds nothing; y == 0 -> N*log1m(mu); y == N -> y*log(mu). The branches matter
// when the link saturates (Phi(eta) == 1.0 exactly for eta > 8.25, == 0.0 for
// eta < -37.5): the naive form gives 0 * -Inf = NaN where Stan is finite.
// Partials follow the same branches (-N/(1-mu), y/mu, y/mu - (N-y)/(1-mu)).
__host__ __device__ __forceinline__ double
binomial_lpdf(double y, double n_trials, double mu, double* dmu) {
  double lp = lchoose(n_trials, y);
  double d = 0.0;
  if (n_trials != 0.0) {
    if (y == 0.0) {
      lp += n_trials * log1p(-mu);
      d = -n_trials / (1.0 - mu);
    } else if (y == n_trials) {
      lp += y * log(mu);
      d = y / mu;
    } else {
      lp += y * log(mu) + (n_trials - y) * log1p(-mu);
      d = y / mu - (n_trials - y) / (1.0 - mu);
    }
  }
  if (dmu != nullptr) *dmu = d;
  return lp;
}

// ============================================================================
// Prior log-densities + derivatives w.r.t. the (constrained) parameter.
// Exact ports of Stan Math prim/prob/*_lpdf.hpp (scalar paths).
// ============================================================================

__host__ __device__ __forceinline__ double
normal_lpdf(double x, double mu, double sigma, double* dx) {
  const double z = (x - mu) / sigma;
  const double lp = -0.5 * z * z - log(sigma) - 0.5 * kLog2Pi;
  if (dx != nullptr) *dx = -z / sigma;
  return lp;
}

__host__ __device__ __forceinline__ double
student_t_lpdf(double x, double nu, double mu, double sigma, double* dx) {
  const double x2 = (x - mu) * (x - mu);
  const double lp = eng_lgamma(0.5 * (nu + 1.0)) - eng_lgamma(0.5 * nu)
                    - 0.5 * log(nu * kPi) - log(sigma)
                    - 0.5 * (nu + 1.0) * log1p(x2 / (nu * sigma * sigma));
  if (dx != nullptr) *dx = -0.5 * (nu + 1.0) * (2.0 * (x - mu) / (nu * sigma * sigma))
                            / (1.0 + x2 / (nu * sigma * sigma));
  return lp;
}

__host__ __device__ __forceinline__ double
cauchy_lpdf(double x, double mu, double gamma, double* dx) {
  const double y = (x - mu) / gamma;
  const double lp = -log(gamma) - log1p(y * y) - log(kPi);
  if (dx != nullptr) *dx = -2.0 * y / (gamma * (1.0 + y * y));
  return lp;
}

__host__ __device__ __forceinline__ double
double_exponential_lpdf(double x, double mu, double b, double* dx) {
  const double lp = -log(2.0 * b) - fabs(x - mu) / b;
  if (dx != nullptr) *dx = (x < mu) ? (1.0 / b) : (-1.0 / b);
  return lp;
}

__host__ __device__ __forceinline__ double
exponential_lpdf(double x, double lambda, double* dx) {
  const double lp = log(lambda) - lambda * x;
  if (dx != nullptr) *dx = -lambda;
  return lp;
}

__host__ __device__ __forceinline__ double
gamma_lpdf(double x, double alpha, double beta, double* dx) {
  const double lp = alpha * log(beta) - eng_lgamma(alpha)
                    + (alpha - 1.0) * log(x) - beta * x;
  if (dx != nullptr) *dx = (alpha - 1.0) / x - beta;
  return lp;
}

// inv_gamma_lpdf(x | alpha, beta): Stan prim/prob/inv_gamma_lpdf.hpp
//   alpha * log(beta) - lgamma(alpha) - (alpha + 1) * log(x) - beta / x
__host__ __device__ __forceinline__ double
inv_gamma_lpdf(double x, double alpha, double beta, double* dx) {
  const double inv_x = 1.0 / x;
  const double lp = alpha * log(beta) - eng_lgamma(alpha)
                    - (alpha + 1.0) * log(x) - beta * inv_x;
  if (dx != nullptr) *dx = -(alpha + 1.0) * inv_x + beta * inv_x * inv_x;
  return lp;
}

// lognormal_lpdf(x | mu, sigma): Stan prim/prob/lognormal_lpdf.hpp
__host__ __device__ __forceinline__ double
lognormal_prior_lpdf(double x, double mu, double sigma, double* dx) {
  if (!(x > 0.0)) {
    if (dx != nullptr) *dx = 0.0;
    return -kInf;
  }
  const double log_x = log(x);
  const double z = (log_x - mu) / sigma;
  const double lp = -0.5 * z * z - log(sigma) - 0.5 * kLog2Pi - log_x;
  if (dx != nullptr) *dx = -(z / sigma + 1.0) / x;
  return lp;
}

// beta_lpdf(x | alpha, beta): Stan prim/prob/beta_lpdf.hpp
__host__ __device__ __forceinline__ double
beta_prior_lpdf(double x, double a, double b, double* dx) {
  if (!(x > 0.0 && x < 1.0)) {
    if (dx != nullptr) *dx = 0.0;
    return -kInf;
  }
  const double lp = eng_lgamma(a + b) - eng_lgamma(a) - eng_lgamma(b)
                    + (a - 1.0) * log(x) + (b - 1.0) * log1p(-x);
  if (dx != nullptr) *dx = (a - 1.0) / x - (b - 1.0) / (1.0 - x);
  return lp;
}

// logistic_lpdf(x | mu, sigma): Stan prim/prob/logistic_lpdf.hpp
//   lp = -|z| - log(sigma) - 2*log1p_exp(-|z|), z = (x - mu) / sigma
//   dx = (inv_logit(-z) - inv_logit(z)) / sigma
__host__ __device__ __forceinline__ double
logistic_prior_lpdf(double x, double mu, double sigma, double* dx) {
  const double z = (x - mu) / sigma;
  const double az = fabs(z);
  const double lp = -az - log(sigma) - 2.0 * log1p_exp(-az);
  if (dx != nullptr) *dx = (inv_logit(-z) - inv_logit(z)) / sigma;
  return lp;
}

// uniform_lpdf(x | a, b): 0-density is -log(b-a) inside, -inf outside
__host__ __device__ __forceinline__ double
uniform_lpdf(double x, double a, double b, double* dx) {
  if (dx != nullptr) *dx = 0.0;
  if (x < a || x > b) return -kInf;
  return -log(b - a);
}

// flat prior: 0 density, 0 gradient
__host__ __device__ __forceinline__ double
flat_lpdf(double /*x*/, double* dx) {
  if (dx != nullptr) *dx = 0.0;
  return 0.0;
}

// Constant-stripped prior log-density + exact gradient: all pure hyperparameter
// normalizing terms (lgamma, log(sigma), log(rate), log(nu*pi), etc.) are
// folded into compile-time TRUNC/const literals in R/codegen.R, eliminating
// lgamma() and log() calls from the inner leapfrog loop while preserving exact
// Stan fp64 log-density parity to ~1e-15.
__host__ __device__ __forceinline__ double
prior_lpdf_noconst(int type, double x, const double args[4], double* dx) {
  switch (type) {
    case PRIOR_NORMAL: {
      const double inv_s = 1.0 / args[1];
      const double z = (x - args[0]) * inv_s;
      if (dx != nullptr) *dx = -z * inv_s;
      return -0.5 * z * z;
    }
    case PRIOR_STUDENT_T: {
      const double nu = args[0], mu = args[1], sig = args[2];
      const double d = x - mu;
      const double inv_ns2 = 1.0 / (nu * sig * sig);
      const double t = d * d * inv_ns2;
      if (dx != nullptr) *dx = -(nu + 1.0) * d * inv_ns2 / (1.0 + t);
      return -0.5 * (nu + 1.0) * log1p(t);
    }
    case PRIOR_CAUCHY: {
      const double inv_g = 1.0 / args[1];
      const double y = (x - args[0]) * inv_g;
      if (dx != nullptr) *dx = -2.0 * y * inv_g / (1.0 + y * y);
      return -log1p(y * y);
    }
    case PRIOR_DOUBLE_EXPONENTIAL: {
      const double inv_b = 1.0 / args[1];
      if (dx != nullptr) *dx = (x < args[0]) ? inv_b : -inv_b;
      return -fabs(x - args[0]) * inv_b;
    }
    case PRIOR_EXPONENTIAL: {
      if (dx != nullptr) *dx = -args[0];
      return -args[0] * x;
    }
    case PRIOR_GAMMA: {
      if (dx != nullptr) *dx = (args[0] - 1.0) / x - args[1];
      return (args[0] - 1.0) * log(x) - args[1] * x;
    }
    case PRIOR_UNIFORM:
      return uniform_lpdf(x, args[0], args[1], dx);
    case PRIOR_INV_GAMMA: {
      const double inv_x = 1.0 / x;
      if (dx != nullptr) *dx = -(args[0] + 1.0) * inv_x + args[1] * inv_x * inv_x;
      return -(args[0] + 1.0) * log(x) - args[1] * inv_x;
    }
    case PRIOR_LOGNORMAL: {
      if (!(x > 0.0)) {
        if (dx != nullptr) *dx = 0.0;
        return -kInf;
      }
      const double lx = log(x);
      const double inv_s = 1.0 / args[1];
      const double z = (lx - args[0]) * inv_s;
      if (dx != nullptr) *dx = -(z * inv_s + 1.0) / x;
      return -0.5 * z * z - lx;
    }
    case PRIOR_BETA: {
      if (!(x > 0.0 && x < 1.0)) {
        if (dx != nullptr) *dx = 0.0;
        return -kInf;
      }
      if (dx != nullptr) *dx = (args[0] - 1.0) / x - (args[1] - 1.0) / (1.0 - x);
      return (args[0] - 1.0) * log(x) + (args[1] - 1.0) * log1p(-x);
    }
    case PRIOR_LOGISTIC: {
      const double inv_s = 1.0 / args[1];
      const double z = (x - args[0]) * inv_s;
      const double az = fabs(z);
      if (dx != nullptr) *dx = (inv_logit(-z) - inv_logit(z)) * inv_s;
      return -az - 2.0 * log1p_exp(-az);
    }
    case PRIOR_FLAT:
    default:
      return flat_lpdf(x, dx);
  }
}

// ---- dispatch: prior lpdf by type code -------------------------------------
// args[4]: NORMAL (mu, sigma); STUDENT_T (nu, mu, sigma); CAUCHY (mu, gamma);
// DOUBLE_EXPONENTIAL (mu, b); EXPONENTIAL (lambda); GAMMA (alpha, beta);
// UNIFORM (a, b).
__host__ __device__ __forceinline__ double
prior_lpdf(int type, double x, const double* args, double* dx) {
  switch (type) {
    case PRIOR_NORMAL:              return normal_lpdf(x, args[0], args[1], dx);
    case PRIOR_STUDENT_T:           return student_t_lpdf(x, args[0], args[1], args[2], dx);
    case PRIOR_CAUCHY:              return cauchy_lpdf(x, args[0], args[1], dx);
    case PRIOR_DOUBLE_EXPONENTIAL:  return double_exponential_lpdf(x, args[0], args[1], dx);
    case PRIOR_EXPONENTIAL:         return exponential_lpdf(x, args[0], dx);
    case PRIOR_GAMMA:               return gamma_lpdf(x, args[0], args[1], dx);
    case PRIOR_UNIFORM:             return uniform_lpdf(x, args[0], args[1], dx);
    case PRIOR_INV_GAMMA:           return inv_gamma_lpdf(x, args[0], args[1], dx);
    case PRIOR_LOGNORMAL:           return lognormal_prior_lpdf(x, args[0], args[1], dx);
    case PRIOR_BETA:                return beta_prior_lpdf(x, args[0], args[1], dx);
    case PRIOR_LOGISTIC:            return logistic_prior_lpdf(x, args[0], args[1], dx);
    case PRIOR_FLAT:                return flat_lpdf(x, dx);
    default:                        return -kInf;  // unreachable (codegen validates)
  }
}

// ============================================================================
// Truncation normalising constants (brms stan_target_prior rule):
//   lb only:   - ncoef * lccdf(lb | args)
//   ub only:   - ncoef * lcdf(ub | args)
//   both:      - ncoef * log_diff_exp(lcdf(ub), lcdf(lb))
// Emitted only when the parameter bound is STRICTLY inside the prior support
// (brms: trunc_lb = par_bound$lb > prior_bound$lb, or character bound).
//
// DESIGN DECISION (Phase 2): these constants are SCALARS baked into the
// generated .cu by R/codegen.R, computed with R's p*() functions
// (pnorm/pt/pcauchy/pexp/pgamma with log = TRUE), which agree with Stan's
// C++ lccdf/lcdf implementations to ~1e-15 — far inside the G2 1e-8 gate.
// This avoids porting the regularised incomplete beta (Stan's inc_beta.hpp)
// to device code in Phase 2; the port is only required for the cens/trunc
// tiers (plan section 3.3 defers it there too). The engine therefore needs
// only the densities above at runtime.
// ============================================================================

// log_diff_exp (Stan: prim/fun/log_diff_exp.hpp) — kept for later tiers.
__host__ __device__ __forceinline__ double log_diff_exp(double a, double b) {
  if (a < b) {
    const double diff = b - a;
    return b + log1p(-exp(-diff));
  }
  const double diff = a - b;
  return a + log1p(-exp(-diff));
}

// ============================================================================
// Scalar constraint transforms (exact Stan Math prim/constraint/*_constrain.hpp)
// ============================================================================

// Constrained value from unconstrained q. Returns the constrained value,
// accumulates the log-Jacobian into *lp_jac, dx/dq into *dx_dq, and the
// log-Jacobian's OWN derivative d(logJ)/dq into *dlogj_dq. The gradient of
// the full unconstrained log-density needs BOTH chain-rule terms:
//   dlogp/dq = dlogp/dx * dx/dq + d(logJ)/dq.
//
// Stan's exact log-Jacobians (prim/constraint/lub_constrain.hpp etc.):
//   lb :  x = lb + exp(q);          logJ = q;            dx/dq = exp(q);  dlogJ/dq = 1
//   ub :  x = ub - exp(q);          logJ = q;            dx/dq = -exp(q); dlogJ/dq = 1
//   lub:  x = lb + (ub-lb)*ilg(q);  logJ = log(ub-lb) - |q| - 2*log1p_exp(-|q|);
//          dx/dq = (ub-lb)*ilg(q)*(1-ilg(q))
//          dlogJ/dq = inv_logit(-q) - inv_logit(q) = 1 - 2*ilg(q) = -tanh(q/2)
//   log: x = exp(q);                logJ = q;            dx/dq = exp(q);  dlogJ/dq = 1
//   id :  x = q;                    logJ = 0;            dx/dq = 1;       dlogJ/dq = 0
__host__ __device__ __forceinline__ double
constrain_scalar(int transform, double q, double lb, double ub,
                 double* lp_jac, double* dx_dq, double* dlogj_dq) {
  double x, lj, dx, dlj;
  switch (transform) {
    case TRANSFORM_LB:
      x = lb + exp(q);
      lj = q;
      dx = exp(q);
      dlj = 1.0;
      break;
    case TRANSFORM_UB:
      x = ub - exp(q);
      lj = q;
      dx = -exp(q);
      dlj = 1.0;
      break;
    case TRANSFORM_LUB: {
      const double diff = ub - lb;
      const double ilog = inv_logit(q);
      x = diff * ilog + lb;
      lj = log(diff) + (-fabs(q) - 2.0 * log1p_exp(-fabs(q)));
      dx = diff * ilog * (1.0 - ilog);
      dlj = inv_logit(-q) - ilog;  // = 1 - 2*ilg(q); continuous at q = 0
      break;
    }
    case TRANSFORM_LOG:
      x = exp(q);
      lj = q;
      dx = exp(q);
      dlj = 1.0;
      break;
    case TRANSFORM_IDENTITY:
    default:
      x = q;
      lj = 0.0;
      dx = 1.0;
      dlj = 0.0;
      break;
  }
  if (lp_jac != nullptr) *lp_jac += lj;
  if (dx_dq != nullptr) *dx_dq = dx;
  if (dlogj_dq != nullptr) *dlogj_dq = dlj;
  return x;
}

// Inverse (constrained -> unconstrained), for the R-side converter.
__host__ __device__ __forceinline__ double
unconstrain_scalar(int transform, double x, double lb, double ub) {
  switch (transform) {
    case TRANSFORM_LB:  return log(x - lb);
    case TRANSFORM_UB:  return log(ub - x);
    case TRANSFORM_LUB: {
      const double p = (x - lb) / (ub - lb);
      return log(p / (1.0 - p));
    }
    case TRANSFORM_LOG: return log(x);
    default:            return x;
  }
}

// ============================================================================
// Block reductions — used by generated models to sum per-observation
// contributions across the 128-thread block. Device: real warp/block reduce
// (same construction as the legacy kernel and brmscuda_nuts.cuh). Host
// (CPU reference): single-threaded, so the reduction is the identity.
// ============================================================================

#ifdef __CUDACC__

// Threads per chain: 128, or 32 for small models (set by the generated code).
#ifndef BRMSCUDA_NUTS_BLOCK_THREADS
#define BRMSCUDA_NUTS_BLOCK_THREADS 128
#endif
// Lanes that run in lockstep: 32 on NVIDIA, 64 on AMD (hip/shim.h). Blocks are
// either one warp or 128 threads.
#ifndef BRMSCUDA_WARP
#define BRMSCUDA_WARP 32
#endif

// Sum over one warp, on every lane.
template <typename T>
__device__ __forceinline__ T warp_sum_all(T v) {
  for (int o = BRMSCUDA_WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ double warp_reduce_sum(double v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ double block_reduce_sum(double v, double* s_warp) {
#if BRMSCUDA_NUTS_BLOCK_THREADS == BRMSCUDA_WARP
  v = warp_sum_all(v);
  __syncwarp();
  return v;
#endif
  int lane = threadIdx.x & 31;
  int wid  = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) s_warp[wid] = v;
  __syncthreads();
  double res = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
  __syncthreads();
  return res;
}

__device__ __forceinline__ void block_reduce_2(
    double v0, double v1, double* s_buf, double& out0, double& out1) {
#if BRMSCUDA_NUTS_BLOCK_THREADS == BRMSCUDA_WARP
  out0 = warp_sum_all(v0); out1 = warp_sum_all(v1);
  __syncwarp();
  return;
#endif
  int lane = threadIdx.x & 31;
  int wid  = threadIdx.x >> 5;
  v0 = warp_reduce_sum(v0);
  v1 = warp_reduce_sum(v1);
  if (lane == 0) {
    s_buf[wid]     = v0;
    s_buf[4 + wid] = v1;
  }
  __syncthreads();
  out0 = (s_buf[0] + s_buf[1]) + (s_buf[2] + s_buf[3]);
  out1 = (s_buf[4] + s_buf[5]) + (s_buf[6] + s_buf[7]);
  __syncthreads();
}

__device__ __forceinline__ void block_reduce_4(
    double v0, double v1, double v2, double v3, double* s_buf,
    double& out0, double& out1, double& out2, double& out3) {
#if BRMSCUDA_NUTS_BLOCK_THREADS == BRMSCUDA_WARP
  out0 = warp_sum_all(v0); out1 = warp_sum_all(v1);
  out2 = warp_sum_all(v2); out3 = warp_sum_all(v3);
  __syncwarp();
  return;
#endif
  int lane = threadIdx.x & 31;
  int wid  = threadIdx.x >> 5;
  v0 = warp_reduce_sum(v0);
  v1 = warp_reduce_sum(v1);
  v2 = warp_reduce_sum(v2);
  v3 = warp_reduce_sum(v3);
  if (lane == 0) {
    s_buf[wid]      = v0;
    s_buf[4 + wid]  = v1;
    s_buf[8 + wid]  = v2;
    s_buf[12 + wid] = v3;
  }
  __syncthreads();
  out0 = (s_buf[0]  + s_buf[1])  + (s_buf[2]  + s_buf[3]);
  out1 = (s_buf[4]  + s_buf[5])  + (s_buf[6]  + s_buf[7]);
  out2 = (s_buf[8]  + s_buf[9])  + (s_buf[10] + s_buf[11]);
  out3 = (s_buf[12] + s_buf[13]) + (s_buf[14] + s_buf[15]);
  __syncthreads();
}

#else  // host reference

__host__ inline double block_reduce_sum(double v, double* /*s_warp*/) {
  return v;
}

__host__ inline void block_reduce_2(
    double v0, double v1, double* /*s_buf*/, double& out0, double& out1) {
  out0 = v0; out1 = v1;
}

__host__ inline void block_reduce_4(
    double v0, double v1, double v2, double v3, double* /*s_buf*/,
    double& out0, double& out1, double& out2, double& out3) {
  out0 = v0; out1 = v1; out2 = v2; out3 = v3;
}

#endif

// ============================================================================
// Engine data (runtime, per dataset) — model-agnostic container.
// Xc_row is N x KC row-major (centered fixed-effect design; equals X when
// there is no intercept) — used by the backward GEMV. Xc_col is the same
// matrix column-major (KC x N) — used by the forward GEMV for coalesced
// loads. Y is N. trials is N (binomial) or nullptr.
// The RE block (P3.7 random effects) is OPTIONAL: the J_t/Z_t pointers are
// nullptr and the N_t/M_t ints are 0 when the model has no group-level terms
// — models without RE must never read them. Up to two terms (item 3:
// (1|g1)+(1|g2) and nested (1|g1/g2) — brms expands the nested form to two
// terms; item 4: (1+x||g), one term with M_t == 2 diagonal coefficients).
// J_t is the 1-based grouping indicator per observation (brms standata J_t).
// Z_t is the FLAT group-level design: the M_t design columns concatenated
// column-major, length M_t * N (column m occupies [m*N, (m+1)*N); the
// intercept column is all 1). N_t is the number of grouping levels; M_t the
// number of coefficients per level. Term 2 fields are nullptr/0 when the
// model has a single RE term.
// ============================================================================
struct EngineData {
  int N;
  int KC;
  const double* Xc_row;  // [N * KC] row-major
  const double* Xc_col;  // [KC * N] column-major
  const double* Y;       // [N]
  const int* trials;     // [N] or nullptr
  const int* J_1;        // [N] 1-based grouping indicator, or nullptr (no RE)
  const double* Z_1;     // [M_1 * N] flat design (column m at m*N), or nullptr
  int N_1;               // number of grouping levels (0 when no RE)
  int M_1;               // coefficients per group level (0 when no RE)
  const int* Jby_1;      // [N_1] 1-based by-level indicator per group level,
                         //        or nullptr (term has no by factor)
  const int* J_2;        // [N] term-2 grouping indicator, or nullptr (T < 2)
  const double* Z_2;     // [M_2 * N] flat term-2 design, or nullptr (T < 2)
  int N_2;               // term-2 grouping levels (0 when T < 2)
  int M_2;               // term-2 coefficients per level (0 when T < 2)
  const int* Jby_2;      // [N_2] term-2 by-level indicator, or nullptr
  const double* offsets; // [N] linear-predictor offset, or nullptr (item 11)
  const double* weights; // [N] observation likelihood weights, or nullptr (item 11)
  // General extra data pools (IR v4, item 19+): per-observation row-major
  // matrices (obs_d [N * n_obs_d_cols], obs_i [N * n_obs_i_cols]) and
  // fixed-per-dataset buffers (aux_d [n_aux_d], aux_i [n_aux_i]).
  const double* obs_d;
  int n_obs_d_cols;
  const int* obs_i;
  int n_obs_i_cols;
  const double* aux_d;
  int n_aux_d;
  const int* aux_i;
  int n_aux_i;
  double* scratch;       // [BRMSCUDA_MODEL_SCRATCH] of this chain
};

}  // namespace engine
}  // namespace brmscuda

#endif  // BRMSCUDA_ENGINE_HPP_