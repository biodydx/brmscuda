// ============================================================================
// brmscuda_nuts.cuh — Generic-D dynamic multinomial NUTS driver for the
// brmscuda general GPU backend (plan section 3.5).
//
// One cooperative CUDA thread-block (128 threads) per Markov chain. The model
// is a type `Model` providing
//
//   static double logp_grad(const brmscuda::engine::EngineData& data,
//                           const double* q, double* grad, double* s_red);
//
// returning the FULL unconstrained log-density (including constraint-transform
// log-Jacobians) and the gradient w.r.t. the unconstrained vector q.
//
// Faithful port of the legacy `composable_nuts_kernel` (brmscuda.cu) with:
//   - arbitrary D (workspace sized at runtime by R),
//   - full per-draw output: unconstrained q, lp__, divergent__, stepsize__,
//     treedepth__, n_leapfrog__, energy__, accept_stat__  (nuts_params),
//   - Stan-default adaptation: init_buffer 75 / term_buffer 50 / window 25
//     doubling, dual averaging (gamma 0.05, t0 10, kappa 0.75), nominal step
//     size 1.0, no step-size jitter,
//   - initialisation: q ~ centre + scale * U(-2, 2) on the unconstrained scale. For
//     standardized data this is Stan's U(-2, 2), see R/start.R. Up to 100 random
//     re-initialisations on failure (per-chain flag reported).
//
// CUDA-only (included from generated .cu files); the CPU reference path uses
// only brmscuda_engine.cuh.
// ============================================================================

#ifndef BRMSCUDA_NUTS_CUH_
#define BRMSCUDA_NUTS_CUH_

#include <cuda_runtime.h>
#include <stdint.h>
#include "brmscuda_engine.cuh"

namespace brmscuda {
namespace nuts {

// warp_reduce_sum / block_reduce_sum live in brmscuda_engine.cuh (shared with
// the generated models and the host CPU reference); make them visible here.
using namespace engine;

#define BRMSCUDA_NUTS_WARP_SIZE 32
#define BRMSCUDA_NUTS_NUM_WARPS (BRMSCUDA_NUTS_BLOCK_THREADS / BRMSCUDA_NUTS_WARP_SIZE)
#define BRMSCUDA_NUTS_MAX_DEPTH_CAP 15

static constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
static constexpr double kSqrt2 = 1.41421356237309504880;

// ---- RNG (xoshiro256**, same construction as the legacy kernel) ------------
struct ChainRNG {
  uint64_t s[4];

  __device__ void seed(uint64_t base_seed, uint64_t stream_id) {
    uint64_t z = base_seed ^ (stream_id * 0x9E3779B97F4A7C15ULL);
    for (int i = 0; i < 4; ++i) {
      z += 0x9E3779B97F4A7C15ULL;
      uint64_t x = z;
      x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
      x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
      s[i] = x ^ (x >> 31);
    }
  }

  __device__ uint64_t next_u64() {
    const uint64_t res = ((s[1] * 5ULL) << 7 | ((s[1] * 5ULL) >> 57)) * 9ULL;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t;
    s[3] = (s[3] << 45) | (s[3] >> 19);
    return res;
  }

  __device__ double uniform() {
    return ((next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
  }

  // In (0, 1): never rounds up to 1, so a probability of 1 always accepts.
  __device__ float uniformf() {
    return ((float)(next_u64() >> 41) + 0.5f) * (1.0f / 8388608.0f);
  }
};

// Stateless hash-based uniforms/normals (legacy construction; reproducible
// across runs at fixed seeds). Box-Muller for normals — momenta MUST be exact
// normals for Hamiltonian detailed balance.
__device__ __forceinline__ uint64_t stateless_hash(uint64_t base_seed,
                                                   uint32_t iter, uint32_t idx,
                                                   uint64_t salt) {
  uint64_t z = base_seed + salt
             + ((uint64_t)iter * 0xD1B54A32D192ED03ULL)
             + ((uint64_t)idx * 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

__device__ __forceinline__ double stateless_uniform(uint64_t base_seed,
                                                    uint32_t iter, uint32_t idx) {
  uint64_t z = stateless_hash(base_seed, iter, idx, 0ULL);
  return ((z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ double stateless_normal(uint64_t base_seed,
                                                   uint32_t iter, uint32_t idx) {
  uint64_t z1 = stateless_hash(base_seed, iter, idx, 0ULL);
  // The second salt must differ from the idx multiplier in stateless_hash():
  // with equal constants u2(idx) == u1(idx + 1), which makes neighbouring
  // momentum coordinates dependent and biases the sampler.
  uint64_t z2 = stateless_hash(base_seed, iter, idx, 0xA0761D6478BD642FULL);
  double u1 = ((z1 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
  double u2 = ((z2 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
  return sqrt(-2.0 * log(u1)) * cospi(2.0 * u2);
}

// Trajectory bookkeeping (multinomial weights, acceptance statistic, U-turn
// checks) runs in single precision: it only needs the energy error H - H0,
// which is formed in double precision, and double precision transcendentals on
// every thread would cost more than small models themselves.
static constexpr float kLogZero = -1e30f;
__device__ __forceinline__ float log_sum_exp_f(float a, float b) {
  if (a <= kLogZero) return b;
  if (b <= kLogZero) return a;
  return fmaxf(a, b) + log1pf(expf(-fabsf(a - b)));
}
__device__ __forceinline__ void block_reduce_2f(float v0, float v1, double* s_buf,
                                                float& out0, float& out1) {
  for (int o = BRMSCUDA_NUTS_BLOCK_THREADS == BRMSCUDA_WARP ? BRMSCUDA_WARP / 2 : 16; o > 0; o >>= 1) {
    v0 += __shfl_xor_sync(0xffffffffu, v0, o);
    v1 += __shfl_xor_sync(0xffffffffu, v1, o);
  }
#if BRMSCUDA_NUTS_BLOCK_THREADS == BRMSCUDA_WARP
  out0 = v0; out1 = v1;
  __syncwarp();
  return;
#endif
  float* s = reinterpret_cast<float*>(s_buf);
  const int wid = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) { s[wid] = v0; s[4 + wid] = v1; }
  __syncthreads();
  out0 = (s[0] + s[1]) + (s[2] + s[3]);
  out1 = (s[4] + s[5]) + (s[6] + s[7]);
  __syncthreads();
}

// ---- Warp & block reductions -------------------------------------------------
// warp_reduce_sum / block_reduce_sum / block_reduce_2 / block_reduce_4 live in
// brmscuda_engine.cuh (imported via `using namespace engine;`).

// ---- Workspace layout (per chain; D-strided buffers) ------------------------
enum NutsWsSlot {
  NS_Q0 = 0, NS_G0,
  NS_Q_MINUS, NS_P_MINUS, NS_G_MINUS,
  NS_Q_PLUS,  NS_P_PLUS,  NS_G_PLUS,
  NS_Q_PROP,  NS_G_PROP,
  NS_Q_SUB,   NS_G_SUB,   NS_P_SUB,
  NS_Q_CUR,   NS_P_CUR,   NS_G_CUR,
  NS_P_SUM,   NS_M_INV,   NS_W_MEAN, NS_W_M2,
  NS_STACK_PFIRST,
  NS_STACK_RHO = NS_STACK_PFIRST + BRMSCUDA_NUTS_MAX_DEPTH_CAP,
  NS_STACK_PLAST = NS_STACK_RHO + BRMSCUDA_NUTS_MAX_DEPTH_CAP
};
#define BRMSCUDA_NUTS_TOTAL_WS_SLOTS (NS_STACK_PLAST + BRMSCUDA_NUTS_MAX_DEPTH_CAP)

// Values per chain for arrays of the model, defined by the generated source.
#ifndef BRMSCUDA_MODEL_SCRATCH
#define BRMSCUDA_MODEL_SCRATCH 0
#endif

// Workspace of one chain: the slots, the dense metric, the model's scratch arrays.
__host__ __device__ constexpr size_t nuts_scratch_offset(int D, bool dense) {
  return (size_t)BRMSCUDA_NUTS_TOTAL_WS_SLOTS * (size_t)D + (dense ? 3ULL * (size_t)D * (size_t)D : 0ULL);
}
__host__ __device__ constexpr size_t nuts_chain_stride(int D, bool dense) {
  return nuts_scratch_offset(D, dense) + (size_t)BRMSCUDA_MODEL_SCRATCH;
}

// Workspace bytes for n_chains chains of dimension D. Lives in this
// namespace so the NutsWsSlot enum identifiers resolve (the macro above
// expands to enum constants that are NOT visible at global scope).
__host__ __device__ constexpr size_t nuts_workspace_bytes(int n_chains,
                                                           int D,
                                                           int metric_dense = 0) {
  return (size_t)n_chains * nuts_chain_stride(D, metric_dense != 0) * sizeof(double);
}

// ============================================================================
// Shared per-chain NUTS implementation (used by single-fit and batch kernels).
// `cid` indexes the chain slot in workspace and outputs; `seed_val` is the
// chain's raw seed.
// ============================================================================
// One compiled copy of the model, called from every site of every kernel. Inlining
// it at each site multiplies the code by 13 and takes ptxas minutes.
template <typename Model>
__device__ __noinline__ double model_logp_grad(
    const brmscuda::engine::EngineData& data, const double* q, double* grad,
    double* s_red) {
  return Model::logp_grad(data, q, grad, s_red);
}

template <typename Model, bool DENSE = false>
__device__ __forceinline__ void brmscuda_nuts_run_chain(
    const engine::EngineData& data,
    int D,
    int cid,
    int chain_id,  // chain index within its dataset: the only index in the RNG
    uint64_t seed_val,
    int n_warmup,
    int n_post,
    int thin,
    double adapt_delta,
    int max_treedepth,
    double* __restrict__ workspace,
    io_double* __restrict__ draws_out,
    io_double* __restrict__ lp_out,
    int* __restrict__ div_out,
    io_double* __restrict__ eps_out,
    int* __restrict__ td_out,
    int* __restrict__ nlf_out,
    io_double* __restrict__ energy_out,
    io_double* __restrict__ acc_out,
    int* __restrict__ init_fail_out
) {
  const int c = cid;
  const int tid = threadIdx.x;
  max_treedepth = max_treedepth & 0xFF;

  double* ws = workspace + (size_t)cid * nuts_chain_stride(D, DENSE);
  double* M_dense = DENSE ? (ws + (size_t)BRMSCUDA_NUTS_TOTAL_WS_SLOTS * D) : nullptr;
  double* L_dense = DENSE ? (M_dense + (size_t)D * D) : nullptr;
  double* W_cov   = DENSE ? (L_dense + (size_t)D * D) : nullptr;
  double* q0      = ws + NS_Q0 * D;
  double* g0      = ws + NS_G0 * D;
  double* q_minus = ws + NS_Q_MINUS * D;
  double* p_minus = ws + NS_P_MINUS * D;
  double* g_minus = ws + NS_G_MINUS * D;
  double* q_plus  = ws + NS_Q_PLUS * D;
  double* p_plus  = ws + NS_P_PLUS * D;
  double* g_plus  = ws + NS_G_PLUS * D;
  double* q_prop  = ws + NS_Q_PROP * D;
  double* g_prop  = ws + NS_G_PROP * D;
  double* q_sub   = ws + NS_Q_SUB * D;
  double* g_sub   = ws + NS_G_SUB * D;
  // Keep the 4 hottest leapfrog state vectors (q_cur, p_cur, g_cur, M_inv) in
  // on-chip __shared__ SRAM whenever !DENSE and D <= 192 (4 * 147 * 8 = 4.7 KB),
  // turning 300-cycle global DRAM traffic inside every leapfrog step into
  // 20-cycle SRAM reads/writes.
  static constexpr bool USE_SMEM_STATE = (!DENSE && Model::kD <= 192);
  __shared__ double s_qcur_buf[USE_SMEM_STATE ? Model::kD : 1];
  __shared__ double s_pcur_buf[USE_SMEM_STATE ? Model::kD : 1];
  __shared__ double s_gcur_buf[USE_SMEM_STATE ? Model::kD : 1];
  __shared__ double s_minv_buf[USE_SMEM_STATE ? Model::kD : 1];
  double* q_cur   = USE_SMEM_STATE ? s_qcur_buf : (ws + NS_Q_CUR * D);
  double* p_cur   = USE_SMEM_STATE ? s_pcur_buf : (ws + NS_P_CUR * D);
  double* g_cur   = USE_SMEM_STATE ? s_gcur_buf : (ws + NS_G_CUR * D);
  double* p_sum   = ws + NS_P_SUM * D;
  double* M_inv   = USE_SMEM_STATE ? s_minv_buf : (ws + NS_M_INV * D);
  double* w_mean  = ws + NS_W_MEAN * D;
  double* w_m2    = ws + NS_W_M2 * D;
  double* stack_pfirst = ws + NS_STACK_PFIRST * D;
  double* stack_rho    = ws + NS_STACK_RHO * D;
  double* stack_plast  = ws + NS_STACK_PLAST * D;

  __shared__ double s_red[4 * BRMSCUDA_NUTS_NUM_WARPS];
  __shared__ float  s_rand_u;
  __shared__ int    s_dir;
  __shared__ double s_energy;

  uint64_t chain_seed = seed_val * 6364136223846793005ULL
                      + (uint64_t)(chain_id + 1) * 1442695040888963407ULL;
  ChainRNG rng;
  if (tid == 0) rng.seed(chain_seed, (uint64_t)chain_id);

  // Centre and scale of the start region of every parameter, from R/start.R (0 and 1
  // for standardized data). The scale also sets the first metric and the value that
  // later metrics are shrunk to.
  const double* q_loc = data.aux_d + data.n_aux_d - 2 * D;
  const double* q_sc  = q_loc + D;

  for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
    M_inv[d]  = q_sc[d] * q_sc[d];
    w_mean[d] = 0.0;
    w_m2[d]   = 0.0;
  }
  if constexpr (DENSE) {
    const int DD = D * D;
    for (int idx = tid; idx < DD; idx += BRMSCUDA_NUTS_BLOCK_THREADS) {
      int i = idx / D;
      int j = idx % D;
      double idv = (i == j) ? q_sc[i] : 0.0;
      M_dense[idx] = idv * idv;
      L_dense[idx] = idv;
      W_cov[idx]   = 0.0;
    }
  }
  __syncthreads();

  // Dense-metric helpers (Item 38): kinetic energy, momentum draw p = L^{-T} z,
  // and position step q += eps * M_dense * p. Stripped at compile time when !DENSE.
  auto kinetic_energy = [&](const double* p_vec) -> double {
    double loc_k = 0.0;
    if constexpr (!DENSE) {
      for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
        double pv = p_vec[d];
        loc_k += 0.5 * M_inv[d] * pv * pv;
      }
    } else {
      for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
        double mv = 0.0;
        const double* row = M_dense + (size_t)d * D;
        for (int k = 0; k < D; ++k) mv += row[k] * p_vec[k];
        loc_k += 0.5 * p_vec[d] * mv;
      }
    }
    return block_reduce_sum(loc_k, s_red);
  };

  // No-U-turn condition for the momentum sum rho + p_add between the momenta
  // pa and pb. Used for the checks across the join of two subtrees that Stan
  // makes since 2.21, in addition to the check over the whole subtree.
  auto no_turn = [&](const double* rho, const double* p_add,
                     const double* pa, const double* pb) -> bool {
    float loc_a = 0.0f, loc_b = 0.0f;
    for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
      double rv;
      if constexpr (!DENSE) {
        rv = (rho[d] + p_add[d]) * M_inv[d];
      } else {
        rv = 0.0;
        const double* row = M_dense + (size_t)d * D;
        for (int k = 0; k < D; ++k) rv += row[k] * (rho[k] + p_add[k]);
      }
      loc_a += (float)(rv * pa[d]);
      loc_b += (float)(rv * pb[d]);
    }
    float a, b;
    block_reduce_2f(loc_a, loc_b, s_red, a, b);
    return a > 0.0f && b > 0.0f;
  };

  auto draw_momentum = [&](uint32_t iter_tag, double* p_out) -> double {
    if constexpr (!DENSE) {
      double loc_k = 0.0;
      for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
        double z = stateless_normal(chain_seed, iter_tag, (uint32_t)d);
        double mi = M_inv[d];
        double pd = z / sqrt(mi);
        p_out[d] = pd;
        loc_k += 0.5 * mi * pd * pd;
      }
      return block_reduce_sum(loc_k, s_red);
    } else {
      for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
        p_out[d] = stateless_normal(chain_seed, iter_tag, (uint32_t)d);
      }
      __syncthreads();
      if (tid == 0) {
        // Solve L^T * p = z via upper-triangular back-substitution so
        // Cov(p) = L^{-T} L^{-1} = (L L^T)^{-1} = M_dense^{-1} = M.
        for (int i = D - 1; i >= 0; --i) {
          double s = p_out[i];
          for (int j = i + 1; j < D; ++j) s -= L_dense[j * D + i] * p_out[j];
          p_out[i] = s / L_dense[i * D + i];
        }
      }
      __syncthreads();
      return kinetic_energy(p_out);
    }
  };

  // Step-size search (Stan's find_reasonable_stepsize structure, as legacy). Stan has no
  // lower limit; a step below kEpsMin no longer changes most parameters.
#ifdef BRMSCUDA_FP32
  constexpr double kEpsMin = 1e-7;
#else
  constexpr double kEpsMin = 1e-12;
#endif
  double lp0 = 0.0;
  auto find_reasonable_eps = [&](double eps_in, uint32_t tag) -> double {
    double eps_try = fmin(fmax(eps_in, kEpsMin), 2.0);
    double kin0 = draw_momentum(900000u + tag, p_minus);
    double H0_e = -lp0 + kin0;

    auto one_step_dH = [&](double e_step) -> double {
      if constexpr (!DENSE) {
        for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
          double ph = p_minus[d] + 0.5 * e_step * g0[d];
          q_cur[d] = q0[d] + e_step * M_inv[d] * ph;
          p_cur[d] = ph;
        }
      } else {
        for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
          p_cur[d] = p_minus[d] + 0.5 * e_step * g0[d];
        }
        __syncthreads();
        for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
          double mv = 0.0;
          const double* row = M_dense + (size_t)d * D;
          for (int k = 0; k < D; ++k) mv += row[k] * p_cur[k];
          q_cur[d] = q0[d] + e_step * mv;
        }
      }
      __syncthreads();
      double lp1 = model_logp_grad<Model>(data, q_cur, g_cur, s_red);
      __syncthreads();
      double kin1;
      if constexpr (!DENSE) {
        double loc_k1 = 0.0;
        for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
          double pe = p_cur[d] + 0.5 * e_step * g_cur[d];
          p_cur[d] = pe;
          loc_k1 += 0.5 * M_inv[d] * pe * pe;
        }
        kin1 = block_reduce_sum(loc_k1, s_red);
      } else {
        for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
          p_cur[d] += 0.5 * e_step * g_cur[d];
        }
        __syncthreads();
        kin1 = kinetic_energy(p_cur);
      }
      double H1 = -lp1 + kin1;
      return isfinite(H1) ? (H1 - H0_e) : 1e30;
    };

    double dH = one_step_dH(eps_try);
    int dir_a = (-dH > -0.6931471805599453) ? 1 : -1;
    for (int it = 0; it < 48; ++it) {
      if ((double)dir_a * (-dH) <= -(double)dir_a * 0.6931471805599453) break;
      eps_try *= (dir_a == 1) ? 2.0 : 0.5;
      if (eps_try < kEpsMin || eps_try > 5.0) break;
      dH = one_step_dH(eps_try);
    }
    return fmin(fmax(eps_try, kEpsMin), 5.0);
  };

  // ---- Start: q ~ centre + scale * U(-2, 2), up to 100 attempts -------------
  // A point with a finite density can still lie so far out that only tiny steps are
  // possible (an exponential link makes the density fall off that fast), and a chain
  // could spend its whole warmup there. After such a point, or one without a finite
  // density, the next attempt is a little closer to the centre. If no attempt allows
  // steps of kEpsStart, the chain starts at the one that allows the largest.
  const double kEpsStart = 1e-4;
  double eps = 0.0, best_eps = 0.0;
  bool initialized = false;
  int best = -1, n_finite = 0;
  auto start_at = [&](int attempt) {
    const double r = exp2f(-0.25f * (float)attempt);
    for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
      double u = stateless_uniform(chain_seed, (uint32_t)(attempt + 1), (uint32_t)d);
      q0[d] = q_loc[d] + q_sc[d] * (r * (-2.0 + 4.0 * u));
    }
    __syncthreads();
    lp0 = model_logp_grad<Model>(data, q0, g0, s_red);
    __syncthreads();
  };
  for (int attempt = 0; attempt < 100 && n_finite < 24; ++attempt) {
    start_at(attempt);
    if (!isfinite(lp0)) continue;
    ++n_finite;
    eps = find_reasonable_eps(1.0, (uint32_t)(attempt + 1));
    if (eps >= kEpsStart) { initialized = true; break; }
    if (eps > best_eps) { best_eps = eps; best = attempt; }
  }
  if (!initialized && best >= 0) {
    start_at(best);
    eps = best_eps;
    initialized = true;
  }

  // A chain without results: 1 = no valid starting point, 2 = needs double precision.
  auto give_up = [&](int code) {
    if (tid != 0) return;
    init_fail_out[cid] = code;
    for (int s = 0; s < n_post; ++s) {
      size_t idx = (size_t)c * n_post + s;
      lp_out[idx] = kNaN;
      div_out[idx] = 0;
      eps_out[idx] = kNaN;
      td_out[idx] = 0;
      nlf_out[idx] = 0;
      energy_out[idx] = kNaN;
      acc_out[idx] = kNaN;
      for (int d = 0; d < D; ++d) {
        draws_out[idx * D + d] = kNaN;
      }
    }
  };
  if (!initialized) {
    give_up(1);
    return;
  }
  if (tid == 0) init_fail_out[cid] = 0;
#ifdef BRMSCUDA_FP32
  // constants the model leaves out of the single precision density
  const io_double lp_const = Model::lp_const(data);

  // Are the rounding errors of the density too large at the chain's position? They look like
  // noise: fourth differences along a random line remove the smooth part of the density, and
  // noise of sd s gives them a variance of 70 s^2. The smaller of two spacings counts, as the
  // smooth part falls with the spacing. Noise lowers the acceptance rate by about 0.56 s; it
  // may use half of 1 - adapt_delta (`slack` times that early on), or else the step size
  // would shrink in vain and chains would stick to points with a favourable error.
  auto too_coarse = [&](uint32_t tag, double slack) -> bool {
    draw_momentum(1800000u + tag, p_minus);
    double var = 1e30;
    for (int spacing = 0; spacing < 2; ++spacing) {
      const double h = spacing == 0 ? 0.03125 : 0.00390625;
      double f1 = 0.0, f2 = 0.0, f3 = 0.0, f4 = 0.0, sum = 0.0;
      int n = 0;
      for (int k = -8; k <= 8; ++k) {
        for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
          double v = 0.0;
          if constexpr (!DENSE) {
            v = M_inv[d] * p_minus[d];
          } else {
            const double* row = M_dense + (size_t)d * D;
            for (int j = 0; j < D; ++j) v += row[j] * p_minus[j];
          }
          q_cur[d] = q0[d] + ((double)k * h) * v;
        }
        __syncthreads();
        const double f = model_logp_grad<Model>(data, q_cur, g_cur, s_red) - lp0;
        __syncthreads();
        const double r = ((f - f1) - (f3 - f4)) - 3.0 * ((f1 - f2) - (f2 - f3));
        if (k >= -4 && isfinite(r)) { sum += r * r; ++n; }
        f4 = f3; f3 = f2; f2 = f1; f1 = f;
      }
      if (n > 0) var = fmin(var, sum / (70.0 * (double)n));
    }
    const double s_max = slack * 0.9 * (1.0 - adapt_delta);
    return var < 1e29 && var > s_max * s_max;
  };
#else
  const io_double lp_const = 0;
#endif

  // ---- Dual-averaging state (Stan defaults: gamma .05, t0 10, kappa .75) ---
  const double da_gamma = 0.05;
  const double da_t0    = 10.0;
  const double da_kappa = 0.75;
  double da_mu       = log(10.0 * eps);
  double log_eps_bar = log(eps);
  double h_bar       = 0.0;
  int    da_step     = 0;

  int init_buf = (n_warmup >= 150) ? 75 : (int)(0.15 * n_warmup);
  int term_buf = (n_warmup >= 150) ? 50 : (int)(0.10 * n_warmup);
  int slow_end = n_warmup - term_buf;
  int next_win_end = init_buf + 25;
  int cur_win_len  = 25;
  int w_count      = 0;

  int total_iters = n_warmup + n_post * thin;
  int max_td = (max_treedepth > BRMSCUDA_NUTS_MAX_DEPTH_CAP)
                   ? BRMSCUDA_NUTS_MAX_DEPTH_CAP : max_treedepth;
  int saved_idx = 0;
#ifdef BRMSCUDA_FP32
  int next_check = init_buf + 25 < slow_end ? init_buf + 25 : n_warmup;
  int n_lf_last = 0;
#endif

  for (int iter = 0; iter < total_iters; ++iter) {
#ifdef BRMSCUDA_FP32
    // Check at the first metric update, after the warmup, at the last draw, and now and
    // then while the trees are deep.
    if (iter == next_check || (n_lf_last >= 255 && (iter & 31) == 0)) {
      if (too_coarse((uint32_t)iter, iter < slow_end ? 5.0 : 1.0)) {
        give_up(2);
        return;
      }
      if (iter == next_check) next_check = iter < n_warmup ? n_warmup : total_iters - 1;
    }
#endif
    // ---- fresh momentum (stateless normal, same stream for q_minus/plus) ----
    double kin0 = draw_momentum((uint32_t)(iter + 1), p_minus);
    for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
      double pd = p_minus[d];
      p_plus[d] = pd; p_sum[d] = pd;
      q_minus[d] = q0[d]; q_plus[d] = q0[d];
      g_minus[d] = g0[d]; g_plus[d] = g0[d];
      q_prop[d]  = q0[d]; g_prop[d] = g0[d];
    }
    __syncthreads();
    double H0 = -lp0 + kin0;
    if (tid == 0) s_energy = H0;  // default energy if the state never moves
    double lp_prop = lp0;
    float log_w_sum = 0.0f;

    bool iter_div = false;
    float accept_sum = 0.0f;
    int n_lf = 0;
    int last_depth = 0;

    // ---- build the multinomial NUTS tree ------------------------------------
    for (int depth = 0; depth < max_td; ++depth) {
      last_depth = depth;  // Stan: an invalid doubling does not count
      if (tid == 0) s_dir = (rng.uniform() < 0.5) ? -1 : 1;
      __syncthreads();
      int dir = s_dir;
      double eps_dir = (dir == -1) ? -eps : eps;

      for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
        if (dir == -1) {
          q_cur[d] = q_minus[d]; p_cur[d] = p_minus[d]; g_cur[d] = g_minus[d];
        } else {
          q_cur[d] = q_plus[d];  p_cur[d] = p_plus[d];  g_cur[d] = g_plus[d];
        }
      }
      __syncthreads();

      float log_w_sub = kLogZero;
      double lp_sub = lp0;
      double E_sub = H0;
      bool valid_sub = true;
      int sp = 0;
      int n_steps = (1 << depth);

      for (int j = 0; j < n_steps; ++j) {
        if constexpr (!DENSE) {
          for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
            double ph = p_cur[d] + 0.5 * eps_dir * g_cur[d];
            q_cur[d] += eps_dir * M_inv[d] * ph;
            p_cur[d]  = ph;
          }
        } else {
          for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
            p_cur[d] += 0.5 * eps_dir * g_cur[d];
          }
          __syncthreads();
          for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
            double mv = 0.0;
            const double* row = M_dense + (size_t)d * D;
            for (int k = 0; k < D; ++k) mv += row[k] * p_cur[k];
            q_cur[d] += eps_dir * mv;
          }
        }
        __syncthreads();

        double lp_cur = model_logp_grad<Model>(data, q_cur, g_cur, s_red);
        __syncthreads();

        double kin;
        if constexpr (!DENSE) {
          double loc_kin = 0.0;
          for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
            double pe = p_cur[d] + 0.5 * eps_dir * g_cur[d];
            p_cur[d] = pe;
            loc_kin += 0.5 * M_inv[d] * pe * pe;
          }
          kin = block_reduce_sum(loc_kin, s_red);
        } else {
          for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
            p_cur[d] += 0.5 * eps_dir * g_cur[d];
          }
          __syncthreads();
          kin = kinetic_energy(p_cur);
        }
        double H_cur = -lp_cur + kin;
        double dH = isfinite(H_cur) ? (H_cur - H0) : 1e30;

        n_lf++;
        accept_sum += (dH <= 0.0) ? 1.0f : expf(-(float)fmin(dH, 80.0));

        if (dH > 1000.0) {
          iter_div  = true;
          valid_sub = false;
          break;
        }

        const float lw = (float)(-dH);
        const float lw_next = log_sum_exp_f(log_w_sub, lw);
        const float p_pick = (log_w_sub <= kLogZero) ? 1.0f : expf(lw - lw_next);
        if (tid == 0) s_rand_u = rng.uniformf();
        __syncthreads();
        if (s_rand_u < p_pick) {
          for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
            q_sub[d] = q_cur[d]; g_sub[d] = g_cur[d];
          }
          lp_sub = lp_cur;
          E_sub = H_cur;
        }
        log_w_sub = lw_next;

        double* pf_top  = stack_pfirst + sp * D;
        double* rho_top = stack_rho + sp * D;
        for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
          double pc = p_cur[d];
          pf_top[d]  = pc;
          rho_top[d] = pc;
        }
        sp++;
        __syncthreads();

        int tmp_j = j;
        while ((tmp_j & 1) == 1) {
          double* pf_left  = stack_pfirst + (sp - 2) * D;
          double* rho_left = stack_rho + (sp - 2) * D;
          double* rho_rt   = stack_rho + (sp - 1) * D;

          // Checks across the join, before rho_left is overwritten. For two
          // single points they equal the check over both.
          bool join_ok = true;
          if (tmp_j != j) {
            const double* pf_rt   = stack_pfirst + (sp - 1) * D;
            const double* pl_left = stack_plast + (sp - 2) * D;
            join_ok = no_turn(rho_left, pf_rt, pf_left, pf_rt) &&
                      no_turn(rho_rt, pl_left, pl_left, p_cur);
          }

          float loc_d1 = 0.0f, loc_d2 = 0.0f;
          if constexpr (!DENSE) {
            for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
              double rm = rho_left[d] + rho_rt[d];
              rho_left[d] = rm;
              const double rv = rm * M_inv[d];
              loc_d1 += (float)(rv * pf_left[d]);
              loc_d2 += (float)(rv * p_cur[d]);
            }
          } else {
            for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
              double rm = rho_left[d] + rho_rt[d];
              rho_left[d] = rm;
              double v1 = 0.0, v2 = 0.0;
              const double* row = M_dense + (size_t)d * D;
              for (int k = 0; k < D; ++k) {
                double mdk = row[k];
                v1 += mdk * pf_left[k];
                v2 += mdk * p_cur[k];
              }
              loc_d1 += (float)(rm * v1);
              loc_d2 += (float)(rm * v2);
            }
          }
          float d1, d2;
          block_reduce_2f(loc_d1, loc_d2, s_red, d1, d2);
          sp--;
          if (!(join_ok && d1 > 0.0f && d2 > 0.0f)) {
            valid_sub = false;
            break;
          }
          tmp_j >>= 1;
        }
        if (!valid_sub) break;
        double* pl_top = stack_plast + (sp - 1) * D;
        for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) pl_top[d] = p_cur[d];
        __syncthreads();
      }

      if (!valid_sub) break;
      last_depth = depth + 1;

      bool join_ok = true;
      if (depth > 0) {
        const double* p_near = (dir == -1) ? p_minus : p_plus;  // old end at the join
        const double* p_far  = (dir == -1) ? p_plus : p_minus;
        join_ok = no_turn(p_sum, stack_pfirst, p_far, stack_pfirst) &&
                  no_turn(stack_rho, p_near, p_near, p_cur);
      }

      for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
        if (dir == -1) {
          q_minus[d] = q_cur[d]; p_minus[d] = p_cur[d]; g_minus[d] = g_cur[d];
        } else {
          q_plus[d]  = q_cur[d]; p_plus[d]  = p_cur[d]; g_plus[d]  = g_cur[d];
        }
      }
      __syncthreads();

      const float p_accept_sub = expf(fminf(0.0f, log_w_sub - log_w_sum));
      if (tid == 0) s_rand_u = rng.uniformf();
      __syncthreads();
      if (s_rand_u < p_accept_sub) {
        for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
          q_prop[d] = q_sub[d]; g_prop[d] = g_sub[d];
        }
        lp_prop = lp_sub;
        if (tid == 0) s_energy = E_sub;
      }
      log_w_sum = log_sum_exp_f(log_w_sum, log_w_sub);

      float loc_dm = 0.0f, loc_dp = 0.0f;
      if constexpr (!DENSE) {
        for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
          double ps = p_sum[d] + stack_rho[d];
          p_sum[d] = ps;
          const double pv = ps * M_inv[d];
          loc_dm += (float)(pv * p_minus[d]);
          loc_dp += (float)(pv * p_plus[d]);
        }
      } else {
        for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
          double ps = p_sum[d] + stack_rho[d];
          p_sum[d] = ps;
          double vm = 0.0, vp = 0.0;
          const double* row = M_dense + (size_t)d * D;
          for (int k = 0; k < D; ++k) {
            double mdk = row[k];
            vm += mdk * p_minus[k];
            vp += mdk * p_plus[k];
          }
          loc_dm += (float)(ps * vm);
          loc_dp += (float)(ps * vp);
        }
      }
      float dm, dp;
      block_reduce_2f(loc_dm, loc_dp, s_red, dm, dp);
      if (!(join_ok && dm > 0.0f && dp > 0.0f)) break;
    }

    for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
      q0[d] = q_prop[d]; g0[d] = g_prop[d];
    }
    lp0 = lp_prop;
    __syncthreads();
#ifdef BRMSCUDA_FP32
    n_lf_last = n_lf;
#endif

    // ---- warmup adaptation ---------------------------------------------------
    if (iter < n_warmup) {
      double avg_acc = (n_lf > 0) ? (accept_sum / (double)n_lf) : 0.0;
      da_step++;
      double eta_w = 1.0 / ((double)da_step + da_t0);
      h_bar = (1.0 - eta_w) * h_bar + eta_w * (adapt_delta - avg_acc);
      double log_eps = da_mu - (sqrtf((float)da_step) / da_gamma) * h_bar;
      double m_pow = powf((float)da_step, -(float)da_kappa);
      log_eps_bar = m_pow * log_eps + (1.0 - m_pow) * log_eps_bar;
      eps = fmin(fmax((double)expf((float)log_eps), kEpsMin), 5.0);

      if (iter >= init_buf && iter < slow_end) {
        w_count++;
        if constexpr (!DENSE) {
          for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
            double x = q0[d];
            double delta = x - w_mean[d];
            w_mean[d] += delta / (double)w_count;
            double delta2 = x - w_mean[d];
            w_m2[d] += delta * delta2;
          }
          __syncthreads();
        } else {
          for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
            double delta = q0[d] - w_mean[d];
            w_m2[d] = delta;  // scratch delta_old
            w_mean[d] += delta / (double)w_count;
          }
          __syncthreads();
          const int DD = D * D;
          for (int idx = tid; idx < DD; idx += BRMSCUDA_NUTS_BLOCK_THREADS) {
            int i = idx / D;
            int j = idx % D;
            W_cov[idx] += w_m2[i] * (q0[j] - w_mean[j]);
          }
          __syncthreads();
        }

        if ((iter + 1 == next_win_end) || (iter + 1 == slow_end)) {
          if (w_count >= 5) {
            double nw = (double)w_count;
            if constexpr (!DENSE) {
              for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
                double sv = w_m2[d] / (nw - 1.0);
                // Stan shrinks towards 1e-3; here that value is relative to the
                // parameter's scale. It is positive, so no clamp is needed.
                double reg_v = (nw / (nw + 5.0)) * sv + 1e-3 * (5.0 / (nw + 5.0)) * (q_sc[d] * q_sc[d]);
                M_inv[d]  = reg_v;
                w_mean[d] = 0.0;
                w_m2[d]   = 0.0;
              }
              __syncthreads();
            } else {
              const int DD = D * D;
              const double w_s = nw / (nw + 5.0);
              const double w_r = 1e-3 * (5.0 / (nw + 5.0));
              for (int idx = tid; idx < DD; idx += BRMSCUDA_NUTS_BLOCK_THREADS) {
                int i = idx / D;
                int j = idx % D;
                double s_ij = 0.5 * (W_cov[i * D + j] + W_cov[j * D + i]) / (nw - 1.0);
                M_dense[idx] = w_s * s_ij + ((i == j) ? w_r * (q_sc[i] * q_sc[i]) : 0.0);
              }
              __syncthreads();
              for (int idx = tid; idx < DD; idx += BRMSCUDA_NUTS_BLOCK_THREADS) {
                W_cov[idx] = 0.0;
              }
              for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
                w_mean[d] = 0.0;
                w_m2[d] = 0.0;
              }
              __syncthreads();
              if (tid == 0) {
                bool pd_ok = true;
                for (int i = 0; i < D && pd_ok; ++i) {
                  for (int j = 0; j <= i; ++j) {
                    double s = M_dense[i * D + j];
                    for (int k = 0; k < j; ++k) s -= L_dense[i * D + k] * L_dense[j * D + k];
                    if (i == j) {
                      if (!(s > 1e-18) || !isfinite(s)) { pd_ok = false; break; }
                      L_dense[i * D + i] = sqrt(s);
                    } else {
                      L_dense[i * D + j] = s / L_dense[j * D + j];
                    }
                  }
                  for (int j = i + 1; j < D; ++j) L_dense[i * D + j] = 0.0;
                }
                if (!pd_ok) {
                  for (int i = 0; i < D; ++i) {
                    double d_ii = fmax(M_dense[i * D + i], 1e-6 * (q_sc[i] * q_sc[i]));
                    for (int j = 0; j < D; ++j) {
                      M_dense[i * D + j] = (i == j) ? d_ii : 0.0;
                      L_dense[i * D + j] = (i == j) ? sqrt(d_ii) : 0.0;
                    }
                  }
                }
              }
              __syncthreads();
            }
          }
          w_count = 0;
          eps = find_reasonable_eps(exp(log_eps_bar), (uint32_t)(iter + 100));
          da_mu       = log(10.0 * eps);
          log_eps_bar = log(eps);
          h_bar       = 0.0;
          da_step     = 0;

          // Stan windowed_adaptation::compute_next_window, verbatim branch
          // structure. Mapping: adapt_next_window_ = next_win_end - 1,
          // adapt_window_counter_ = iter, adapt_window_size_ = cur_win_len,
          // num_warmup - adapt_term_buffer = slow_end. Doubling; if the window
          // AFTER the one just computed would overtake the slow window
          // (next_win_end + 2*window >= slow_end), stretch THIS window to the
          // end instead of cutting a short one. For warmup 1000 that makes the
          // last slow window 450-950 (not 850-950).
          {
            int anw = next_win_end - 1;                 // adapt_next_window_
            if (anw != slow_end - 1) {                  // already at the last window
              cur_win_len *= 2;                         // adapt_window_size_ *= 2
              anw = iter + cur_win_len;                 // counter + window_size
              if (anw != slow_end - 1) {
                int next_boundary = anw + 2 * cur_win_len;
                if (next_boundary >= slow_end) anw = slow_end - 1;  // stretch
              }
            }
            next_win_end = anw + 1;
          }
        }
      }
      if (iter + 1 == n_warmup) {
        eps = fmin(fmax(exp(log_eps_bar), kEpsMin), 5.0);
      }
    } else {
      // ---- post-warmup: record one draw -------------------------------------
      int post_it = iter - n_warmup;
      if ((post_it % thin) == 0 && saved_idx < n_post) {
        size_t idx = (size_t)c * n_post + saved_idx;

        for (int d = tid; d < D; d += BRMSCUDA_NUTS_BLOCK_THREADS) {
          draws_out[idx * D + d] = q0[d];
        }

        if (tid == 0) {
          lp_out[idx] = (io_double)lp0 + lp_const;
          div_out[idx] = iter_div ? 1 : 0;
          eps_out[idx] = eps;
          td_out[idx] = last_depth;
          nlf_out[idx] = n_lf;
          acc_out[idx] = (n_lf > 0) ? (accept_sum / (double)n_lf) : 0.0;
          energy_out[idx] = (io_double)s_energy - lp_const;
        }
        __syncthreads();
        saved_idx++;
      }
    }
  }
}

// ============================================================================
// Single-dataset NUTS kernel: 1 block per chain (`n_chains` blocks).
// Targeting 3 blocks/SM (~168 regs/thread cap) eliminates local-memory spills
// on both sm_86 (Ampere) and sm_120 (Blackwell) while keeping Model::logp_grad
// fully inlined; dense-metric kernel is instantiated separately so dense arrays
// add zero register pressure to the default diag_e path.
// ============================================================================
#define BRMSCUDA_NUTS_MIN_BLOCKS(DENSE) (BRMSCUDA_NUTS_BLOCK_THREADS == BRMSCUDA_WARP ? 12 : 3)

template <typename Model, bool DENSE = false>
__global__ void __launch_bounds__(BRMSCUDA_NUTS_BLOCK_THREADS, BRMSCUDA_NUTS_MIN_BLOCKS(DENSE))
brmscuda_nuts_kernel(
    int D,
    int n_chains,
    int N,
    int KC,
    const io_double* __restrict__ Xc_row,
    const io_double* __restrict__ Y,
    const int* __restrict__ trials,
    const int* __restrict__ J_1,
    const io_double* __restrict__ Z_1,
    int N_1,
    int M_1,
    const int* __restrict__ Jby_1,
    const int* __restrict__ J_2,
    const io_double* __restrict__ Z_2,
    int N_2,
    int M_2,
    const int* __restrict__ Jby_2,
    const io_double* __restrict__ offsets,
    const io_double* __restrict__ weights,
    const io_double* __restrict__ obs_d,
    int n_obs_d_cols,
    const int* __restrict__ obs_i,
    int n_obs_i_cols,
    const io_double* __restrict__ aux_d,
    int n_aux_d,
    const int* __restrict__ aux_i,
    int n_aux_i,
    int n_warmup,
    int n_post,
    int thin,
    double adapt_delta,
    int max_treedepth,
    const uint64_t* __restrict__ seeds,
    io_double* __restrict__ workspace,
    io_double* __restrict__ draws_out,
    io_double* __restrict__ lp_out,
    int* __restrict__ div_out,
    io_double* __restrict__ eps_out,
    int* __restrict__ td_out,
    int* __restrict__ nlf_out,
    io_double* __restrict__ energy_out,
    io_double* __restrict__ acc_out,
    int* __restrict__ init_fail_out
) {
  const int cid = blockIdx.x;
  if (cid >= n_chains) return;

  engine::EngineData data;
  data.N = N;
  data.KC = KC;
  data.Xc_row = reinterpret_cast<const double*>(Xc_row);
  data.Xc_col = nullptr;
  data.Y = reinterpret_cast<const double*>(Y);
  data.trials = trials;
  data.J_1 = J_1;
  data.Z_1 = reinterpret_cast<const double*>(Z_1);
  data.N_1 = N_1;
  data.M_1 = M_1;
  data.Jby_1 = Jby_1;
  data.J_2 = J_2;
  data.Z_2 = reinterpret_cast<const double*>(Z_2);
  data.N_2 = N_2;
  data.M_2 = M_2;
  data.Jby_2 = Jby_2;
  data.offsets = reinterpret_cast<const double*>(offsets);
  data.weights = reinterpret_cast<const double*>(weights);
  data.obs_d = reinterpret_cast<const double*>(obs_d);
  data.n_obs_d_cols = n_obs_d_cols;
  data.obs_i = obs_i;
  data.n_obs_i_cols = n_obs_i_cols;
  data.aux_d = reinterpret_cast<const double*>(aux_d);
  data.n_aux_d = n_aux_d;
  data.aux_i = aux_i;
  data.n_aux_i = n_aux_i;
  data.scratch = reinterpret_cast<double*>(workspace) + (size_t)cid * nuts_chain_stride(D, DENSE) + nuts_scratch_offset(D, DENSE);

  brmscuda_nuts_run_chain<Model, DENSE>(
      data, D, cid, cid, seeds[cid], n_warmup, n_post, thin, adapt_delta,
      max_treedepth, reinterpret_cast<double*>(workspace), draws_out, lp_out, div_out, eps_out, td_out,
      nlf_out, energy_out, acc_out, init_fail_out);
}

// ============================================================================
// Batched NUTS kernel (Item 16): B independent datasets x n_chains chains in
// lockstep (grid = B * n_chains blocks). Ragged N_vec[b] packed contiguously
// via prefix offsets obs_offsets[b].
// ============================================================================
template <typename Model, bool DENSE = false>
__global__ void __launch_bounds__(BRMSCUDA_NUTS_BLOCK_THREADS, BRMSCUDA_NUTS_MIN_BLOCKS(DENSE))
brmscuda_nuts_batch_kernel(
    int D,
    int B,
    int n_chains,
    const int* __restrict__ N_vec,       // [B]
    const int* __restrict__ obs_offsets, // [B] prefix sums of N_vec
    int KC,
    const io_double* __restrict__ Xc_row,   // [N_tot * KC] or nullptr
    const io_double* __restrict__ Y,        // [N_tot]
    const int* __restrict__ trials,      // [N_tot] or nullptr
    const int* __restrict__ J_1,         // [N_tot] or nullptr
    const io_double* __restrict__ Z_1,      // [M_1 * N_tot] packed per dataset
    int N_1,
    int M_1,
    const int* __restrict__ Jby_1,       // [B * N_1] or nullptr
    const int* __restrict__ J_2,         // [N_tot] or nullptr
    const io_double* __restrict__ Z_2,      // [M_2 * N_tot] packed per dataset
    int N_2,
    int M_2,
    const int* __restrict__ Jby_2,       // [B * N_2] or nullptr
    const io_double* __restrict__ offsets,  // [N_tot] or nullptr
    const io_double* __restrict__ weights,  // [N_tot] or nullptr
    const io_double* __restrict__ obs_d,    // [N_tot * n_obs_d_cols] or nullptr
    int n_obs_d_cols,
    const int* __restrict__ obs_i,       // [N_tot * n_obs_i_cols] or nullptr
    int n_obs_i_cols,
    const io_double* __restrict__ aux_d,    // [B * n_aux_d] or nullptr
    int n_aux_d,
    const int* __restrict__ aux_i,       // [B * n_aux_i] or nullptr
    int n_aux_i,
    int n_warmup,
    int n_post,
    int thin,
    double adapt_delta,
    int max_treedepth,
    const uint64_t* __restrict__ seeds,  // [B * n_chains]
    io_double* __restrict__ workspace,      // [B * n_chains * TOTAL_WS_SLOTS * D]
    io_double* __restrict__ draws_out,
    io_double* __restrict__ lp_out,
    int* __restrict__ div_out,
    io_double* __restrict__ eps_out,
    int* __restrict__ td_out,
    int* __restrict__ nlf_out,
    io_double* __restrict__ energy_out,
    io_double* __restrict__ acc_out,
    int* __restrict__ init_fail_out
) {
  const int cid = blockIdx.x;
  const int total_chains = B * n_chains;
  if (cid >= total_chains) return;
  const int b = cid / n_chains;
  const int obs_off = obs_offsets[b];
  const int N = N_vec[b];

  engine::EngineData data;
  data.N = N;
  data.KC = KC;
  data.Xc_row = reinterpret_cast<const double*>((Xc_row != nullptr) ? (Xc_row + (size_t)obs_off * KC) : nullptr);
  data.Xc_col = nullptr;
  data.Y = reinterpret_cast<const double*>(Y + obs_off);
  data.trials = (trials != nullptr) ? (trials + obs_off) : nullptr;
  data.J_1 = (J_1 != nullptr) ? (J_1 + obs_off) : nullptr;
  data.Z_1 = reinterpret_cast<const double*>((Z_1 != nullptr) ? (Z_1 + (size_t)obs_off * M_1) : nullptr);
  data.N_1 = N_1;
  data.M_1 = M_1;
  data.Jby_1 = (Jby_1 != nullptr) ? (Jby_1 + (size_t)b * N_1) : nullptr;
  data.J_2 = (J_2 != nullptr) ? (J_2 + obs_off) : nullptr;
  data.Z_2 = reinterpret_cast<const double*>((Z_2 != nullptr) ? (Z_2 + (size_t)obs_off * M_2) : nullptr);
  data.N_2 = N_2;
  data.M_2 = M_2;
  data.Jby_2 = (Jby_2 != nullptr) ? (Jby_2 + (size_t)b * N_2) : nullptr;
  data.offsets = reinterpret_cast<const double*>((offsets != nullptr) ? (offsets + obs_off) : nullptr);
  data.weights = reinterpret_cast<const double*>((weights != nullptr) ? (weights + obs_off) : nullptr);
  data.obs_d = reinterpret_cast<const double*>((obs_d != nullptr && n_obs_d_cols > 0)
                   ? (obs_d + (size_t)obs_off * n_obs_d_cols) : nullptr);
  data.n_obs_d_cols = n_obs_d_cols;
  data.obs_i = (obs_i != nullptr && n_obs_i_cols > 0)
                   ? (obs_i + (size_t)obs_off * n_obs_i_cols) : nullptr;
  data.n_obs_i_cols = n_obs_i_cols;
  data.aux_d = (aux_d != nullptr && n_aux_d > 0)
                   ? (reinterpret_cast<const double*>(aux_d) + (size_t)b * n_aux_d) : nullptr;
  data.n_aux_d = n_aux_d;
  data.aux_i = (aux_i != nullptr && n_aux_i > 0)
                   ? (aux_i + (size_t)b * n_aux_i) : nullptr;
  data.n_aux_i = n_aux_i;
  data.scratch = reinterpret_cast<double*>(workspace) + (size_t)cid * nuts_chain_stride(D, DENSE) + nuts_scratch_offset(D, DENSE);

  brmscuda_nuts_run_chain<Model, DENSE>(
      data, D, cid, cid % n_chains, seeds[cid], n_warmup, n_post, thin, adapt_delta,
      max_treedepth, reinterpret_cast<double*>(workspace), draws_out, lp_out, div_out, eps_out, td_out,
      nlf_out, energy_out, acc_out, init_fail_out);
}

}  // namespace nuts
}  // namespace brmscuda

#endif  // BRMSCUDA_NUTS_CUH_