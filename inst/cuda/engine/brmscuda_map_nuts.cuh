// ==============================================================================
// brmscuda_map_nuts.cuh -- NUTS for the mapped engine, one 32-lane warp per chain
//
// The same algorithm as Stan: multinomial NUTS with Stan's U-turn checks, dual
// averaging and a diagonal metric adapted in windows. Two things differ:
//
// * The integrator solves the Gaussian N(mean, var) of the adapted metric exactly
//   (a rotation) and kicks only with the rest of the gradient. The models of this
//   engine are sampled in coordinates in which the posterior is close to such a
//   Gaussian, so that a few large steps cross it.
// * Adapted means and variances are shrunk towards N(0, 1) as far as their
//   difference from it can be noise.
//
// Coordinate e of a chain belongs to lane e % 32. A Model provides
//   D                 number of coordinates
//   Data, Shared      constants of the dataset; its scratch space in shared memory
//   logp_grad()       log density and gradient, and the log Jacobian of the map
// ==============================================================================
#ifndef BRMSCUDA_MAP_NUTS_CUH_
#define BRMSCUDA_MAP_NUTS_CUH_

#include "brmscuda_map_lik.cuh"

namespace brmscuda_map {

// ---- random numbers: a hash of (seed, iteration, index), no state ------------
MAP_FI uint64_t hash64(uint64_t s, uint32_t it, uint32_t ix, uint64_t salt) {
  uint64_t z = s + salt + (uint64_t)it * 0xD1B54A32D192ED03ULL + (uint64_t)ix * 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
MAP_FI float uniform(uint64_t s, uint32_t it, uint32_t ix, uint64_t salt) {
  return ((float)(uint32_t)(hash64(s, it, ix, salt) >> 41) + 0.5f) * (1.0f / 8388608.0f);
}
MAP_FI float gauss(uint64_t s, uint32_t it, uint32_t ix) {
  const uint64_t h = hash64(s, it, ix, 0xA0761D6478BD642FULL);
  const float u1 = (float)(uint32_t)(h >> 32) * 2.3283064365386963e-10f + 1.1641532182693481e-10f;
  const float u2 = (float)(uint32_t)h * 2.3283064365386963e-10f;
  return sqrtf(-2.0f * logf(u1)) * cospif(2.0f * u2);
}
MAP_HD uint64_t chain_seed(uint64_t seed, int chain) {
  return seed * 6364136223846793005ULL + (uint64_t)(chain + 1) * 1442695040888963407ULL;
}

constexpr float LOG_ZERO = -1e30f;
MAP_FI float log_add(float a, float b) {
  if (a <= LOG_ZERO) return b;
  if (b <= LOG_ZERO) return a;
  return fmaxf(a, b) + log1pf(__expf(-fabsf(a - b)));
}

struct Settings { int warmup, draws, thin, max_depth; float delta; };
struct Output {               // per chain and kept draw
  float *q;                   // mapped coordinates, 32-aligned stride
  float *lp, *eps, *energy, *accept;
  int *divergent, *depth, *leapfrogs;
  int *status;                // per chain: 0 = ok, 1 = no valid starting point
};

constexpr int DEPTH_MAX = 15;         // the U-turn checks need three vectors per level
constexpr float EPS_MAX = 1.57f;      // a quarter turn
constexpr float SHRINK_VAR = 20.0f, SHRINK_MEAN = 8.0f;

// Vectors of a chain in global memory
enum {
  S_Q = 0,        // three positions (current, proposal, spare) and their gradients
  S_G = 3,
  E_Q = 6,        // the two ends of the trajectory
  E_P = 8,
  E_G = 10,
  W_PSUM = 12,    // sum of the momenta of the trajectory, and of the new subtree
  W_SUB,
  W_MEAN,         // running moments of the adaptation window
  W_M2,
  W_VAR,          // metric: variance, mean, 1 / variance
  W_MU,
  W_IVAR,
  W_CK,           // checkpoints of the U-turn checks
  WORK_SLOTS = W_CK + 3 * DEPTH_MAX
};

template <class Data> struct ChainState {
  Data data;
  float* work;
  uint64_t seed;
  float lp0, lj0, eps, mu, log_eps_bar, h_bar, H0;   // current state and dual averaging
  float lp_prop, lj_prop, H_prop, log_sum, accept;   // trajectory
  float lp_sub, lj_sub, H_sub;                       // new subtree
  int n_da, n_win, win_end, win;                     // adaptation
  int rc;                                            // uniform numbers used
  int cur, prop, spare, at, touched;                 // buffers; end that sits in the registers
  int leapfrogs, depth, divergent;
};

// For models whose gradient is so long that copies of it at every place of use would not
// fit into the instruction cache (M::CALL).
template <class M>
__device__ __noinline__ float gradient_call(const typename M::Data& d, const float* q, float* g, typename M::Shared& S, int lane, float* lj) {
  float h[(M::D + WARP - 1) / WARP], l;
  const float lp = M::logp_grad(d, q, h, S, lane, l);
  MAP_UNROLL for (int k = 0; k < (M::D + WARP - 1) / WARP; ++k) g[k] = h[k];
  *lj = l;
  return lp;
}

template <class M, int CHAINS>
MAP_FI void run_chain(const Settings& c, const typename M::Data& data, int cid, int chain,
                      uint64_t seed, float* work, const Output& out) {
  constexpr int D = M::D, K = (D + WARP - 1) / WARP, DP = WARP * K;
  constexpr bool PARK = K > 4;   // many coordinates: keep p and the metric out of the registers
  const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;
  __shared__ float q_[CHAINS][DP], p_[CHAINS][PARK ? DP : 1], v_[CHAINS][PARK ? DP : 1];
  __shared__ typename M::Shared shared_[CHAINS];
  __shared__ ChainState<typename M::Data> state_[CHAINS];
  float *hq = q_[warp], *hp = p_[warp], *hv = v_[warp];
  typename M::Shared& sh = shared_[warp];
  ChainState<typename M::Data>& C = state_[warp];
  float p[K], g[K], var[K];

#define EACH(k) MAP_UNROLL for (int k = 0; k < K; ++k)
#define SLOT(s) (C.work + (size_t)(s) * DP + lane)
#define ONE(...) do { __syncwarp(); if (lane == 0) { __VA_ARGS__; } __syncwarp(); } while (0)

  if (lane == 0) {
    C.data = data;
    C.work = work + (size_t)cid * WORK_SLOTS * DP;
    C.seed = chain_seed(seed, chain);
    C.rc = 0; C.cur = 0; C.n_da = 0; C.n_win = 0; C.h_bar = 0.0f; C.win = 25;
  }
  __syncwarp();
  M::init(sh, lane);
  const int kn = (D - lane + WARP - 1) / WARP;   // coordinates of this lane
  EACH(k) {
    p[k] = g[k] = 0.0f; var[k] = 1.0f; hq[lane + WARP * k] = 0.0f;
    if (PARK) hv[lane + WARP * k] = 1.0f;
    SLOT(W_VAR)[WARP * k] = 1.0f; SLOT(W_IVAR)[WARP * k] = 1.0f;
    SLOT(W_MU)[WARP * k] = 0.0f; SLOT(W_MEAN)[WARP * k] = 0.0f; SLOT(W_M2)[WARP * k] = 0.0f;
  }

  float lj = 0.0f;   // log Jacobian at hq
  auto gradient = [&]() -> float {   // at hq, into g
    if (PARK) { EACH(k) hp[lane + WARP * k] = p[k]; }
    __syncwarp();
    float l;
    if (M::CALL) {
      float h[K], j;
      l = gradient_call<M>(C.data, hq, h, sh, lane, &j);
      EACH(k) g[k] = h[k];
      lj = j;
    } else {
      l = M::logp_grad(C.data, hq, g, sh, lane, lj);
    }
    __syncwarp();
    if (PARK) { EACH(k) { p[k] = hp[lane + WARP * k]; var[k] = hv[lane + WARP * k]; } }
    return l;
  };
  auto next_uniform = [&](int off) {
    return uniform(C.seed, 0x7fffffffu, C.rc + off, 0x589965CC75374CC3ULL);
  };
  auto momentum = [&](uint32_t tag) -> float {   // into p; returns the kinetic energy
    const uint64_t s = C.seed;
    float kin = 0.0f;
    EACH(k) {
      const float z = k < kn ? gauss(s, tag, (uint32_t)(lane + WARP * k)) : 0.0f;
      p[k] = z * __frsqrt_rn(var[k]);
      kin = fmaf(z, z, kin);
    }
    return 0.5f * warp_sum1(kin);
  };
  // Half a kick, then the exact flow of the Gaussian for the angle with (cs, sn).
  auto kick_drift = [&](float half, float cs, float sn) {
    const float *mu = SLOT(W_MU), *iv = SLOT(W_IVAR);
    float m[K], w[K];
    EACH(k) m[k] = mu[WARP * k];
    EACH(k) w[k] = iv[WARP * k];
    EACH(k) {
      const float x = hq[lane + WARP * k] - m[k], f = w[k] * x, v = fmaf(half, g[k] + f, p[k]);
      hq[lane + WARP * k] = fmaf(sn * var[k], v, fmaf(x, cs, m[k]));
      p[k] = fmaf(v, cs, -(f * sn));
    }
  };
  auto kick = [&](float half) -> float {   // the other half; returns 2 x kinetic energy of this lane
    const float *mu = SLOT(W_MU), *iv = SLOT(W_IVAR);
    float m[K], w[K], kin = 0.0f;
    EACH(k) m[k] = mu[WARP * k];
    EACH(k) w[k] = iv[WARP * k];
    EACH(k) p[k] = fmaf(half, fmaf(hq[lane + WARP * k] - m[k], w[k], g[k]), p[k]);
    EACH(k) kin = fmaf(var[k] * p[k], p[k], kin);
    return kin;
  };
  // Stan's heuristic: double or halve until the energy error of one step crosses log 2.
  auto find_eps = [&](float start, uint32_t tag) -> float {
    float e = fminf(fmaxf(start, 1e-4f), 2.0f);
    const float H0 = -C.lp0 + momentum(900000u + tag);
    { float* ps = SLOT(W_PSUM); EACH(k) ps[WARP * k] = p[k]; }
    auto error = [&](float es) -> float {
      { const float *q0 = SLOT(S_Q + C.cur), *g0 = SLOT(S_G + C.cur), *ps = SLOT(W_PSUM);
        EACH(k) { hq[lane + WARP * k] = q0[WARP * k]; g[k] = g0[WARP * k]; p[k] = ps[WARP * k]; } }
      kick_drift(0.5f * es, cosf(es), sinf(es));
      const float l = gradient(), H = -l + 0.5f * warp_sum1(kick(0.5f * es));
      return isfinite(H) ? H - H0 : 1e30f;
    };
    float dH = error(e);
    const int dir = (-dH > -0.6931471805599453f) ? 1 : -1;
    for (int it = 0; it < 16; ++it) {
      if ((float)dir * (-dH) <= -(float)dir * 0.6931471805599453f) break;
      e *= (dir == 1) ? 2.0f : 0.5f;
      if (e < 1e-5f || e > EPS_MAX) break;
      dH = error(e);
    }
    return fminf(fmaxf(e, 1e-5f), EPS_MAX);
  };

  // ---- starting point: uniform on (-2, 2), as in Stan --------------------------
  bool ok = false;
  for (int a = 0; a < 100 && !ok; ++a) {
    EACH(k) {
      const float x = k < kn ? -2.0f + 4.0f * uniform(C.seed, a + 1, (uint32_t)(lane + WARP * k), 0ULL) : 0.0f;
      hq[lane + WARP * k] = x;
      SLOT(S_Q)[WARP * k] = x;
    }
    const float l = gradient();
    EACH(k) SLOT(S_G)[WARP * k] = g[k];
    ONE(C.lp0 = l; C.lj0 = lj);
    const float e = find_eps(1.0f, a + 1);
    ONE(C.eps = e);
    ok = isfinite(l) && isfinite(e) && e > 0.0f;
  }
  if (lane == 0) out.status[cid] = !ok;
  if (!ok) return;

  const int init_buffer = c.warmup >= 150 ? 75 : (int)(0.15f * c.warmup);
  const int slow_end = c.warmup - (c.warmup >= 150 ? 50 : (int)(0.10f * c.warmup));
  ONE(C.mu = logf(10.0f * C.eps); C.log_eps_bar = logf(C.eps); C.win_end = init_buffer + 25);

  for (int iter = 0; iter < c.warmup + c.draws * c.thin; ++iter) {
    {
      const float H0 = -C.lp0 + momentum(iter + 1);
      float *e0 = SLOT(E_P), *e1 = SLOT(E_P + 1), *ps = SLOT(W_PSUM);
      const float *q0 = SLOT(S_Q + C.cur), *g0 = SLOT(S_G + C.cur);
      EACH(k) { e0[WARP * k] = p[k]; e1[WARP * k] = p[k]; ps[WARP * k] = p[k]; }
      EACH(k) { hq[lane + WARP * k] = q0[WARP * k]; g[k] = g0[WARP * k]; }
      ONE(C.H0 = H0; C.at = -1; C.touched = 0; C.prop = C.cur; C.spare = (C.cur + 1) % 3;
          C.lp_prop = C.lp0; C.lj_prop = C.lj0; C.H_prop = H0;
          C.log_sum = 0.0f; C.accept = 0.0f; C.divergent = 0; C.leapfrogs = 0; C.depth = 0);
    }
    for (int depth = 0; depth < c.max_depth; ++depth) {
      const int dir = next_uniform(0) < 0.5f ? 0 : 1, at = C.at;
      const float e = dir ? C.eps : -C.eps, half = 0.5f * e;
      if (at != dir && at >= 0) {   // continue from the other end
        float *a = SLOT(E_Q + at), *b = SLOT(E_G + at), *pa = SLOT(E_P + at);
        EACH(k) { a[WARP * k] = hq[lane + WARP * k]; pa[WARP * k] = p[k]; b[WARP * k] = g[k]; }
        const bool t = C.touched & (1 << dir);
        const float *x = SLOT(t ? E_Q + dir : S_Q + C.cur), *y = SLOT(t ? E_G + dir : S_G + C.cur);
        const float* pb = SLOT(E_P + dir);
        EACH(k) { hq[lane + WARP * k] = x[WARP * k]; p[k] = pb[WARP * k]; g[k] = y[WARP * k]; }
      }
      { float *ck = SLOT(W_CK), *S = SLOT(W_SUB); EACH(k) { ck[WARP * k] = p[k]; S[WARP * k] = 0.0f; } }
      ONE(C.rc += 1; C.depth = depth; C.at = dir; C.touched |= 1 << dir;
          C.lp_sub = C.lp0; C.lj_sub = C.lj0; C.H_sub = C.H0);

      // ---- a subtree of 2^depth steps ----
      float log_sub = LOG_ZERO, accept = 0.0f;
      bool valid = true;
      int j = 0;
      const int steps = 1 << depth;
      const float cs = cosf(e), sn = sinf(e);
      for (; j < steps; ++j) {
        const bool even = !(j & 1);
        if (even && j) { float* ck = SLOT(W_CK + 3 * __popc(j >> 1)); EACH(k) ck[WARP * k] = p[k]; }
        kick_drift(half, cs, sn);
        const float lp = gradient(), kin = kick(half);
        float s[K];
        { float* S = SLOT(W_SUB); EACH(k) s[k] = S[WARP * k]; EACH(k) s[k] += p[k]; EACH(k) S[WARP * k] = s[k]; }
        const float H = -lp + 0.5f * warp_sum1(kin), dH = isfinite(H) ? H - C.H0 : 1e30f;
        accept += dH <= 0.0f ? 1.0f : __expf(-fminf(dH, 80.0f));
        if (dH > 1000.0f) { ONE(C.divergent = 1); valid = false; ++j; break; }
        const float ln = log_add(log_sub, -dH);
        if (next_uniform(j) < (log_sub <= LOG_ZERO ? 1.0f : __expf(-dH - ln))) {
          float *a = SLOT(S_Q + C.spare), *b = SLOT(S_G + C.spare);
          EACH(k) { a[WARP * k] = hq[lane + WARP * k]; b[WARP * k] = g[k]; }
          ONE(C.lp_sub = lp; C.lj_sub = lj; C.H_sub = H);
        }
        log_sub = ln;
        // Checkpoint l: momentum before, first momentum and running sum of a subtree.
        const int pc = __popc(j >> 1);
        if (even) {
          float* ck = SLOT(W_CK + 3 * pc);
          EACH(k) { ck[WARP * k + DP] = p[k]; ck[WARP * k + 2 * DP] = s[k]; }
          continue;
        }
        const int levels = __ffs(~j) - 1;   // subtrees that end here
        {
          const float* ca = SLOT(W_CK + 3 * pc);
          float r[2] = {0.0f, 0.0f}, pa[K];
          EACH(k) pa[k] = ca[WARP * k + DP];
          EACH(k) { const float v = (pa[k] + p[k]) * var[k]; r[0] = fmaf(v, pa[k], r[0]); r[1] = fmaf(v, p[k], r[1]); }
          warp_sum(r);
          valid = r[0] > 0.0f && r[1] > 0.0f;
        }
        for (int l = 2; l <= levels && valid; ++l) {
          const float *ca = SLOT(W_CK + 3 * (pc - l + 1)), *cb = ca + 3 * DP;
          float r[6] = {0, 0, 0, 0, 0, 0};
          EACH(k) {
            const float pa = ca[WARP * k + DP], sa = ca[WARP * k + 2 * DP];
            const float pl = cb[WARP * k], pb = cb[WARP * k + DP], sb = cb[WARP * k + 2 * DP], m = var[k];
            const float v = (s[k] - sa + pa) * m, vl = (sb - sa + pa) * m, vr = (s[k] - sb + pb + pl) * m;
            r[0] = fmaf(v, pa, r[0]); r[1] = fmaf(v, p[k], r[1]);
            r[2] = fmaf(vl, pa, r[2]); r[3] = fmaf(vl, pb, r[3]);
            r[4] = fmaf(vr, pl, r[4]); r[5] = fmaf(vr, p[k], r[5]);
          }
          warp_sum(r);
          valid = r[0] > 0 && r[1] > 0 && r[2] > 0 && r[3] > 0 && r[4] > 0 && r[5] > 0;
        }
        if (!valid) { ++j; break; }
      }
      ONE(C.leapfrogs += j; C.accept += accept; C.rc += j);
      if (!valid) break;

      // ---- join it to the trajectory ----
      float r[6] = {0, 0, 0, 0, 0, 0};
      {
        float* ps = SLOT(W_PSUM);
        const float *S = SLOT(W_SUB), *ck = SLOT(W_CK), *pf = SLOT(E_P + 1 - dir);
        EACH(k) {
          const float o = ps[WARP * k], s = S[WARP * k], near = ck[WARP * k], first = ck[WARP * k + DP], far = pf[WARP * k];
          const float t = o + s, v = t * var[k], v1 = (o + first) * var[k], v2 = (s + near) * var[k];
          ps[WARP * k] = t;
          r[0] = fmaf(v, far, r[0]); r[1] = fmaf(v, p[k], r[1]);
          r[2] = fmaf(v1, far, r[2]); r[3] = fmaf(v1, first, r[3]);
          r[4] = fmaf(v2, near, r[4]); r[5] = fmaf(v2, p[k], r[5]);
        }
      }
      warp_sum(r);
      const bool take = next_uniform(0) < __expf(fminf(0.0f, log_sub - C.log_sum));
      const float log_sum = log_add(C.log_sum, log_sub);
      ONE(C.rc += 1; C.depth = depth + 1; C.log_sum = log_sum;
          if (take) {
            C.lp_prop = C.lp_sub; C.lj_prop = C.lj_sub; C.H_prop = C.H_sub;
            const int old = C.prop;
            C.prop = C.spare;
            C.spare = old == C.cur ? 3 - C.cur - C.prop : old;
          });
      if (!(r[0] > 0 && r[1] > 0 && (depth == 0 || (r[2] > 0 && r[3] > 0 && r[4] > 0 && r[5] > 0)))) break;
    }
    ONE(C.cur = C.prop; C.lp0 = C.lp_prop; C.lj0 = C.lj_prop);

    if (iter < c.warmup) {
      ONE(const float acc = C.leapfrogs ? C.accept / C.leapfrogs : 0.0f;
          C.n_da++;
          const float w = 1.0f / (C.n_da + 10.0f);
          C.h_bar = (1.0f - w) * C.h_bar + w * (c.delta - acc);
          const float le = C.mu - sqrtf((float)C.n_da) / 0.05f * C.h_bar, mp = powf((float)C.n_da, -0.75f);
          C.log_eps_bar = mp * le + (1.0f - mp) * C.log_eps_bar;
          C.eps = fminf(fmaxf(expf(le), 1e-5f), EPS_MAX));
      if (iter >= init_buffer && iter < slow_end) {
        ONE(C.n_win++);
        const int n = C.n_win;
        {
          const float* q = SLOT(S_Q + C.cur);
          float *mean = SLOT(W_MEAN), *m2 = SLOT(W_M2);
          EACH(k) {
            const float x = q[WARP * k], d = x - mean[WARP * k], mn = mean[WARP * k] + d / n;
            mean[WARP * k] = mn;
            m2[WARP * k] += d * (x - mn);
          }
        }
        if (iter + 1 == C.win_end || iter + 1 == slow_end) {
          if (n >= 5) {
            float *mean = SLOT(W_MEAN), *m2 = SLOT(W_M2);
            EACH(k) {
              const float v = k < kn ? fmaxf(m2[WARP * k] / (n - 1.0f), 1e-12f) : 1.0f;
              const float x = logf(v), y = mean[WARP * k] * mean[WARP * k] / v;
              var[k] = expf(x * x * x / (x * x + SHRINK_VAR / n));
              if (PARK) hv[lane + WARP * k] = var[k];
              SLOT(W_VAR)[WARP * k] = var[k];
              SLOT(W_IVAR)[WARP * k] = 1.0f / var[k];
              SLOT(W_MU)[WARP * k] = mean[WARP * k] * (y / (y + SHRINK_MEAN / n));
              mean[WARP * k] = 0.0f; m2[WARP * k] = 0.0f;
            }
          }
          const float e = find_eps(expf(C.log_eps_bar), iter + 100);
          ONE(C.n_win = 0; C.eps = e; C.mu = logf(10.0f * e); C.log_eps_bar = logf(e); C.h_bar = 0.0f; C.n_da = 0;
              int next = C.win_end - 1;
              if (next != slow_end - 1) {
                C.win *= 2;
                next = iter + C.win;
                if (next != slow_end - 1 && next + 2 * C.win >= slow_end) next = slow_end - 1;
              }
              C.win_end = next + 1);
        }
      }
      if (iter + 1 == c.warmup) ONE(C.eps = fminf(fmaxf(expf(C.log_eps_bar), 1e-5f), EPS_MAX));
    } else if ((iter - c.warmup) % c.thin == 0) {
      const size_t i = (size_t)cid * c.draws + (iter - c.warmup) / c.thin;
      const float* q = SLOT(S_Q + C.cur);
      float* o = out.q + i * DP + lane;
      EACH(k) o[WARP * k] = q[WARP * k];
      if (lane == 0) {
        out.lp[i] = C.lp0 - C.lj0; out.eps[i] = C.eps; out.energy[i] = C.H_prop;
        out.accept[i] = C.leapfrogs ? C.accept / C.leapfrogs : 0.0f;
        out.divergent[i] = C.divergent; out.depth[i] = C.depth; out.leapfrogs[i] = C.leapfrogs;
      }
    }
  }
#undef EACH
#undef SLOT
#undef ONE
}

}  // namespace brmscuda_map
#endif
