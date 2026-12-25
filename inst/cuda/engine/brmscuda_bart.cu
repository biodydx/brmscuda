// Bayesian additive regression trees (Chipman, George & McCulloch 2010) for many
// datasets at once: gaussian outcomes and binary outcomes with a probit link
// (Albert & Chib 1993 augmentation). Called from R/bart.R through .C().
//
// One Markov chain is one block of one warp. All lanes hold the same tree and
// draw the same proposals from identical generators, so proposals need no
// communication; the rows of the data are spread over the lanes. Each tree
// update takes two passes over the rows:
//   1. put the tree's fit back into the residual R and sum R per leaf and for
//      the left side of the proposed split;
//   2. subtract the new leaf values.
// Predictors are stored as cut point bins (one byte) and every tree keeps the
// leaf of every row, so no pass walks a tree.
//
// Trees are heaps of depth 4 at most (15 internal nodes, 31 nodes). The prior
// probability of a split at depth d is base * (1 + d)^-power, and 0 at depth 4.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define BART_EXPORT extern "C" __declspec(dllexport)
#else
#define BART_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr int kDepth = 4, kInternal = 15, kNodes = 31, kW = 32;
constexpr uint32_t kGrowMask = 0x7FFFu;

struct Tree {
  uint32_t I;           // bit u set: node u splits
  uint8_t var[16], cut[16];
  uint16_t n[kNodes + 1];
  float mu[kNodes];
};

struct Par {
  int B, n_chains, N_max, G, P, m, probit, n_warm, n_post, thin, min_leaf, has_exc;
  float tau;            // prior variance of a leaf value
  float nu;             // sigma^2 ~ nu * lambda / chi^2(nu)
  float lp[kDepth + 1], l1p[kDepth + 1];  // log p_split, log(1 - p_split) by depth
};

struct Dev {
  const int* N;             // [B]
  const uint8_t *bin, *binG;  // [B][P][N_max], [B][P][G]
  const uint8_t* nc;        // [B][P] number of cut points
  const float* y;           // [B][N_max] scaled outcome, or 0 / 1
  const float* lambda;      // [B]
  const float* thr;         // [B] threshold on the scale of f
  const uint64_t* seed;     // [chains]
  Tree* tree;               // [chains][m]
  uint8_t* leaf;            // [chains][m][N_max]
  float *R, *z;             // [chains][N_max]
  float* s2;                // [chains]
  float *sum, *ssq, *exc;   // [chains][2][N_max + G], [chains][N_max + G]
  float* sig;               // [chains][n_post]
  float* draws;             // [chains][n_post][N_max + G] or null
  uint32_t* acc;            // [chains][2] accepted moves, leaves summed over updates
};

struct Rng {  // xoshiro128++
  uint32_t s[4];
  __device__ static uint32_t rotl(uint32_t x, int k) { return (x << k) | (x >> (32 - k)); }
  __device__ void seed(uint64_t k) {
    for (int i = 0; i < 2; ++i) {
      k += 0x9E3779B97F4A7C15ULL;
      uint64_t x = k;
      x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
      x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
      x ^= x >> 31;
      s[2 * i] = (uint32_t)x; s[2 * i + 1] = (uint32_t)(x >> 32);
    }
  }
  __device__ uint32_t next() {
    const uint32_t r = rotl(s[0] + s[3], 7) + s[0], t = s[1] << 9;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl(s[3], 11);
    return r;
  }
  // (0, 1): never 0, and at most 1 - 2^-24
  __device__ float unif() { return ((float)(next() >> 9) + 0.5f) * 1.1920928955078125e-7f; }
  __device__ int below(int n) { return (int)(((uint64_t)next() * (uint32_t)n) >> 32); }
  __device__ float normal() {
    const float r = sqrtf(-2.0f * logf(unif()));
    return r * cospif(2.0f * unif());
  }
  // Marsaglia & Tsang; a >= 1
  __device__ float gamma(float a) {
    const float d = a - 1.0f / 3.0f, c = 1.0f / sqrtf(9.0f * d);
    for (int k = 0; k < 64; ++k) {
      const float x = normal(), w = 1.0f + c * x;
      if (w <= 0.0f) continue;
      const float v = w * w * w;
      if (logf(unif()) < 0.5f * x * x + d * (1.0f - v + 3.0f * log1pf(c * x))) return d * v;
    }
    return d;
  }
};

__device__ __forceinline__ uint64_t stream(uint64_t seed, uint32_t iter, uint32_t lane) {
  uint64_t x = seed + 0xD1B54A32D192ED03ULL * (iter + 1ULL) + 0x8CB92BA72F3D8DD7ULL * (lane + 1ULL);
  x = (x ^ (x >> 32)) * 0xD6E8FEB86659FD93ULL;
  return x ^ (x >> 32);
}

__device__ __forceinline__ float wsum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ int wsum(int v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// ---- tree shape as bit masks -------------------------------------------------
__device__ __forceinline__ uint32_t spread(uint32_t x) {  // bit u -> bit 2u
  x = (x | (x << 8)) & 0x00FF00FFu; x = (x | (x << 4)) & 0x0F0F0F0Fu;
  x = (x | (x << 2)) & 0x33333333u; return (x | (x << 1)) & 0x55555555u;
}
__device__ __forceinline__ uint32_t compress(uint32_t x) {  // bit 2u -> bit u
  x &= 0x55555555u; x = (x | (x >> 1)) & 0x33333333u; x = (x | (x >> 2)) & 0x0F0F0F0Fu;
  x = (x | (x >> 4)) & 0x00FF00FFu; return (x | (x >> 8)) & 0x0000FFFFu;
}
__device__ __forceinline__ uint32_t leaves_of(uint32_t I) {
  const uint32_t s = spread(I);
  return (1u | (s << 1) | (s << 2)) & ~I;
}
// internal nodes whose children are both leaves
__device__ __forceinline__ uint32_t nogs_of(uint32_t I) { return I & ~compress((I >> 1) | (I >> 2)); }
__device__ __forceinline__ int depth_of(int u) { return 31 - __clz(u + 1); }
__device__ __forceinline__ int nth_bit(uint32_t x, int k) {
  while (k-- > 0) x &= x - 1u;
  return __ffs(x) - 1;
}

// Cut points of variable v still available at node u.
__device__ __forceinline__ void cut_range(const Tree* T, int u, int v, int nc, int* lo, int* hi) {
  int a = 0, b = nc - 1;
  while (u > 0) {
    const int p = (u - 1) >> 1;
    if (T->var[p] == v) {
      const int q = T->cut[p];
      if (u & 1) b = min(b, q - 1); else a = max(a, q + 1);
    }
    u = p;
  }
  *lo = a; *hi = b;
}

// log marginal likelihood of a leaf with n rows that sum to s
__device__ __forceinline__ float leaf_ll(float n, float s, float tau, float s2) {
  const float d = s2 + n * tau;
  return 0.5f * (logf(s2 / d) + tau * s * s / (s2 * d));
}

// Standard normal draw beyond a.
__device__ __forceinline__ float tail_normal(float a, float u) {
  if (a > 10.0f) return a - logf(u) / a;
  return 1.41421356237f * erfcinvf(u * erfcf(a * 0.70710678118f));
}

// log P(move | I) terms: probability of a birth, and of a death, per node
__device__ __forceinline__ float log_birth(int n_grow, int n_nog) {
  return logf((n_nog == 0 ? 1.0f : 0.25f) / (float)n_grow);
}
__device__ __forceinline__ float log_death(int n_grow, int n_nog) {
  return logf((n_grow == 0 ? 0.5f : 0.25f) / (float)n_nog);
}

__global__ void bart_kernel(Par p, Dev D, int c0, int it0, int it1) {
  const int c = c0 + blockIdx.x, b = c / p.n_chains, lane = threadIdx.x;
  const int N = D.N[b], W = p.N_max + p.G;
  extern __shared__ float s_dyn[];
  float* R = s_dyn;                    // [N_max]
  __shared__ float s_acc[16][kW];      // residual sums by leaf and lane
  __shared__ float s_mu[kW], s_sum[kW];
  __shared__ uint16_t s_n[kW];

  const uint8_t* bin = D.bin + (size_t)b * p.P * p.N_max;
  const uint8_t* nc = D.nc + (size_t)b * p.P;
  const float* y = D.y + (size_t)b * p.N_max;
  Tree* trees = D.tree + (size_t)c * p.m;
  uint8_t* leaf0 = D.leaf + (size_t)c * p.m * p.N_max;
  float* gR = D.R + (size_t)c * p.N_max;
  float* gz = p.probit ? D.z + (size_t)c * p.N_max : nullptr;
  float s2 = D.s2[c];
  const float tau = p.tau;
  uint32_t n_acc = 0, n_leaf = 0;
  for (int i = lane; i < N; i += kW) R[i] = gR[i];

  for (int it = it0; it < it1; ++it) {
    Rng u, r;                          // u: the same in every lane, r: per lane
    u.seed(stream(D.seed[c], it, 0));
    r.seed(stream(D.seed[c], it, lane + 1));

    if (it % 64 == 0 && it > 0) {
      // rebuild the residuals, so rounding does not build up over long runs
      for (int i = lane; i < N; i += kW) R[i] = 0.0f;
      for (int t = 0; t < p.m; ++t) {
        const uint8_t* lf = leaf0 + (size_t)t * p.N_max;
        for (int i = lane; i < N; i += kW) R[i] += trees[t].mu[lf[i]];
      }
      const float* tg = p.probit ? gz : y;
      for (int i = lane; i < N; i += kW) R[i] = tg[i] - R[i];
    }
    if (p.probit) {
      for (int i = lane; i < N; i += kW) {
        const float f = gz[i] - R[i];
        const float e = y[i] > 0.5f ? tail_normal(-f, r.unif()) : -tail_normal(f, r.unif());
        gz[i] = f + e;
        R[i] = e;
      }
    }

    for (int t = 0; t < p.m; ++t) {
      Tree* T = trees + t;
      uint8_t* lf = leaf0 + (size_t)t * p.N_max;
      uint32_t I = T->I;
      const uint32_t lv = leaves_of(I);
      const int L = __popc(lv);
      s_mu[lane] = lane < kNodes ? T->mu[lane] : 0.0f;
      s_n[lane] = lane < kNodes ? T->n[lane] : 0;
      for (int k = 0; k < L; ++k) s_acc[k][lane] = 0.0f;

      // ---- proposal: 1 birth, 2 death, 3 change
      const uint32_t nog = nogs_of(I), grow = lv & kGrowMask;
      const int n_nog = __popc(nog), n_grow = __popc(grow);
      int move = 3;
      if (n_nog == 0) move = 1;
      else {
        const float w = u.unif();
        if (w < 0.5f) move = (n_grow > 0 && w < (0.25f)) ? 1 : 2;
      }
      const int node = move == 1 ? nth_bit(grow, u.below(n_grow)) : nth_bit(nog, u.below(n_nog));
      const int uL = 2 * node + 1, uR = 2 * node + 2, dep = depth_of(node);
      // variables that can still split at this node
      uint32_t ok[2] = {0u, 0u};
      for (int w = 0; w * kW < p.P; ++w) {
        const int v = w * kW + lane;
        int lo = 0, hi = -1;
        if (v < p.P) cut_range(T, node, v, nc[v], &lo, &hi);
        ok[w] = __ballot_sync(0xffffffffu, hi >= lo);
      }
      const int n_ok = __popc(ok[0]) + __popc(ok[1]);
      int pv = 0, pq = 0;
      float lr = 0.0f;
      // log prior of the two children being leaves, given the rule at `node`
      // (a child without any available cut point is a leaf with probability 1)
      auto kids = [&](int v, int q) {
        int lo, hi;
        cut_range(T, node, v, nc[v], &lo, &hi);
        return (float)((n_ok > 1 || q > lo) + (n_ok > 1 || q < hi)) * p.l1p[dep + 1];
      };
      if (move != 2) {
        if (n_ok == 0) move = 0;
        else {
          const int k = u.below(n_ok), k0 = __popc(ok[0]);
          pv = k < k0 ? nth_bit(ok[0], k) : kW + nth_bit(ok[1], k - k0);
          int lo, hi;
          cut_range(T, node, pv, nc[pv], &lo, &hi);
          pq = lo + u.below(hi - lo + 1);
          if (move == 3) lr = kids(pv, pq) - kids(T->var[node], T->cut[node]);
          else {
            const uint32_t J = I | (1u << node);
            lr = p.lp[dep] - p.l1p[dep] + kids(pv, pq)
               + log_death(__popc(leaves_of(J) & kGrowMask), __popc(nogs_of(J))) - log_birth(n_grow, n_nog);
          }
        }
      } else {
        const uint32_t J = I & ~(1u << node);
        lr = -(p.lp[dep] - p.l1p[dep] + kids(T->var[node], T->cut[node]))
           + log_birth(__popc(leaves_of(J) & kGrowMask), __popc(nogs_of(J))) - log_death(n_grow, n_nog);
      }
      const uint32_t tm = move == 1 ? 1u << node : move == 3 ? 3u << uL : 0u;
      const uint8_t* bv = bin + (size_t)pv * p.N_max;
      __syncwarp();

      // ---- pass 1
      int nl = 0;
      float sl = 0.0f;
      for (int i = lane; i < N; i += kW) {
        const uint32_t l = lf[i];
        const float ri = R[i] + s_mu[l];
        R[i] = ri;
        s_acc[__popc(lv & ((1u << l) - 1u))][lane] += ri;
        if (tm) {
          const int in = (tm >> l) & (uint32_t)(bv[i] <= pq);
          nl += in;
          sl += in ? ri : 0.0f;
        }
      }
      {
        uint32_t x = lv;
        for (int k = 0; k < L; ++k, x &= x - 1u) {
          const float s = wsum(s_acc[k][lane]);
          if (lane == 0) s_sum[__ffs(x) - 1] = s;
        }
      }
      __syncwarp();

      // ---- accept or reject
      const float lu = logf(u.unif());
      bool acc = false;
      if (move == 2) {
        const float na = s_n[uL], nb = s_n[uR], sa = s_sum[uL], sb = s_sum[uR];
        acc = lu < lr + leaf_ll(na + nb, sa + sb, tau, s2) - leaf_ll(na, sa, tau, s2) - leaf_ll(nb, sb, tau, s2);
        __syncwarp();
        if (acc) {
          I &= ~(1u << node);
          if (lane == 0) { s_n[node] = (uint16_t)(na + nb); s_sum[node] = sa + sb; }
        }
      } else if (move) {
        nl = wsum(nl);
        sl = wsum(sl);
        int nt; float st, old;
        if (move == 1) {
          nt = s_n[node]; st = s_sum[node];
          old = leaf_ll((float)nt, st, tau, s2);
        } else {
          nt = s_n[uL] + s_n[uR]; st = s_sum[uL] + s_sum[uR];
          old = leaf_ll(s_n[uL], s_sum[uL], tau, s2) + leaf_ll(s_n[uR], s_sum[uR], tau, s2);
        }
        acc = nl >= p.min_leaf && nt - nl >= p.min_leaf &&
              lu < lr + leaf_ll((float)nl, sl, tau, s2) + leaf_ll((float)(nt - nl), st - sl, tau, s2) - old;
        __syncwarp();
        if (acc) {
          I |= 1u << node;
          if (lane == 0) {
            s_n[uL] = (uint16_t)nl; s_n[uR] = (uint16_t)(nt - nl);
            s_sum[uL] = sl; s_sum[uR] = st - sl;
            T->var[node] = (uint8_t)pv; T->cut[node] = (uint8_t)pq;
          }
        }
      }
      if (acc) { n_acc += it >= p.n_warm; if (lane == 0) T->I = I; }
      __syncwarp();

      // ---- leaf values: lane k draws the value of node k
      const uint32_t lv2 = leaves_of(I);
      if (it >= p.n_warm) n_leaf += __popc(lv2);
      if ((lv2 >> lane) & 1u) {
        const float v = tau * s2 / (s2 + (float)s_n[lane] * tau);
        const float mu = v / s2 * s_sum[lane] + sqrtf(v) * r.normal();
        s_mu[lane] = mu;
        T->mu[lane] = mu;
      }
      if (acc && lane < kNodes) T->n[lane] = s_n[lane];
      __syncwarp();

      // ---- pass 2
      if (!acc) {
        for (int i = lane; i < N; i += kW) R[i] -= s_mu[lf[i]];
      } else if (move == 2) {
        for (int i = lane; i < N; i += kW) {
          int l = lf[i];
          if (l == uL || l == uR) { l = node; lf[i] = (uint8_t)l; }
          R[i] -= s_mu[l];
        }
      } else {
        for (int i = lane; i < N; i += kW) {
          int l = lf[i];
          if ((tm >> l) & 1u) { l = bv[i] <= pq ? uL : uR; lf[i] = (uint8_t)l; }
          R[i] -= s_mu[l];
        }
      }
      __syncwarp();
    }

    if (!p.probit) {
      float ss = 0.0f;
      for (int i = lane; i < N; i += kW) ss += R[i] * R[i];
      ss = wsum(ss);
      s2 = 0.5f * (p.nu * D.lambda[b] + ss) / u.gamma(0.5f * (p.nu + (float)N));
    }

    // ---- output
    const int k = it - p.n_warm;
    if (k >= 0 && k % p.thin == 0 && k / p.thin < p.n_post) {
      const int s = k / p.thin, half = s >= p.n_post / 2;
      float* o1 = D.sum + ((size_t)c * 2 + half) * W;
      float* o2 = D.ssq + ((size_t)c * 2 + half) * W;
      float* oe = D.exc + (size_t)c * W;
      float* od = D.draws ? D.draws + ((size_t)c * p.n_post + s) * W : nullptr;
      if (lane == 0) D.sig[(size_t)c * p.n_post + s] = sqrtf(s2);
      const float thr = p.has_exc ? D.thr[b] : 0.0f;
      auto put = [&](int j, float f) {
        if (p.has_exc && f >= thr) oe[j] += 1.0f;
        const float x = p.probit ? 0.5f * erfcf(-f * 0.70710678118f) : f;
        o1[j] += x; o2[j] += x * x;
        if (od) od[j] = x;
      };
      const float* tg = p.probit ? gz : y;
      for (int i = lane; i < N; i += kW) put(i, tg[i] - R[i]);
      const uint8_t* bg = D.binG + (size_t)b * p.P * p.G;
      for (int g = lane; g < p.G; g += kW) {
        float f = 0.0f;
        for (int t = 0; t < p.m; ++t) {
          const Tree* T = trees + t;
          const uint32_t I = T->I;
          int q = 0;
          while ((I >> q) & 1u) q = 2 * q + 1 + (bg[(size_t)T->var[q] * p.G + g] > T->cut[q]);
          f += T->mu[q];
        }
        put(p.N_max + g, f);
      }
    }
  }
  for (int i = lane; i < N; i += kW) gR[i] = R[i];
  if (lane == 0) { D.s2[c] = s2; D.acc[2 * c] += n_acc; D.acc[2 * c + 1] += n_leaf; }
}

// ---- host --------------------------------------------------------------------
struct Host {
  Par p;
  const int* N;
  std::vector<uint8_t> bin, binG, nc;
  std::vector<float> y, lambda, thr;
  std::vector<uint64_t> seed;
  std::vector<float> s2;
  const double *loc, *scl;
  double *mean, *sd, *exc, *rhat, *sig, *draws, *info;
};

// Cut points: n_cut equally spaced ones between the smallest and the largest value,
// as in dbarts, however few distinct values there are. Values up to a cut point go
// left: bin(x) = number of cut points below x.
void make_bins(const double* x, int n, const double* xg, int g, int n_cut, uint8_t* bin, uint8_t* bing,
               uint8_t* nc, std::vector<double>& tmp, std::vector<double>& cuts) {
  tmp.assign(x, x + n);
  std::sort(tmp.begin(), tmp.end());
  tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
  cuts.clear();
  const int k = (int)tmp.size();
  if (k > 1) for (int i = 1; i <= n_cut; ++i) cuts.push_back(tmp[0] + (tmp[k - 1] - tmp[0]) * i / (n_cut + 1.0));
  *nc = (uint8_t)cuts.size();
  auto f = [&](double v) { return (uint8_t)(std::lower_bound(cuts.begin(), cuts.end(), v) - cuts.begin()); };
  for (int i = 0; i < n; ++i) bin[i] = f(x[i]);
  for (int i = 0; i < g; ++i) bing[i] = f(xg[i]);
}

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
  err = std::string("GPU ") + std::to_string(dev) + ": " + cudaGetErrorString(e_) + " (line " + std::to_string(__LINE__) + ")"; \
  return false; } } while (0)

struct Pool {  // frees everything on every path
  std::vector<void*> v;
  ~Pool() { for (void* q : v) cudaFree(q); }
};

// Datasets [b0, b1) on one GPU.
bool run_part(const Host& h, int dev, int b0, int b1, std::string& err, double& launch_iters) {
  const Par& p0 = h.p;
  Par p = p0;
  p.B = b1 - b0;
  const size_t C = (size_t)p.B * p.n_chains, W = (size_t)p.N_max + p.G, NM = p.N_max;
  Pool pool;
  Dev D;
  std::memset(&D, 0, sizeof D);
#define NEW(ptr, T, n) do { void* q_ = nullptr; CK(cudaMalloc(&q_, std::max<size_t>(1, (n)) * sizeof(T))); pool.v.push_back(q_); ptr = (T*)q_; } while (0)
#define UP(field, T, src, n) do { T* q2_; NEW(q2_, T, n); if ((n) > 0) CK(cudaMemcpy(q2_, src, (n) * sizeof(T), cudaMemcpyHostToDevice)); field = q2_; } while (0)
  UP(D.N, int, h.N + b0, (size_t)p.B);
  UP(D.bin, uint8_t, h.bin.data() + (size_t)b0 * p.P * NM, (size_t)p.B * p.P * NM);
  UP(D.binG, uint8_t, h.binG.data() + (size_t)b0 * p.P * p.G, (size_t)p.B * p.P * p.G);
  UP(D.nc, uint8_t, h.nc.data() + (size_t)b0 * p.P, (size_t)p.B * p.P);
  UP(D.y, float, h.y.data() + (size_t)b0 * NM, (size_t)p.B * NM);
  UP(D.lambda, float, h.lambda.data() + b0, (size_t)p.B);
  UP(D.thr, float, h.thr.data() + b0, (size_t)p.B);
  UP(D.seed, uint64_t, h.seed.data() + (size_t)b0 * p.n_chains, C);
  NEW(D.leaf, uint8_t, C * p.m * NM);
  CK(cudaMemset(D.leaf, 0, C * p.m * NM));
  NEW(D.sum, float, C * 2 * W); CK(cudaMemset(D.sum, 0, C * 2 * W * sizeof(float)));
  NEW(D.ssq, float, C * 2 * W); CK(cudaMemset(D.ssq, 0, C * 2 * W * sizeof(float)));
  NEW(D.exc, float, C * W); CK(cudaMemset(D.exc, 0, C * W * sizeof(float)));
  NEW(D.sig, float, C * p.n_post);
  NEW(D.acc, uint32_t, C * 2); CK(cudaMemset(D.acc, 0, C * 2 * sizeof(uint32_t)));
  if (h.draws) NEW(D.draws, float, C * p.n_post * W);
  {
    std::vector<Tree> t0(p.m);
    std::memset(t0.data(), 0, sizeof(Tree) * p.m);
    std::vector<Tree> tr(C * p.m);
    std::vector<float> r0(C * NM), s0(C);
    for (size_t c = 0; c < C; ++c) {
      const int b = b0 + (int)(c / p.n_chains);
      for (int t = 0; t < p.m; ++t) { tr[c * p.m + t] = t0[t]; tr[c * p.m + t].n[0] = (uint16_t)h.N[b]; }
      // binary: z = R = 0, that is f = 0; the first step draws z
      if (!p.probit) std::memcpy(&r0[c * NM], &h.y[(size_t)b * NM], NM * sizeof(float));
      s0[c] = h.s2[b];
    }
    UP(D.tree, Tree, tr.data(), C * p.m);
    UP(D.R, float, r0.data(), C * NM);
    UP(D.s2, float, s0.data(), C);
    if (p.probit) UP(D.z, float, r0.data(), C * NM);
  }

  // Short launches keep the display responsive and stay below the Windows
  // watchdog limit. Results do not depend on where the launches are cut.
  const int total = p.n_warm + p.n_post * p.thin;
  int it = 0;
  double step = launch_iters > 0 ? launch_iters : 2;
  while (it < total) {
    const int k = std::min(total - it, std::max(1, (int)step));
    const auto t0 = std::chrono::steady_clock::now();
    bart_kernel<<<(unsigned)C, kW, NM * sizeof(float)>>>(p, D, 0, it, it + k);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    it += k;
    step = std::min(4.0 * step + 1, std::max(1.0, k * 300.0 / std::max(ms, 0.01)));
  }

  std::vector<float> s1(C * 2 * W), s2(C * 2 * W), ex(C * W), sg(C * p.n_post);
  std::vector<uint32_t> ac(C * 2);
  CK(cudaMemcpy(s1.data(), D.sum, s1.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(s2.data(), D.ssq, s2.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ex.data(), D.exc, ex.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(sg.data(), D.sig, sg.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ac.data(), D.acc, ac.size() * 4, cudaMemcpyDeviceToHost));
  const int h1 = p.n_post / 2, h2 = p.n_post - h1, S = p.n_post * p.n_chains;
  for (int b = 0; b < p.B; ++b) {
    const double lo = h.loc[b0 + b], sc = h.scl[b0 + b];
    double a = 0, l = 0;
    for (int c = 0; c < p.n_chains; ++c) {
      const size_t cc = (size_t)b * p.n_chains + c;
      a += ac[2 * cc]; l += ac[2 * cc + 1];
      for (int s = 0; s < p.n_post; ++s)
        h.sig[((size_t)(b0 + b) * p.n_chains + c) * p.n_post + s] = p.probit ? 1.0 : sg[cc * p.n_post + s] * sc;
    }
    const double nu = (double)p.n_chains * (total - p.n_warm) * p.m;
    h.info[2 * (b0 + b)] = a / nu;
    h.info[2 * (b0 + b) + 1] = l / nu;
    for (size_t j = 0; j < W; ++j) {
      const size_t o = (size_t)(b0 + b) * W + j;
      if (j < NM && (int)j >= h.N[b0 + b]) { h.mean[o] = h.sd[o] = h.exc[o] = h.rhat[o] = NAN; continue; }
      double t1 = 0, t2 = 0, e = 0, mm = 0, mv = 0, m2 = 0;
      int k = 0;
      for (int c = 0; c < p.n_chains; ++c) {
        const size_t cc = (size_t)b * p.n_chains + c;
        e += ex[cc * W + j];
        for (int q = 0; q < 2; ++q) {
          const int n = q ? h2 : h1;
          if (n < 1) continue;
          const double x = s1[(cc * 2 + q) * W + j], y = s2[(cc * 2 + q) * W + j];
          t1 += x; t2 += y;
          if (n > 1) { const double m = x / n; mm += m; m2 += m * m; mv += std::max(0.0, (y - n * m * m) / (n - 1)); ++k; }
        }
      }
      const double m = t1 / S;
      h.mean[o] = lo + sc * m;
      h.sd[o] = S > 1 ? sc * std::sqrt(std::max(0.0, (t2 - S * m * m) / (S - 1))) : NAN;
      h.exc[o] = e / S;
      if (k > 1 && mv > 0) {
        const double w = mv / k, bb = std::max(0.0, (m2 - mm * mm / k) / (k - 1)), n = 0.5 * p.n_post;
        h.rhat[o] = std::sqrt((n - 1) / n + bb / w);
      } else h.rhat[o] = NAN;
    }
  }
  if (h.draws) {
    std::vector<float> dr(C * p.n_post * W);
    CK(cudaMemcpy(dr.data(), D.draws, dr.size() * 4, cudaMemcpyDeviceToHost));
    double* out = h.draws + (size_t)b0 * p.n_chains * p.n_post * W;
    for (size_t c = 0; c < C; ++c) {
      const double lo = h.loc[b0 + c / p.n_chains], sc = h.scl[b0 + c / p.n_chains];
      const int n = h.N[b0 + c / p.n_chains];
      for (int s = 0; s < p.n_post; ++s) for (size_t j = 0; j < W; ++j) {
        const size_t o = (c * p.n_post + s) * W + j;
        out[o] = (j < NM && (int)j >= n) ? NAN : lo + sc * dr[o];
      }
    }
  }
  launch_iters = step;
  return true;
}

// All datasets of one GPU, in parts that fit into its memory.
bool run_device(const Host& h, int dev, int b0, int b1, std::string& err) {
  CK(cudaSetDevice(dev));
  const Par& p = h.p;
  size_t fr = 0, tot = 0;
  CK(cudaMemGetInfo(&fr, &tot));
  const double W = p.N_max + p.G;
  const double per = p.n_chains * ((double)p.m * (sizeof(Tree) + p.N_max) + 24.0 * W + 8.0 * p.N_max + 8.0 * p.n_post +
                                   (h.draws ? 4.0 * W * p.n_post : 0.0)) + 5.0 * p.P * W;
  const int k = std::max(1, (int)std::min(1e6, 0.8 * (double)fr / per));
  double it = 0;
  for (int b = b0; b < b1; b += k)
    if (!run_part(h, dev, b, std::min(b1, b + k), err, it)) return false;
  return true;
}

}  // namespace

// ip: B, chains, N_max, G, P, trees, probit, warmup, post, thin, min_leaf,
//     has_theta, return_draws, n_cut, n_devices
// dp: prior sd of a leaf value, nu, base, power
BART_EXPORT void brmscuda_bart_run(
    const int* ip, const double* dp, const int* N, const double* X, const double* XG, const double* y,
    const double* loc, const double* scl, const double* lambda, const double* s2, const double* thr,
    const int* seeds, const int* devices, const double* weights,
    double* mean, double* sd, double* exc, double* rhat, double* sig, double* draws, double* info,
    double* ms, int* status, char** msg) {
  const auto t0 = std::chrono::steady_clock::now();
  Host h;
  Par& p = h.p;
  p.B = ip[0]; p.n_chains = ip[1]; p.N_max = ip[2]; p.G = ip[3]; p.P = ip[4]; p.m = ip[5]; p.probit = ip[6];
  p.n_warm = ip[7]; p.n_post = ip[8]; p.thin = ip[9]; p.min_leaf = ip[10]; p.has_exc = ip[11];
  const int n_cut = ip[13], n_dev = ip[14];
  p.tau = (float)(dp[0] * dp[0]); p.nu = (float)dp[1];
  for (int d = 0; d <= kDepth; ++d) {
    const double q = d < kDepth ? dp[2] * std::pow(1.0 + d, -dp[3]) : 0.0;
    p.lp[d] = q > 0 ? (float)std::log(q) : -INFINITY;
    p.l1p[d] = (float)std::log1p(-q);
  }
  const size_t B = p.B, NM = p.N_max, P = p.P, G = p.G;
  h.N = N; h.loc = loc; h.scl = scl;
  h.mean = mean; h.sd = sd; h.exc = exc; h.rhat = rhat; h.sig = sig; h.draws = ip[12] ? draws : nullptr; h.info = info;
  h.bin.assign(B * P * NM, 0); h.binG.assign(B * P * G, 0); h.nc.assign(B * P, 0);
  h.y.assign(y, y + B * NM); h.lambda.assign(lambda, lambda + B); h.thr.assign(thr, thr + B); h.s2.assign(s2, s2 + B);
  h.seed.resize(B * p.n_chains);
  for (size_t b = 0; b < B; ++b) for (int c = 0; c < p.n_chains; ++c)
    h.seed[b * p.n_chains + c] = ((uint64_t)(uint32_t)seeds[b] << 20) + (uint64_t)c;
  {
    const int nt = std::max(1, (int)std::min<size_t>(std::thread::hardware_concurrency(), B / 8 + 1));
    std::vector<std::thread> th;
    for (int w = 0; w < nt; ++w) th.emplace_back([&, w]() {
      std::vector<double> a, c;
      for (size_t b = w; b < B; b += nt) for (size_t v = 0; v < P; ++v)
        make_bins(X + (b * P + v) * NM, N[b], XG + (b * P + v) * G, (int)G, n_cut, &h.bin[(b * P + v) * NM],
                  G ? &h.binG[(b * P + v) * G] : nullptr, &h.nc[b * P + v], a, c);
    });
    for (auto& x : th) x.join();
  }
  std::vector<int> cut(n_dev + 1, 0);
  double tot = 0, acc = 0;
  for (int d = 0; d < n_dev; ++d) tot += weights[d];
  for (int d = 0; d < n_dev; ++d) { acc += weights[d]; cut[d + 1] = d == n_dev - 1 ? (int)B : (int)std::lround(B * acc / tot); }
  std::vector<std::string> err(n_dev);
  std::vector<int> ok(n_dev, 1);
  std::vector<std::thread> th;
  for (int d = 0; d < n_dev; ++d) th.emplace_back([&, d]() {
    if (cut[d + 1] > cut[d]) {
      const auto t1 = std::chrono::steady_clock::now();
      try { ok[d] = run_device(h, devices[d], cut[d], cut[d + 1], err[d]); }
      catch (const std::exception& e) { ok[d] = 0; err[d] = e.what(); }
      ms[1 + d] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    }
  });
  for (auto& x : th) x.join();
  *status = 0;
  for (int d = 0; d < n_dev; ++d) if (!ok[d]) { *status = 1; std::snprintf(msg[0], 250, "%s", err[d].c_str()); }
  ms[0] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
