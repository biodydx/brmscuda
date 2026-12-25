// ==============================================================================
// brmscuda_map_lik.cuh -- the pass over the data: log likelihood and gradient of
// a Bernoulli-logit model with eta_n = t0 + u_n' T v_n (or t0 + u_n' t)
//
// The 32 lanes of a warp are G groups of observations x J tiles of the columns
// of v. Every lane keeps its part of T and of the gradient in registers and
// works on OBS rows at a time.
//
// Row n: [s u (K1 values) | s, padding to a multiple of 4 | v (K2 values)], with
// s = 2 y - 1. The likelihood is then the sum of log(sigmoid(s eta)). Padding
// rows are zero and add log(1/2) each, a constant.
// ==============================================================================
#ifndef BRMSCUDA_MAP_LIK_CUH_
#define BRMSCUDA_MAP_LIK_CUH_

#include <cuda_runtime.h>
#include <stdint.h>

#ifndef BRMSCUDA_WARP
#define BRMSCUDA_WARP 32
#endif
#define MAP_FI __device__ __forceinline__
#define MAP_HD __host__ __device__ __forceinline__
#define MAP_UNROLL _Pragma("unroll")
#ifdef BRMSCUDA_HIP   // HIP needs the largest block size of every kernel; CUDA allows 1024 anyway
#define MAP_MAX_BLOCK(threads) __launch_bounds__(threads)
#define MAP_SHARED_MAX 64000
#else
#define MAP_MAX_BLOCK(threads)
#define MAP_SHARED_MAX 90000
#endif
#if defined(BRMSCUDA_HIP) && defined(BRMSCUDA_VGPR)   // fewer registers let more chains run at once
#define MAP_REGS __attribute__((amdgpu_num_vgpr(BRMSCUDA_VGPR)))
#else
#define MAP_REGS
#endif

namespace brmscuda_map {

constexpr int WARP = BRMSCUDA_WARP;           // lanes of a warp
constexpr unsigned ALL_LANES = 0xffffffffu;
MAP_FI float shx(float v, int o) { return __shfl_xor_sync(ALL_LANES, v, o); }

// Sums over the lanes of a warp, for M values at once.
template <int M> MAP_FI void warp_sum(float (&v)[M]) {
  MAP_UNROLL for (int o = WARP / 2; o > 0; o >>= 1) {
    MAP_UNROLL for (int m = 0; m < M; ++m) v[m] += shx(v[m], o);
  }
}
MAP_FI float warp_sum1(float v) { float a[1] = {v}; warp_sum(a); return a[0]; }

// Sums over G groups where every group ends up with AP / G of the totals: each
// round exchanges half of the values and adds.
template <int AP, int G, int O> struct GroupReduce {
  static MAP_FI void run(float* a, int lane) {
    constexpr int H = AP / 2;
    const bool up = lane & O;
    MAP_UNROLL for (int i = 0; i < H; ++i) {
      const float s = up ? a[i] : a[i + H], k = up ? a[i + H] : a[i];
      a[i] = k + shx(s, O);
    }
    GroupReduce<H, G / 2, O / 2>::run(a, lane);
  }
};
template <int AP, int O> struct GroupReduce<AP, 1, O> { static MAP_FI void run(float*, int) {} };

// N floats from a 16-byte aligned address with the widest loads.
template <int N> MAP_FI void load_vec(const float* p, float* d) {   // N = 0: nothing
  MAP_UNROLL for (int i = 0; i + 4 <= N; i += 4) {
    const float4 x = *reinterpret_cast<const float4*>(p + i);
    d[i] = x.x; d[i + 1] = x.y; d[i + 2] = x.z; d[i + 3] = x.w;
  }
  if (N % 4 >= 2) {
    const float2 x = *reinterpret_cast<const float2*>(p + N / 4 * 4);
    d[N / 4 * 4] = x.x; d[N / 4 * 4 + 1] = x.y;
  }
  if (N % 2) d[N - 1] = p[N - 1];
}

// Shape of the pass. K2 = 0: a dense design, eta = t0 + u't. LD: distance of the
// columns of T in memory.
template <int K1_, int K2_, int J_, int LD_ = K1_> struct Shape {
  static_assert(K2_ % J_ == 0, "J must divide K2");
  static constexpr int K1 = K1_, K2 = K2_, J = J_, LD = LD_;
  static constexpr int JT = K2 ? K2 / J : 1;            // columns of v per lane
  // Tiles are aligned for wide loads: first A columns of every tile, then the
  // other B. Tiles of 4 n + 3 columns are padded to 4 n + 4.
  static constexpr int A = JT % 4 == 3 && J > 1 ? JT + 1 : JT / 4 * 4;
  static constexpr int B = A > JT ? 0 : JT - A;
  static constexpr int US = (K1 + 1 + 3) / 4 * 4;       // floats of u, with the sign
  static constexpr int ROW = US + (K2 ? (J * (A + B) + 3) / 4 * 4 : 0);   // floats per row
  // Place of v_j in a row.
  MAP_HD static constexpr int v_at(int j) {
    return US + (j % JT < A ? j / JT * A + j % JT : J * A + j / JT * B + j % JT - A);
  }
};
template <class S> MAP_FI void load_tile(const float* v, int jt, float* d) {
  constexpr int A = S::A, B = S::B, N = A < S::JT ? A : S::JT;
  if (A) load_vec<N>(v + jt * A, d);
  if (B) load_vec<B>(v + S::J * A + jt * B, d + A);
}

// T[j * LD + i] is the coefficient of u_i v_j. Every lane returns 1/J of the sum
// of its group in `ll` and `dt0`, so that a sum over the warp gives the totals;
// the gradient goes to G.
template <class S, int OBS>
MAP_FI void lik_pass(const float* F, int N, int lane, const float* T, float t0,
                     float& ll, float& dt0, float* G) {
  constexpr int K1 = S::K1, J = S::J, JT = S::JT, GR = WARP / J, NT = K1 * JT;
  constexpr int AP = (NT + GR - 1) / GR * GR, CH = S::K2 ? JT : 4;
  const int jt = lane & (J - 1), g = lane / J;
  float t[NT], a[AP];
  MAP_UNROLL for (int jj = 0; jj < JT; ++jj) {
    MAP_UNROLL for (int i = 0; i < K1; ++i) t[jj * K1 + i] = T[(jt * JT + jj) * S::LD + i];
  }
  MAP_UNROLL for (int e = 0; e < AP; ++e) a[e] = 0.0f;
  float l = 0.0f, ds = 0.0f, pr = 1.0f;
  const float* row = F + (size_t)g * S::ROW;
  for (int m = 0, it = 0; m < N; m += GR * OBS, ++it, row += (size_t)(GR * OBS) * S::ROW) {
    float u[OBS][S::US], v[OBS][JT], s[OBS][CH], eta[OBS], d[OBS][JT];
    MAP_UNROLL for (int o = 0; o < OBS; ++o) {
      load_vec<K1 + 1>(row + o * GR * S::ROW, u[o]);
      if (S::K2) load_tile<S>(row + o * GR * S::ROW + S::US, jt, v[o]);
    }
    // s = T' u for the columns of this tile (dense: partial sums of u't)
    MAP_UNROLL for (int o = 0; o < OBS; ++o) MAP_UNROLL for (int h = 0; h < CH; ++h) s[o][h] = 0.0f;
    MAP_UNROLL for (int i = 0; i < K1; ++i) {
      MAP_UNROLL for (int o = 0; o < OBS; ++o) {
        MAP_UNROLL for (int jj = 0; jj < JT; ++jj) {
          const int h = S::K2 ? jj : i & 3;
          s[o][h] = fmaf(u[o][i], t[jj * K1 + i], s[o][h]);
        }
      }
    }
    MAP_UNROLL for (int o = 0; o < OBS; ++o) {
      if (S::K2) {
        eta[o] = v[o][0] * s[o][0];
        MAP_UNROLL for (int jj = 1; jj < JT; ++jj) eta[o] = fmaf(v[o][jj], s[o][jj], eta[o]);
      } else {
        eta[o] = (s[o][0] + s[o][1]) + (s[o][2] + s[o][3]);
      }
    }
    MAP_UNROLL for (int h = 1; h < J; h <<= 1) MAP_UNROLL for (int o = 0; o < OBS; ++o) eta[o] += shx(eta[o], h);
    MAP_UNROLL for (int o = 0; o < OBS; ++o) {
      // log(sigmoid(x)) = min(x, 0) + log r with r = 1 / (1 + exp(-|x|)); one log for many rows
      const float x = fmaf(u[o][K1], t0, eta[o]), ex = __expf(-fabsf(x)), r = __fdividef(1.0f, 1.0f + ex);
      const float dx = x >= 0.0f ? ex * r : r;
      l += fminf(x, 0.0f);
      pr *= r;
      ds = fmaf(u[o][K1], dx, ds);
      MAP_UNROLL for (int jj = 0; jj < JT; ++jj) d[o][jj] = S::K2 ? dx * v[o][jj] : dx;
    }
    MAP_UNROLL for (int o = 0; o < OBS; ++o) {
      MAP_UNROLL for (int i = 0; i < K1; ++i) {
        MAP_UNROLL for (int jj = 0; jj < JT; ++jj) a[jj * K1 + i] = fmaf(u[o][i], d[o][jj], a[jj * K1 + i]);
      }
    }
    if ((it & 31) == 31) { l += logf(pr); pr = 1.0f; }  // r >= 1/2, so pr cannot underflow
  }
  GroupReduce<AP, GR, WARP / 2>::run(a, lane);
  constexpr int C = AP / GR;
  MAP_UNROLL for (int c = 0; c < C; ++c) {
    const int e = g * C + c;
    if (e < NT) G[(jt * JT + e / K1) * S::LD + e % K1] = a[c];
  }
  ll = (l + logf(pr)) * (1.0f / J);
  dt0 = ds * (1.0f / J);
}

}  // namespace brmscuda_map
#endif
