// ==============================================================================
// brmscuda_map_linear.cuh -- Bernoulli-logit models that are linear in smooths
// and population-level effects: eta = X beta + sum_k s_k Z_k z_k, z ~ N(0, I)
//
// They are sampled in coordinates in which the posterior is close to N(0, I):
//   smooth coefficients  T_e = s_k z_e,  z_e = c (w_e + g_e sqrt(h)),
//                        c^2 = 1 / (1 + s_k^2 d_e),  h = 1 - c^2
//   population level     beta = m0 + A b - C T
//   scales               log s_k = map_k(t_k), a monotone cubic spline
// d, g, C, A, m0 and the maps come from a Laplace fit on the host
// (brmscuda_map_host.cpp). They are fixed numbers and the log Jacobian is part of
// the density, so the target is exact whatever their values are.
//
// Constants of a dataset (`aux`):
//   head[HEAD] | a record per position e of T | maps | rotations V
//   record of a smooth coefficient: d, g, C[0..P-1][e]
//   record of a population-level position: 0, 0, -A[0..P-1][j]
// ==============================================================================
#ifndef BRMSCUDA_MAP_LINEAR_CUH_
#define BRMSCUDA_MAP_LINEAR_CUH_

#include "brmscuda_map_nuts.cuh"
#include "brmscuda_map_prior.cuh"

namespace brmscuda_map {

constexpr int MAP_SEG = 96;   // segments of a scale map, on t in [-6, 6]
constexpr int W_AT = 4;       // weights of a draw: [constant, 0, 0, 0 | coefficients]

struct Whitened { float c, z, dz, h, c2; };   // dz = dz / d log(s)
MAP_FI Whitened whiten(float w, float s, float d, float g) {
  Whitened r;
  const float a = s * s * d;
  r.c2 = __frcp_rn(1.0f + a);
  r.c = sqrtf(r.c2);
  r.h = a * r.c2;
  const float gs = g * sqrtf(r.h);
  r.z = r.c * (w + gs);
  r.dz = fmaf(r.c * gs, r.c2, -(r.h * r.z));
  return r;
}
// y = map(t) with its first two derivatives; linear beyond the ends.
MAP_FI void scale_map(const float* seg, float t, float& y, float& dy, float& d2y) {
  constexpr float H = 12.0f / MAP_SEG;
  int i = (int)floorf((t + 6.0f) * (MAP_SEG / 12.0f));
  i = i < 0 ? 0 : i >= MAP_SEG ? MAP_SEG - 1 : i;
  const float4 c = reinterpret_cast<const float4*>(seg)[i];
  float d = t - (-6.0f + i * H);
  const float x = d < 0.0f ? d : d > H ? d - H : 0.0f;
  d -= x;
  dy = fmaf(d, fmaf(3.0f * d, c.w, 2.0f * c.z), c.y);
  d2y = x != 0.0f ? 0.0f : fmaf(6.0f * d, c.w, 2.0f * c.z);
  y = fmaf(x, dy, fmaf(d, fmaf(d, fmaf(d, c.w, c.z), c.y), c.x));
}

// ---- layouts: where the coefficients sit in T, and the design ------------------
//
// Config is generated from the model (R/mapped.R):
//   P, M, Q               population-level effects (first: intercept), smooth
//                         coefficients, scales
//   prior_b(i, x, d), prior_s(k, x, d)
//   out_fixed(i), out_scale(k), out_smooth(e)   places in the natural draws

// Dense design, columns [Z_1 .. Z_Q (rotated within their blocks) | X].
//   Config: block(e), block_at(k), block_size(k), block_v(k), NV
template <class C_> struct Dense {
  using C = C_;
  static constexpr int P = C::P, M = C::M, Q = C::Q, HEAD = (P + 3) / 4 * 4, NV = C::NV;
  static constexpr int NT = M + P - 1, W1 = NT, W2 = 0;
  using S = Shape<NT, 0, 1>;
  MAP_HD static constexpr int block(int e) { return e < M ? C::block(e) : -1; }
  static MAP_FI float load(const float*, const float* be, float* T, int lane) {
    if (lane < P - 1) T[M + lane] = be[1 + lane];
    return be[0];
  }
  // Prior of beta and the derivative with respect to beta, the same on every lane.
  static MAP_FI float fixed(const float*, const float* be, float ds, const float* G, float* gb) {
    float l = C::prior_b(0, be[0], gb[0]);
    gb[0] += ds;
    MAP_UNROLL for (int i = 1; i < P; ++i) { l += C::prior_b(i, be[i], gb[i]); gb[i] += G[M + i - 1]; }
    return l;
  }
  // s_k z in the natural basis
  static MAP_FI float smooth(const float* V, const float* T, int i) {
    const int k = C::block(i), a = C::block_at(k), m = C::block_size(k);
    const float* v = V + C::block_v(k) + (i - a) * m;
    float x = 0.0f;
    for (int j = 0; j < m; ++j) x = fmaf(v[j], T[a + j], x);
    return x;
  }
  static MAP_FI void natural(const float* V, const float* T, const float* s, int lane, float* o) {
    for (int e = lane; e < M; e += WARP) o[C::out_smooth(e)] = smooth(V, T, e) / s[C::block(e)];
  }
  // weights of the columns [X | Z_1 .. Z_Q]
  static MAP_FI void weights(const float* V, const float* T, const float* be, int lane, float* w) {
    if (lane < P - 1) w[lane] = be[1 + lane];
    for (int e = lane; e < M; e += WARP) w[P - 1 + e] = smooth(V, T, e);
  }
};

// One t2() of two covariates: eta = b0 + u' T v. The last two rows and columns of
// T belong to the null spaces of the margins; the four coefficients where they
// meet are the population-level part A bs.
//   head: m0[4] | A[4][3].   Config: K1, K2, J
template <class C_> struct Tensor {
  using C = C_;
  static constexpr int K1 = C::K1, K2 = C::K2, R1 = K1 - 2, R2 = K2 - 2;
  static constexpr int P = 4, M = K1 * K2 - 4, Q = 3, HEAD = 16, NV = 0;
  static constexpr int K2P = (K2 + C::J - 1) / C::J * C::J, NT = K1 * K2P, POS = K1 * K2, W1 = K1, W2 = K2;
  static constexpr int LDW = (K1 + 3) / 4 * 4;   // distance of the columns of T in the weights
  using S = Shape<K1, K2P, C::J>;
  MAP_HD static constexpr int block(int e) {
    return e % K1 < R1 ? (e / K1 < R2 ? 0 : 1) : (e / K1 < R2 ? 2 : -1);
  }
  MAP_HD static constexpr int null_at(int l) { return (R2 + (l >> 1)) * K1 + R1 + (l & 1); }
  static MAP_FI float load(const float* head, const float* be, float* T, int lane) {
    const float* A = head + 4;
    if (lane < 4) T[null_at(lane)] = fmaf(A[3 * lane], be[1], fmaf(A[3 * lane + 1], be[2], A[3 * lane + 2] * be[3]));
    return be[0];
  }
  static MAP_FI float fixed(const float* head, const float* be, float ds, const float* G, float* gb) {
    const float* A = head + 4;
    float l = C::prior_b(0, be[0], gb[0]);
    gb[0] += ds;
    MAP_UNROLL for (int i = 0; i < 3; ++i) {
      l += C::prior_b(1 + i, be[1 + i], gb[1 + i]);
      MAP_UNROLL for (int m = 0; m < 4; ++m) gb[1 + i] = fmaf(A[3 * m + i], G[null_at(m)], gb[1 + i]);
    }
    return l;
  }
  // Order of the coefficients in brms: range x range, null space of the second
  // margin, null space of the first (varies fastest).
  MAP_HD static constexpr int index(int e) {
    const int i = e % K1, j = e / K1;
    return i < R1 ? j * R1 + i : R1 * R2 + 2 * R1 + j * 2 + (i - R1);
  }
  static MAP_FI void natural(const float*, const float* T, const float* s, int lane, float* o) {
    for (int e = lane; e < POS; e += WARP) if (block(e) >= 0) o[C::out_smooth(index(e))] = T[e] / s[block(e)];
  }
  static MAP_FI void weights(const float*, const float* T, const float*, int lane, float* w) {
    for (int e = lane; e < POS; e += WARP) w[e / K1 * LDW + e % K1] = T[e];
  }
};

template <class L_> struct LinearModel {
  using L = L_;
  using C = typename L::C;
  using S = typename L::S;
  static constexpr int P = L::P, M = L::M, Q = L::Q, E = P + M, D = E + Q;
  static constexpr int KD = (D + WARP - 1) / WARP, KE = (E + WARP - 1) / WARP, REC = (2 + P + 3) / 4 * 4;
  static constexpr int AUX_V = L::HEAD + E * REC + Q * MAP_SEG * 4, AUX = (AUX_V + L::NV + 3) / 4 * 4, TAB = 0;   // aligned for wide loads
  static constexpr bool CALL = false;   // see gradient_call()
  static constexpr int WORK = 0;   // bytes of shared memory output() needs besides Shared
  static constexpr int NATURAL = C::D, W1 = L::W1, W2 = L::W2;

  struct Data { int n; const float *F, *aux, *tab; };
  struct Shared { alignas(16) float T[L::NT + 4], G[L::NT + 4]; float s[Q ? Q : 1]; };
  struct Scale { int k; float dy, r2, dl; };   // what the lane of a scale needs later

  static MAP_FI void init(Shared& S, int lane) { for (int e = lane; e < L::NT + 4; e += WARP) S.T[e] = 0.0f; }
  static MAP_FI const float* record(const Data& d, int e) { return d.aux + L::HEAD + (size_t)e * REC; }

  static MAP_FI Scale scales(const Data& d, const float* q, Shared& S, int lane, float& lp, float& lj) {
    Scale r = {-1, 0, 0, 0};
    MAP_UNROLL for (int k = E / WARP; k < KD; ++k) {
      const int e = lane + WARP * k, j = e - E;
      if (j < 0 || j >= Q) continue;
      float y, d2, dp;
      scale_map(d.aux + L::HEAD + E * REC + (size_t)j * MAP_SEG * 4, q[e], y, r.dy, d2);
      const float s = expf(y);
      S.s[j] = s;
      r.k = j;
      lp += C::prior_s(j, s, dp) + y;
      lj += logf(r.dy);
      r.dl = fmaf(dp, s, 1.0f);
      r.r2 = d2 / r.dy;
    }
    return r;
  }
  // T and beta from the coordinates of the sampler; the scales must be ready.
  static MAP_FI void forward(const Data& d, const float* q, Shared& S, int lane, float (&be)[P], float& loc, float& lj) {
    float v[P], pr = 1.0f;
    MAP_UNROLL for (int l = 0; l < P; ++l) v[l] = 0.0f;
    MAP_UNROLL for (int k = 0; k < KE; ++k) {
      const int e = lane + WARP * k;
      if (e >= E) break;
      const int b = L::block(e);
      const float* R = record(d, e);
      const float4 R0 = *reinterpret_cast<const float4*>(R);
      float x = q[e];
      if (b >= 0) {
        const Whitened w = whiten(x, S.s[b], R0.x, R0.y);
        loc = fmaf(-0.5f * w.z, w.z, loc);
        pr *= w.c2;
        x = S.s[b] * w.z;
        S.T[e] = x;
      }
      if (k % 2 == 1) { lj += 0.5f * logf(pr); pr = 1.0f; }
      v[0] = fmaf(R0.z, x, v[0]);
      if (P > 1) v[1] = fmaf(R0.w, x, v[1]);
      MAP_UNROLL for (int l = 2; l < P; l += 4) {
        const float4 r = *reinterpret_cast<const float4*>(R + 2 + l);
        v[l] = fmaf(r.x, x, v[l]);
        if (l + 1 < P) v[l + 1] = fmaf(r.y, x, v[l + 1]);
        if (l + 2 < P) v[l + 2] = fmaf(r.z, x, v[l + 2]);
        if (l + 3 < P) v[l + 3] = fmaf(r.w, x, v[l + 3]);
      }
    }
    if (KE % 2 == 1 || E % WARP) lj += 0.5f * logf(pr);   // the last word is not full: some lanes end one earlier
    warp_sum(v);
    MAP_UNROLL for (int l = 0; l < P; ++l) be[l] = d.aux[l] - v[l];
  }
  static MAP_FI float logp_grad(const Data& d, const float* q, float* g, Shared& S, int lane, float& ljac) {
    float lp = 0.0f, lj = 0.0f, loc = 0.0f, be[P], gb[P];
    const Scale sc = scales(d, q, S, lane, lp, lj);
    __syncwarp();
    forward(d, q, S, lane, be, loc, lj);
    __syncwarp();
    const float t0 = L::load(d.aux, be, S.T, lane);
    __syncwarp();
    float ll, ds;
    lik_pass<typename L::S, C::OBS>(d.F, d.n, lane, S.T, t0, ll, ds, S.G);
    ds = warp_sum1(ds);
    __syncwarp();
    const float lpb = L::fixed(d.aux, be, ds, S.G, gb);
    float r[2 + Q];   // log density, log Jacobian, derivatives of the log scales
    r[0] = ll + loc + lp;
    r[1] = lj;
    MAP_UNROLL for (int j = 2; j < 2 + Q; ++j) r[j] = 0.0f;
    MAP_UNROLL for (int k = 0; k < KD; ++k) {
      const int e = lane + WARP * k;
      if (e >= E) { g[k] = 0.0f; continue; }
      const int b = L::block(e);
      const float* R = record(d, e);
      const float4 R0 = *reinterpret_cast<const float4*>(R);
      float t = b >= 0 ? S.G[e] : 0.0f;
      t = fmaf(-R0.z, gb[0], t);
      if (P > 1) t = fmaf(-R0.w, gb[1], t);
      MAP_UNROLL for (int l = 2; l < P; l += 4) {
        const float4 r4 = *reinterpret_cast<const float4*>(R + 2 + l);
        t = fmaf(-r4.x, gb[l], t);
        if (l + 1 < P) t = fmaf(-r4.y, gb[l + 1], t);
        if (l + 2 < P) t = fmaf(-r4.z, gb[l + 2], t);
        if (l + 3 < P) t = fmaf(-r4.w, gb[l + 3], t);
      }
      if (b < 0) { g[k] = t; continue; }
      const float s = S.s[b];
      const Whitened w = whiten(q[e], s, R0.x, R0.y);
      const float ze = fmaf(s, t, -w.z), rs = fmaf(t * s, w.z, fmaf(ze, w.dz, -w.h));
      g[k] = w.c * ze;
      MAP_UNROLL for (int j = 0; j < Q; ++j) if (b == j) r[2 + j] += rs;
    }
    warp_sum(r);
    ljac = r[1];
    if (Q && sc.k >= 0) {
      float v = 0.0f;
      MAP_UNROLL for (int j = 0; j < Q; ++j) if (sc.k == j) v = r[2 + j];
      const float gt = fmaf(v + sc.dl, sc.dy, sc.r2);
      MAP_UNROLL for (int k = E / WARP; k < KD; ++k) if (lane + WARP * k == E + sc.k) g[k] = gt;
    }
    return r[0] + r[1] + lpb;
  }

  // Natural (unconstrained) parameters and weights of the design, where asked for.
  // o[NATURAL] is what lp__ lacks: the density of parameters that are not sampled.
  static MAP_FI void output(const Data& d, const float* q, Shared& S, int lane, uint64_t, uint32_t, float* o, float* w, double*) {
    float lp = 0.0f, lj = 0.0f, loc = 0.0f, be[P];
    const Scale sc = scales(d, q, S, lane, lp, lj);
    __syncwarp();
    forward(d, q, S, lane, be, loc, lj);
    __syncwarp();
    const float t0 = L::load(d.aux, be, S.T, lane);
    __syncwarp();
    const float* V = d.aux + AUX_V;
    if (o) {
      if (lane < P) o[C::out_fixed(lane)] = be[lane];
      if (Q && sc.k >= 0) o[C::out_scale(sc.k)] = logf(S.s[sc.k]);
      L::natural(V, S.T, S.s, lane, o);
      if (lane == 0) o[NATURAL] = 0.0f;
    }
    if (w) {
      if (lane == 0) w[0] = t0;
      L::weights(V, S.T, be, lane, w + W_AT);
    }
  }
};

}  // namespace brmscuda_map
#endif
