// ==============================================================================
// brmscuda_map_gp.cuh -- Bernoulli-logit model with one two-dimensional Hilbert
// space GP (squared exponential, one length-scale) in reduced coordinates
//
// f = U S1(l) z S2(l) V' sd C0 l with the K sines of each covariate in U and V and
// S(l) = exp(-l^2 freq^2 / 4). The data cannot tell all K^2 coefficients apart:
// the sines of a covariate are nearly dependent over the range of the data. With
// both bases reduced to R orthonormal columns Q1, Q2,
//   f = Q1 T Q2',  T = E1(l) (lam o z) E2(l)',  lam_ij = sd C0 l D1_i(l) D2_j(l),
// where E and D (the principal axes of the reduced basis and their scales) come
// from tables in log l. Sampled are
//   z_ij = c xi_ij + m,  c^2 = 1 / (1 + lam^2 d_ij(l)),  m = lam t_ij(l) c^2
// for the pairs with i < count(j), the intercept as m0 + A b - <c1, T>, and
// log sd and log l through monotone maps. The directions of z that the likelihood
// does not depend on have their prior as posterior; output() draws them from it.
//
// Constants of a dataset
//   aux: m0, A, lo, 1 / h (table range) | pairs | c1[b][a] | maps of log sd, log l
//   tab: freq1^2, freq2^2 | per node the frames E1, E2 and t, d, log D of the pairs
//        | per node O1, O2, the directions of z that belong to the axes
// Table entries are (value, slope) for cubic Hermite interpolation.
// ==============================================================================
#ifndef BRMSCUDA_MAP_GP_CUH_
#define BRMSCUDA_MAP_GP_CUH_

#include "brmscuda_map_linear.cuh"

namespace brmscuda_map {

// Config: R, count(j), KB (sines per covariate), J, OBS, NODES, prior_b(i, x, d),
//   prior_sd(x, d), prior_ls(x, d), OUT_B, OUT_SD, OUT_LS, OUT_Z (natural draws), D
template <class C_> struct GpModel {
  using C = C_;
  static constexpr int R = C::R, KB = C::KB, LD = (R + 3) / 4 * 4, NODES = C::NODES;
  using S = brmscuda_map::Shape<R, R, C::J, LD>;
  MAP_HD static constexpr int count(int j) { return C::count(j); }
  MAP_HD static constexpr int pairs(int j) { return j == R ? 0 : count(j) + pairs(j + 1); }
  static constexpr int L = pairs(0), D = L + 3, K = (D + WARP - 1) / WARP, KP = (L + WARP - 1) / WARP, RR = R * R, KE = (RR + WARP - 1) / WARP;
  static constexpr int AUX_C1 = 4 + (L + 3) / 4 * 4, AUX_MAP = AUX_C1 + R * LD, AUX = AUX_MAP + 2 * MAP_SEG * 4;
  static constexpr int THEAD = (2 * KB + 3) / 4 * 4, NODE = 4 * RR + 4 * L + (2 * L + 3) / 4 * 4, ONODE = 4 * R * KB;
  static constexpr int TAB_O = THEAD + NODES * NODE, TAB = TAB_O + NODES * ONODE;
  static constexpr bool CALL = false;   // see gradient_call()
  static constexpr int WORK = 0;   // bytes of shared memory output() needs besides Shared
  static constexpr int NATURAL = C::D, W1 = KB, W2 = KB, LDW = (KB + 3) / 4 * 4;
  static constexpr float LOG_C0 = 0.918938533f;   // log sqrt(2 pi)

  struct Data { int n; const float *F, *aux, *tab; };
  struct Shared {
    alignas(16) float E1[R * LD], E1T[R * LD], F1T[R * LD], E2[R * LD], E2T[R * LD], F2T[R * LD];
    float u[R * LD], V[R * LD], T[R * LD], G[R * LD], X[R * LD], log_sd, log_ls;
  };

  // The pair of position m among those that are not sampled.
  MAP_HD static int dropped(int m) {
    for (int j = 0; j < R; ++j) {
      const int c = count(j);
      if (m < R - c) return (c + m) | j << 8;
      m -= R - c;
    }
    return 0;
  }
  static MAP_FI void init(Shared& S, int lane) {
    for (int e = L + lane; e < RR; e += WARP) { const int ij = dropped(e - L); S.u[(ij & 255) * LD + (ij >> 8)] = 0.0f; }
  }

  struct Node { int i; float a0, a1, a2, a3, b0, b1, b2, b3; };   // value = a . (y0, s0, y1, s1); b: d / d log l
  static MAP_FI Node node(const Data& d, float ll) {
    Node n;
    const float ih = d.aux[3], x = (ll - d.aux[2]) * ih;
    int i = (int)floorf(x);
    i = i < 0 ? 0 : i > NODES - 2 ? NODES - 2 : i;
    float u = x - i;
    const float k = u >= 0.0f && u <= 1.0f ? ih : 0.0f;   // constant outside the table
    u = u < 0.0f ? 0.0f : u > 1.0f ? 1.0f : u;
    const float v = 1.0f - u;
    n.i = i;
    n.a0 = v * v * (1.0f + 2.0f * u); n.a1 = u * v * v; n.a2 = u * u * (1.0f + 2.0f * v); n.a3 = -u * u * v;
    n.b0 = -6.0f * u * v * k; n.b2 = -n.b0; n.b1 = v * (v - 2.0f * u) * k; n.b3 = u * (u - 2.0f * v) * k;
    return n;
  }
  struct Value { float x, dx; };
  static MAP_FI Value hermite(const Node& n, float y0, float s0, float y1, float s1) {
    Value r;
    r.x = fmaf(n.a0, y0, fmaf(n.a1, s0, fmaf(n.a2, y1, n.a3 * s1)));
    r.dx = fmaf(n.b0, y0, fmaf(n.b1, s0, fmaf(n.b2, y1, n.b3 * s1)));
    return r;
  }

  struct Scale { float dy, r2, dl; };
  static MAP_FI Scale scale(const float* map, float t, bool is_sd, float& y, float& lp, float& lj) {
    Scale r;
    float d2, dp;
    scale_map(map, t, y, r.dy, d2);
    const float s = expf(y);
    lp += (is_sd ? C::prior_sd(s, dp) : C::prior_ls(s, dp)) + y;
    lj += logf(r.dy);
    r.dl = fmaf(dp, s, 1.0f);
    r.r2 = d2 / r.dy;
    return r;
  }
  static MAP_FI Scale scales(const Data& d, const float* q, Shared& S, int lane, float& lp, float& lj) {
    Scale r = {0, 0, 0};
    if (lane == (L + 1) % WARP) r = scale(d.aux + AUX_MAP, q[L + 1], true, S.log_sd, lp, lj);
    if (lane == (L + 2) % WARP) r = scale(d.aux + AUX_MAP + MAP_SEG * 4, q[L + 2], false, S.log_ls, lp, lj);
    return r;
  }

  struct Pair { int i, j; float lam, dld, c, z, dzs, dzl, hs, hl; };   // hs, hl: derivatives of log c
  static MAP_FI Pair pair(const Data& d, const Node& n, const float* t0, const float* t1, int e, float xi, float lsc) {
    Pair w;
    const int ij = reinterpret_cast<const int*>(d.aux + 4)[e];
    w.i = ij & 255;
    w.j = ij >> 8;
    const float4 a = reinterpret_cast<const float4*>(t0 + 4 * RR)[e], b = reinterpret_cast<const float4*>(t1 + 4 * RR)[e];
    const float2 g = reinterpret_cast<const float2*>(t0 + 4 * RR + 4 * L)[e], h = reinterpret_cast<const float2*>(t1 + 4 * RR + 4 * L)[e];
    const Value t = hermite(n, a.x, a.y, b.x, b.y), dd = hermite(n, a.z, a.w, b.z, b.w), l = hermite(n, g.x, g.y, h.x, h.y);
    w.lam = expf(lsc + l.x);
    w.dld = 1.0f + l.dx;
    const float l2 = w.lam * w.lam, A = l2 * dd.x, c2 = __frcp_rn(1.0f + A), hh = A * c2, m = w.lam * t.x * c2;
    w.c = sqrtf(c2);
    const float cx = w.c * xi;
    w.z = cx + m;
    w.hs = -hh;
    w.dzs = fmaf(m, 1.0f - 2.0f * hh, -(hh * cx));
    const float dc2 = -(2.0f * hh * w.dld + l2 * dd.dx * c2);
    w.hl = 0.5f * dc2;
    w.dzl = fmaf(w.hl, cx, fmaf(m, w.dld + dc2, w.lam * t.dx * c2));
    return w;
  }
  template <int N> static MAP_FI float dot(const float* a, const float* b) {
    float s = 0.0f;
    MAP_UNROLL for (int i = 0; i < N; ++i) s = fmaf(a[i], b[i], s);
    return s;
  }

  static MAP_FI float logp_grad(const Data& d, const float* q, float* g, Shared& S, int lane, float& ljac) {
    float lp = 0.0f, lj = 0.0f, loc = 0.0f;
    const Scale sc = scales(d, q, S, lane, lp, lj);
    __syncwarp();
    const float lsc = S.log_sd + S.log_ls + LOG_C0;
    const Node n = node(d, S.log_ls);
    const float *t0 = d.tab + THEAD + (size_t)n.i * NODE, *t1 = t0 + NODE;
    // frames of both covariates and their derivatives
    MAP_UNROLL for (int k = 0; k < KE; ++k) {
      const int f = lane + WARP * k;
      if (f >= RR) break;
      const float4 a = reinterpret_cast<const float4*>(t0)[f], b = reinterpret_cast<const float4*>(t1)[f];
      MAP_UNROLL for (int h = 0; h < 2; ++h) {
        const int m = 2 * f + h, r = m % RR, i = r / R, c = r % R;
        const Value v = h ? hermite(n, a.z, a.w, b.z, b.w) : hermite(n, a.x, a.y, b.x, b.y);
        if (m < RR) { S.E1[c * LD + i] = v.x; S.E1T[i * LD + c] = v.x; S.F1T[i * LD + c] = v.dx; }
        else { S.E2[c * LD + i] = v.x; S.E2T[i * LD + c] = v.x; S.F2T[i * LD + c] = v.dx; }
      }
    }
    Pair w[KP];
    MAP_UNROLL for (int k = 0; k < KP; ++k) {
      const int e = lane + WARP * k;
      if (e >= L) break;
      w[k] = pair(d, n, t0, t1, e, q[e], lsc);
      S.u[w[k].i * LD + w[k].j] = w[k].lam * w[k].z;
      loc = fmaf(-0.5f * w[k].z, w[k].z, loc);
      lj += logf(w[k].c);
    }
    __syncwarp();
    // V = u E2' as [b][i], T = E1 V as [b][a]
    MAP_UNROLL for (int k = 0; k < KE; ++k) {
      const int o = lane + WARP * k, i = o % R, b = o / R;
      if (o >= RR) break;
      float x[R], y[R];
      load_vec<R>(S.u + i * LD, x);
      load_vec<R>(S.E2 + b * LD, y);
      S.V[b * LD + i] = dot<R>(x, y);
    }
    __syncwarp();
    const float* c1 = d.aux + AUX_C1;
    float be = lane == L % WARP ? fmaf(d.aux[1], q[L], d.aux[0]) : 0.0f;
    MAP_UNROLL for (int k = 0; k < KE; ++k) {
      const int o = lane + WARP * k, a = o % R, b = o / R;
      if (o >= RR) break;
      float x[R], y[R];
      load_vec<R>(S.E1 + a * LD, x);
      load_vec<R>(S.V + b * LD, y);
      const float t = dot<R>(x, y);
      S.T[b * LD + a] = t;
      be = fmaf(-c1[b * LD + a], t, be);
    }
    be = warp_sum1(be);
    __syncwarp();
    float lk, ds, gb;
    lik_pass<GpModel::S, C::OBS>(d.F, d.n, lane, S.T, be, lk, ds, S.G);
    ds = warp_sum1(ds);
    __syncwarp();
    const float lpb = C::prior_b(0, be, gb);
    gb += ds;
    float r[4] = {lk + loc + lp, lj, 0.0f, 0.0f};   // log density, log Jacobian, d / d log sd, d / d log l
    // X = E1' (G - c1 gb) as [i][b], and the part of d / d log l that goes through E1
    MAP_UNROLL for (int k = 0; k < KE; ++k) {
      const int o = lane + WARP * k, i = o % R, b = o / R;
      if (o >= RR) break;
      float x[R], y[R], e[R], c[R];
      load_vec<R>(S.G + b * LD, x);
      load_vec<R>(c1 + b * LD, c);
      load_vec<R>(S.E1T + i * LD, y);
      load_vec<R>(S.F1T + i * LD, e);
      MAP_UNROLL for (int a = 0; a < R; ++a) x[a] = fmaf(-c[a], gb, x[a]);
      S.X[i * LD + b] = dot<R>(x, y);
      r[3] = fmaf(dot<R>(x, e), S.V[b * LD + i], r[3]);
    }
    __syncwarp();
    MAP_UNROLL for (int k = 0; k < K; ++k) g[k] = 0.0f;
    MAP_UNROLL for (int k = 0; k < KP; ++k) {
      if (lane + WARP * k >= L) break;
      const Pair& v = w[k];
      float x[R], y[R], f[R];
      load_vec<R>(S.X + v.i * LD, x);
      load_vec<R>(S.E2T + v.j * LD, y);
      load_vec<R>(S.F2T + v.j * LD, f);
      const float P = dot<R>(x, y), Y = dot<R>(x, f), lz = v.lam * v.z, ze = fmaf(v.lam, P, -v.z);
      g[k] = v.c * ze;
      r[2] += fmaf(P, lz, fmaf(ze, v.dzs, v.hs));
      r[3] += fmaf(lz, fmaf(P, v.dld, Y), fmaf(ze, v.dzl, v.hl));
    }
    warp_sum(r);
    ljac = r[1];
    if (lane == L % WARP) g[L / WARP] = gb * d.aux[1];
    if (lane == (L + 1) % WARP) g[(L + 1) / WARP] = fmaf(r[2] + sc.dl, sc.dy, sc.r2);
    if (lane == (L + 2) % WARP) g[(L + 2) / WARP] = fmaf(r[3] + sc.dl, sc.dy, sc.r2);
    return r[0] + r[1] + lpb;
  }

  // Natural parameters: z = eps + O1' ((w - O1 eps O2') o kept) O2 with prior noise
  // eps, and the weights of the sines, w[0] = intercept.
  // For blocks of one warp: the work arrays exist once per block.
  static MAP_FI void output(const Data& d, const float* q, Shared& S, int lane, uint64_t seed, uint32_t it,
                            float* o, float* w, double*) {
    __shared__ float O1[R * KB], O2[R * KB], z[KB * KB], H[R * KB], B[RR];
    float lp = 0.0f, lj = 0.0f;
    scales(d, q, S, lane, lp, lj);
    __syncwarp();
    const float lsc = S.log_sd + S.log_ls + LOG_C0, *c1 = d.aux + AUX_C1;
    const Node n = node(d, S.log_ls);
    const float *t0 = d.tab + THEAD + (size_t)n.i * NODE, *t1 = t0 + NODE;
    const float *o0 = d.tab + TAB_O + (size_t)n.i * ONODE, *o1 = o0 + ONODE;
    for (int f = lane; f < RR; f += WARP) {
      const float4 a = reinterpret_cast<const float4*>(t0)[f], b = reinterpret_cast<const float4*>(t1)[f];
      for (int h = 0; h < 2; ++h) {
        const int m = 2 * f + h, r = m % RR;
        const Value v = h ? hermite(n, a.z, a.w, b.z, b.w) : hermite(n, a.x, a.y, b.x, b.y);
        (m < RR ? S.E1T : S.E2T)[r / R * LD + r % R] = v.x;
      }
    }
    for (int f = lane; f < R * KB; f += WARP) {
      const float4 a = reinterpret_cast<const float4*>(o0)[f], b = reinterpret_cast<const float4*>(o1)[f];
      for (int h = 0; h < 2; ++h) {
        const int m = 2 * f + h;
        const Value v = h ? hermite(n, a.z, a.w, b.z, b.w) : hermite(n, a.x, a.y, b.x, b.y);
        (m < R * KB ? O1 : O2)[m % (R * KB)] = v.x;
      }
    }
    for (int m = lane; m < KB * KB; m += WARP) z[m] = gauss(seed, it, 0x40000000u + m);
    __syncwarp();
    for (int m = lane; m < R * KB; m += WARP) H[m] = dot<KB>(O1 + m / KB * KB, z + m % KB * KB);
    __syncwarp();
    for (int m = lane; m < RR; m += WARP) B[m] = -dot<KB>(H + m / R * KB, O2 + m % R * KB);
    __syncwarp();
    for (int e = L + lane; e < RR; e += WARP) { const int ij = dropped(e - L); B[(ij & 255) * R + (ij >> 8)] = 0.0f; }
    float be = lane == L % WARP ? fmaf(d.aux[1], q[L], d.aux[0]) : 0.0f;
    float rest = 0.0f;   // log density of the directions that are not sampled
    for (int e = lane; e < L; e += WARP) {
      const Pair v = pair(d, n, t0, t1, e, q[e], lsc);
      B[v.i * R + v.j] += v.z;
      rest = fmaf(0.5f * v.z, v.z, rest);
      float s = 0.0f;   // intercept = ... - <c1, T>
      for (int b = 0; b < R; ++b) s = fmaf(dot<R>(S.E1T + v.i * LD, c1 + b * LD), S.E2T[v.j * LD + b], s);
      be = fmaf(-(v.lam * v.z), s, be);
    }
    be = warp_sum1(be);
    __syncwarp();
    for (int m = lane; m < R * KB; m += WARP) {
      const int r = m / KB, j = m % KB;
      float s = 0.0f;
      MAP_UNROLL for (int c = 0; c < R; ++c) s = fmaf(B[r * R + c], O2[c * KB + j], s);
      H[m] = s;
    }
    __syncwarp();
    if (lane == 0) {
      if (o) { o[C::OUT_B] = be; o[C::OUT_SD] = S.log_sd; o[C::OUT_LS] = S.log_ls; }
      if (w) w[0] = be;
    }
    const float l2 = 0.25f * expf(2.0f * S.log_ls);
    for (int m = lane; m < KB * KB; m += WARP) {
      const int i = m % KB, j = m / KB;
      float s = z[m];
      MAP_UNROLL for (int r = 0; r < R; ++r) s = fmaf(O1[r * KB + i], H[r * KB + j], s);
      if (o) o[C::OUT_Z + m] = s;
      rest = fmaf(-0.5f * s, s, rest);
      if (w) w[W_AT + j * LDW + i] = s * expf(lsc - l2 * (d.tab[i] + d.tab[KB + j]));
    }
    rest = warp_sum1(rest);
    if (o && lane == 0) o[NATURAL] = rest;
    __syncwarp();
  }
};

}  // namespace brmscuda_map
#endif
