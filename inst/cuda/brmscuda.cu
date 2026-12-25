// ============================================================================
// brmscuda.cu — Composable Multi-GPU Dynamic Multinomial NUTS Engine
// Part of the `brmscuda` R package.
//
// Supports arbitrary additive combinations of:
//   - Intercept + Fixed effects (per-column Normal(mu_m, sd_m) priors)
//   - Penalized smooths (`s()`, `t2()`) & Random effects (`(1|g)`)
//     (up to MAX_SD_GROUPS = 6 hierarchical SD parameters)
//   - Hilbert-Space Approximate Gaussian Processes (`gp(..., k=k, c=c)`)
//     with Squared-Exponential, Matern 3/2, Matern 5/2, or Exponential kernels
//     in arbitrary dimension D_gp >= 1
// Across 4 GLM likelihood families:
//   - family_id = 0 : bernoulli(link = "logit")
//   - family_id = 1 : binomial(link = "logit")
//   - family_id = 2 : gaussian(link = "identity")  [estimates sigma_y]
//   - family_id = 3 : poisson(link = "log")
// ============================================================================

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <thread>
#include <type_traits>
#include <vector>
#include <algorithm>
#include <atomic>
#include <cmath>

#ifdef _WIN32
#define BRMSCUDA_EXPORT extern "C" __declspec(dllexport)
#else
#define BRMSCUDA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#define BLOCK_THREADS 128
#define WARP_SIZE 32
#define NUM_WARPS (BLOCK_THREADS / WARP_SIZE)
#define MAX_N_OBS 1024
#define MAX_M_BASIS 700
#define MAX_SD_GROUPS 6
#define MAX_DEPTH_CAP 15

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static std::vector<double> g_cached_weights;  // weights_mode 2, for brmscuda_group_epred()
static int g_cached_fp64 = 0;                   // computed in fp64 mode: predict in double
static int g_cached_B = 0;
static int g_cached_S = 0;
static int g_cached_M = 0;

// ---- Prior Descriptor Struct (packed in double array) -----------------------
// A scalar positive parameter u = log(theta) supports:
//   type = 1 : Half-Student-t(df = p1, loc = 0, scale = p2) + Jacobian +u
//   type = 2 : Exponential(rate = p1) + Jacobian +u
//   type = 3 : LogNormal(mu = p1, sd = p2) <=> u ~ Normal(p1, p2)
//   type = 4 : Inv-Gamma(alpha = p1, beta = p2) + Jacobian +u
//   type = 5 : Half-Normal(0, sd = p2) + Jacobian +u   (exact; used for normal(0, s) priors)
__device__ __forceinline__ void eval_pos_prior_logp_grad(
    int type, double p1, double p2, double u, double val,
    double& lp_out, double& grad_u_out
) {
    if (type == 5) {
        double z2 = (val * val) / (p2 * p2);
        lp_out     = -0.5 * z2 + u;
        grad_u_out = -z2 + 1.0;
    } else if (type == 1) {
        double nu_s2 = p1 * p2 * p2;
        double v2 = val * val;
        lp_out     = -0.5 * (p1 + 1.0) * log1p(v2 / nu_s2) + u;
        grad_u_out = -(p1 + 1.0) * (v2 / (nu_s2 + v2)) + 1.0;
    } else if (type == 2) {
        lp_out     = -p1 * val + u;
        grad_u_out = -p1 * val + 1.0;
    } else if (type == 3) {
        double inv_v = 1.0 / (p2 * p2);
        double d     = u - p1;
        lp_out     = -0.5 * d * d * inv_v;
        grad_u_out = -d * inv_v;
    } else {
        // Inv-Gamma(alpha = p1, beta = p2) on val = exp(u)
        double b_over_v = p2 * exp(-u);
        lp_out     = -p1 * u - b_over_v;
        grad_u_out = -p1 + b_over_v;
    }
}

// ---- Counter-Based & Xoshiro256** RNG ---------------------------------------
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
};

__device__ __forceinline__ double stateless_normal(uint64_t base_seed, uint32_t iter, uint32_t idx) {
    uint64_t z1 = base_seed + ((uint64_t)iter * 0xD1B54A32D192ED03ULL) + ((uint64_t)idx * 0x9E3779B97F4A7C15ULL);
    z1 = (z1 ^ (z1 >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z1 = (z1 ^ (z1 >> 27)) * 0x94D049BB133111EBULL;
    z1 = z1 ^ (z1 >> 31);

    uint64_t z2 = z1 + 0x9E3779B97F4A7C15ULL;
    z2 = (z2 ^ (z2 >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z2 = (z2 ^ (z2 >> 27)) * 0x94D049BB133111EBULL;
    z2 = z2 ^ (z2 >> 31);

    double u1 = ((z1 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((z2 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

__device__ __forceinline__ double log_sum_exp_d(double a, double b) {
    if (a < -1e290) return b;
    if (b < -1e290) return a;
    double mx = fmax(a, b);
    return mx + log(exp(a - mx) + exp(b - mx));
}

// ---- Warp & Block Reductions ------------------------------------------------
__device__ __forceinline__ double warp_reduce_sum(double v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ double block_reduce_sum(double v, double* s_warp) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) s_warp[wid] = v;
    __syncthreads();
    double total = 0.0;
    if (wid == 0) {
        total = (lane < NUM_WARPS) ? s_warp[lane] : 0.0;
        total = warp_reduce_sum(total);
        __syncwarp(); // every lane has read s_warp[lane] before lane 0 overwrites s_warp[0]
        if (lane == 0) s_warp[0] = total;
    }
    __syncthreads();
    double res = s_warp[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void block_reduce_4(
    double v0, double v1, double v2, double v3,
    double* s_buf,
    double& out0, double& out1, double& out2, double& out3
) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    v0 = warp_reduce_sum(v0);
    v1 = warp_reduce_sum(v1);
    v2 = warp_reduce_sum(v2);
    v3 = warp_reduce_sum(v3);
    if (lane == 0) {
        s_buf[wid]               = v0;
        s_buf[NUM_WARPS + wid]   = v1;
        s_buf[2*NUM_WARPS + wid] = v2;
        s_buf[3*NUM_WARPS + wid] = v3;
    }
    __syncthreads();
    if (wid == 0) {
        double t0 = (lane < NUM_WARPS) ? s_buf[lane] : 0.0;
        double t1 = (lane < NUM_WARPS) ? s_buf[NUM_WARPS + lane] : 0.0;
        double t2 = (lane < NUM_WARPS) ? s_buf[2*NUM_WARPS + lane] : 0.0;
        double t3 = (lane < NUM_WARPS) ? s_buf[3*NUM_WARPS + lane] : 0.0;
        t0 = warp_reduce_sum(t0);
        t1 = warp_reduce_sum(t1);
        t2 = warp_reduce_sum(t2);
        t3 = warp_reduce_sum(t3);
        __syncwarp(); // all reads of s_buf[*] done before lane 0 overwrites s_buf[0..3]
        if (lane == 0) {
            s_buf[0] = t0; s_buf[1] = t1; s_buf[2] = t2; s_buf[3] = t3;
        }
    }
    __syncthreads();
    out0 = s_buf[0]; out1 = s_buf[1]; out2 = s_buf[2]; out3 = s_buf[3];
    __syncthreads();
}

// ---- HSGP Spectral Amplitude & d(log a_m)/d(u_lscale) -----------------------
// Supports exp_quad (0), matern32 (1), matern52 (2), exponential (3) in dim D_gp
__device__ __forceinline__ void hsgp_spectral_amp(
    int gp_cov, int D_gp, double gp_c0, double sdgp, double lscale, double sm,
    double& am_out, double& dlog_am_dul_out
) {
    double l2   = lscale * lscale;
    double l2s  = l2 * sm;
    double halfD = 0.5 * (double)D_gp;
    double base  = gp_c0 * sdgp * pow(lscale, halfD);

    if (gp_cov == 0) {
        am_out = base * exp(-0.25 * l2s);
        dlog_am_dul_out = halfD - 0.5 * l2s;
    } else if (gp_cov == 1) {
        am_out = base * pow(3.0 + l2s, -0.25 * (double)(D_gp + 3));
        dlog_am_dul_out = halfD - 0.5 * (double)(D_gp + 3) * (l2s / (3.0 + l2s));
    } else if (gp_cov == 2) {
        am_out = base * pow(5.0 + l2s, -0.25 * (double)(D_gp + 5));
        dlog_am_dul_out = halfD - 0.5 * (double)(D_gp + 5) * (l2s / (5.0 + l2s));
    } else {
        am_out = base * pow(1.0 + l2s, -0.25 * (double)(D_gp + 1));
        dlog_am_dul_out = halfD - 0.5 * (double)(D_gp + 1) * (l2s / (1.0 + l2s));
    }
}

// ---- Composable State Layout in Unconstrained Vector q[0 .. D-1] ------------
// q[0]                       = Intercept
// q[1 .. n_sd]               = log(sds_1 .. sds_{n_sd})   [smooth / RE SDs]
// q[idx_gp_sig], q[idx_gp_l] = log(sdgp), log(lscale)     [if has_gp == 1]
// q[idx_sigma]               = log(sigma_y)               [if has_sigma == 1]
// q[idx_z .. idx_z + M - 1]  = column latent coeffs [b_fixed, z_smooth, z_gp]
//
// `spec_ints[8]`   : [family_id, n_sd, has_gp, gp_cov, D_gp, has_sigma, idx_gp, idx_z]
// `hyper_priors`   : [int_mu, int_sd,
//                     sd1_type, sd1_p1, sd1_p2, ... (6 * 3 = 18 doubles),
//                     gp_sig_type, gp_sig_p1, gp_sig_p2,
//                     gp_lsc_type, gp_lsc_p1, gp_lsc_p2, gp_c0,
//                     sig_y_type,  sig_y_p1,  sig_y_p2,
//                     int_df,      reserved]  (total 32 doubles; int_df<=0 => Normal)

// Precision: MatF = type of X and accumulation in the forward pass (X*w -> eta -> log density);
// MatB = type in the backward pass (X^T r -> gradient). <double,double> = fp64, <float,float> = fp32,
// <double,float> = mixed: log density in fp64 (identical to fp64 mode), gradient via fp32 GEMV.
template <typename MatF, typename MatB = MatF>
__device__ double eval_composable_logp_grad(
    const int* __restrict__ spec_ints,
    int N,
    int M,
    int D,
    int N_max,
    const MatF* __restrict__ X_col,
    const MatB* __restrict__ X_row,
    const double* __restrict__ Y,
    const int* __restrict__ trials,
    const int* __restrict__ col_group,       // [M] : 0 = fixed, 1..6 = SD group g, 100 = GP
    const double* __restrict__ col_aux,      // [B_b * M] : sq_slambda for GP cols; 0 otherwise
    const double* __restrict__ fixed_priors, // [3 * M]: M (location, scale) pairs followed by M df (0 = normal)
    const double* __restrict__ hyper_priors, // [32]
    const double* __restrict__ q,
    double* __restrict__ grad,
    double* s_w,
    double* s_a,
    double* s_r,
    float*  s_wf,
    float*  s_rf,
    double* s_red
) {
    int tid       = threadIdx.x;
    int family_id = spec_ints[0];
    int n_sd      = spec_ints[1];
    int has_gp    = spec_ints[2];
    int gp_cov    = spec_ints[3];
    int D_gp      = spec_ints[4];
    int has_sigma = spec_ints[5];
    int idx_gp    = spec_ints[6];
    int idx_z     = spec_ints[7];
    int idx_sig_y = idx_gp + (has_gp ? 2 : 0);

    // Bounds on log-scale parameters: only guard exp() overflow/underflow. Earlier builds used
    // (-25, 12); the lower wall cut into the funnel of GP/SD scales (Stan has no wall there) and
    // turned trajectories that reached it into divergences.
    const double U_LO = -700.0;
    const double U_HI =  700.0;

    double beta0 = q[0];
    if (!isfinite(beta0)) {
        for (int d = tid; d < D; d += BLOCK_THREADS) grad[d] = 0.0;
        __syncthreads();
        return -1e300;
    }

    double sd_vals[MAX_SD_GROUPS + 1];
    sd_vals[0] = 1.0;
    for (int g = 1; g <= n_sd; ++g) {
        double ug = q[g];
        if (!isfinite(ug) || ug > U_HI || ug < U_LO) {
            for (int d = tid; d < D; d += BLOCK_THREADS) grad[d] = 0.0;
            __syncthreads();
            return -1e300;
        }
        sd_vals[g] = exp(ug);
    }

    double sdgp = 1.0, lscale = 1.0, gp_c0 = hyper_priors[26];
    if (has_gp) {
        double us = q[idx_gp];
        double ul = q[idx_gp + 1];
        if (!isfinite(us) || !isfinite(ul) || us > U_HI || us < U_LO || ul > U_HI || ul < U_LO) {
            for (int d = tid; d < D; d += BLOCK_THREADS) grad[d] = 0.0;
            __syncthreads();
            return -1e300;
        }
        sdgp   = exp(us);
        lscale = exp(ul);
    }

    double sigma_y = 1.0, u_sig_y = 0.0;
    if (has_sigma) {
        u_sig_y = q[idx_sig_y];
        if (!isfinite(u_sig_y) || u_sig_y > U_HI || u_sig_y < U_LO) {
            for (int d = tid; d < D; d += BLOCK_THREADS) grad[d] = 0.0;
            __syncthreads();
            return -1e300;
        }
        sigma_y = exp(u_sig_y);
    }

    // ---- Step A: Effective Column Weights w_m = a_m * z_m ----
    for (int m = tid; m < M; m += BLOCK_THREADS) {
        int grp   = col_group[m];
        double zm = q[idx_z + m];
        double am = 1.0;
        if (grp >= 1 && grp <= MAX_SD_GROUPS) {
            am = sd_vals[grp];
        } else if (grp == 100) {
            double dlog_tmp;
            hsgp_spectral_amp(gp_cov, D_gp, gp_c0, sdgp, lscale, col_aux[m], am, dlog_tmp);
        }
        double wm = am * zm;
        s_a[m] = am;
        s_w[m] = wm;
        if constexpr (std::is_same<MatF, float>::value) {
            s_wf[m] = (float)wm;
        }
    }
    __syncthreads();

    // ---- Step B: Coalesced Forward GEMV + Likelihood Residuals ----
    double loc_ll = 0.0;
    double loc_sum_r = 0.0;
    double loc_g_sigy = 0.0;
    double inv_sig2 = 1.0 / (sigma_y * sigma_y);

    for (int i = tid; i < N; i += BLOCK_THREADS) {
        double eta;
        if constexpr (std::is_same<MatF, float>::value) {
            float acc = (float)beta0;
            #pragma unroll 4
            for (int m = 0; m < M; ++m) {
                acc = fmaf(X_col[m * N_max + i], s_wf[m], acc);
            }
            eta = (double)acc;
        } else {
            double acc = beta0;
            #pragma unroll 4
            for (int m = 0; m < M; ++m) {
                acc += X_col[m * N_max + i] * s_w[m];
            }
            eta = acc;
        }

        double yi = Y[i];
        double ri = 0.0;
        if (family_id == 0) {
            // Bernoulli-logit
            double ae = fabs(eta);
            double sp = fmax(eta, 0.0) + log1p(exp(-ae));
            loc_ll += yi * eta - sp;
            ri = yi - (1.0 / (1.0 + exp(-eta)));
        } else if (family_id == 1) {
            // Binomial-logit
            double ni = (double)trials[i];
            double ae = fabs(eta);
            double sp = fmax(eta, 0.0) + log1p(exp(-ae));
            loc_ll += yi * eta - ni * sp;
            ri = yi - ni * (1.0 / (1.0 + exp(-eta)));
        } else if (family_id == 2) {
            // Gaussian-identity
            double diff = yi - eta;
            double d2_s2 = diff * diff * inv_sig2;
            loc_ll += -u_sig_y - 0.5 * d2_s2;
            ri = diff * inv_sig2;
            loc_g_sigy += d2_s2 - 1.0;
        } else {
            // Poisson-log
            // Exact log density and gradient (no clipping, so they stay consistent). If exp()
            // overflows the log density is -inf and the transition is rejected as divergent.
            double mu = exp(eta);
            loc_ll += yi * eta - mu;
            ri = yi - mu;
        }

        if constexpr (std::is_same<MatB, float>::value) {
            s_rf[i] = (float)ri;
        } else {
            s_r[i] = ri;
        }
        loc_sum_r += ri;
    }
    __syncthreads();

    // ---- Step C: Coalesced Backward GEMV + Hyperparameter Partials ----
    double loc_z_pri = 0.0;
    double loc_gu_sd[MAX_SD_GROUPS] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double loc_g_gpsig = 0.0;
    double loc_g_gplsc = 0.0;

    for (int m = tid; m < M; m += BLOCK_THREADS) {
        double gw;
        if constexpr (std::is_same<MatB, float>::value) {
            float gwf = 0.0f;
            #pragma unroll 4
            for (int i = 0; i < N; ++i) {
                gwf = fmaf(X_row[i * M + m], s_rf[i], gwf);
            }
            gw = (double)gwf;
        } else {
            double gwd = 0.0;
            #pragma unroll 4
            for (int i = 0; i < N; ++i) {
                gwd += X_row[i * M + m] * s_r[i];
            }
            gw = gwd;
        }

        int grp   = col_group[m];
        double zm = q[idx_z + m];
        if (grp == 0) {
            double mu_b = fixed_priors[2 * m];
            double sd_b = fixed_priors[2 * m + 1];
            double inv_vb = 1.0 / (sd_b * sd_b);
            double db = zm - mu_b;
            double df = fixed_priors[2 * M + m];
            if (df > 0.0) {
                double nu_s2 = df * sd_b * sd_b;
                grad[idx_z + m] = gw - (df + 1.0) * db / (nu_s2 + db * db);
                loc_z_pri -= 0.5 * (df + 1.0) * log1p(db * db / nu_s2);
            } else {
                grad[idx_z + m] = gw - db * inv_vb;
                loc_z_pri -= 0.5 * db * db * inv_vb;
            }
        } else if (grp >= 1 && grp <= MAX_SD_GROUPS) {
            double am = s_a[m];
            grad[idx_z + m] = am * gw - zm;
            loc_z_pri += -0.5 * zm * zm;
            loc_gu_sd[grp - 1] += s_w[m] * gw;
        } else if (grp == 100) {
            double am, dlog_dul;
            hsgp_spectral_amp(gp_cov, D_gp, gp_c0, sdgp, lscale, col_aux[m], am, dlog_dul);
            grad[idx_z + m] = am * gw - zm;
            loc_z_pri += -0.5 * zm * zm;
            double gamma_m = s_w[m] * gw;
            loc_g_gpsig += gamma_m;
            loc_g_gplsc += gamma_m * dlog_dul;
        }
    }
    __syncthreads();

    double sum_ll_z, sum_r, sum_gpsig, sum_gplsc;
    block_reduce_4(loc_ll + loc_z_pri, loc_sum_r, loc_g_gpsig, loc_g_gplsc,
                   s_red, sum_ll_z, sum_r, sum_gpsig, sum_gplsc);

    double sum_sd0 = 0.0, sum_sd1 = 0.0, sum_sd2 = 0.0, sum_sigy = 0.0;
    if (n_sd > 0 || has_sigma) {
        block_reduce_4(loc_gu_sd[0], loc_gu_sd[1], loc_gu_sd[2], loc_g_sigy,
                       s_red, sum_sd0, sum_sd1, sum_sd2, sum_sigy);
    }
    double sum_sd3 = 0.0, sum_sd4 = 0.0, sum_sd5 = 0.0, dm0 = 0.0;
    if (n_sd > 3) {
        block_reduce_4(loc_gu_sd[3], loc_gu_sd[4], loc_gu_sd[5], 0.0,
                       s_red, sum_sd3, sum_sd4, sum_sd5, dm0);
    }

    if (tid == 0) {
        double int_mu = hyper_priors[0];
        double int_sd = hyper_priors[1];
        double int_df = hyper_priors[30];
        double diff0  = beta0 - int_mu;
        double lp_pri = 0.0;
        if (int_df > 0.0) {
            double nu_s2 = int_df * int_sd * int_sd;
            double d2    = diff0 * diff0;
            lp_pri  = -0.5 * (int_df + 1.0) * log1p(d2 / nu_s2);
            grad[0] = sum_r - (int_df + 1.0) * diff0 / (nu_s2 + d2);
        } else {
            double inv_v0 = 1.0 / (int_sd * int_sd);
            lp_pri  = -0.5 * diff0 * diff0 * inv_v0;
            grad[0] = sum_r - diff0 * inv_v0;
        }

        double sd_sums[6] = {sum_sd0, sum_sd1, sum_sd2, sum_sd3, sum_sd4, sum_sd5};
        for (int g = 1; g <= n_sd; ++g) {
            int p_off = 2 + (g - 1) * 3;
            double lp_g, gr_g;
            eval_pos_prior_logp_grad(
                (int)(hyper_priors[p_off] + 0.5), hyper_priors[p_off + 1], hyper_priors[p_off + 2],
                q[g], sd_vals[g], lp_g, gr_g
            );
            lp_pri  += lp_g;
            grad[g]  = sd_sums[g - 1] + gr_g;
        }

        if (has_gp) {
            double lp_gs, gr_gs, lp_gl, gr_gl;
            eval_pos_prior_logp_grad(
                (int)(hyper_priors[20] + 0.5), hyper_priors[21], hyper_priors[22],
                q[idx_gp], sdgp, lp_gs, gr_gs
            );
            eval_pos_prior_logp_grad(
                (int)(hyper_priors[23] + 0.5), hyper_priors[24], hyper_priors[25],
                q[idx_gp + 1], lscale, lp_gl, gr_gl
            );
            lp_pri += lp_gs + lp_gl;
            grad[idx_gp]     = sum_gpsig + gr_gs;
            grad[idx_gp + 1] = sum_gplsc + gr_gl;
        }

        if (has_sigma) {
            double lp_sy, gr_sy;
            eval_pos_prior_logp_grad(
                (int)(hyper_priors[27] + 0.5), hyper_priors[28], hyper_priors[29],
                u_sig_y, sigma_y, lp_sy, gr_sy
            );
            lp_pri += lp_sy;
            grad[idx_sig_y] = sum_sigy + gr_sy;
        }

        s_red[0] = sum_ll_z + lp_pri;
    }
    __syncthreads();
    double res = s_red[0];
    __syncthreads();
    return res;
}

enum WsSlot {
    WS_Q0 = 0, WS_G0,
    WS_Q_MINUS, WS_P_MINUS, WS_G_MINUS,
    WS_Q_PLUS,  WS_P_PLUS,  WS_G_PLUS,
    WS_Q_PROP,  WS_G_PROP,
    WS_Q_SUB,   WS_G_SUB,
    WS_Q_CUR,   WS_P_CUR,   WS_G_CUR,
    WS_P_SUM,   WS_M_INV,   WS_W_MEAN, WS_W_M2,
    WS_STACK_PFIRST,
    WS_STACK_RHO   = WS_STACK_PFIRST + MAX_DEPTH_CAP,
    WS_STACK_PLAST = WS_STACK_RHO + MAX_DEPTH_CAP,
    WS_P_OLD_MINUS = WS_STACK_PLAST + MAX_DEPTH_CAP,
    WS_P_OLD_PLUS
};
#define TOTAL_WS_SLOTS (WS_P_OLD_PLUS + 1)

// ---- Main Cooperative Dynamic NUTS Kernel -----------------------------------
// Dynamic shared memory for composable_nuts_kernel<MatF, MatB> (layout as in the kernel).
static size_t nuts_smem_bytes(int M, int N_max, bool f_is_float, bool b_is_float) {
    size_t Mp = (M > 0) ? (size_t)M : 1;
    size_t nd = 4 * NUM_WARPS + 2 * Mp + (b_is_float ? 0 : (size_t)N_max);
    size_t Mf = (Mp + 3) / 4 * 4;  // float weight buffer padded to 16 bytes (see kernel)
    size_t nf = (f_is_float ? Mf : 0) + (b_is_float ? (size_t)N_max : 0);
    return nd * sizeof(double) + nf * sizeof(float);
}

// MINB = minimum resident chains (blocks) per SM the compiler must allow for; it caps
// registers per thread (65536 / (MINB * 128)). Only register allocation and spilling
// differ between variants; the arithmetic, and so every draw, is identical.
#define NUTS_DEFAULT_MINB 8
template <typename MatF, typename MatB, int MINB>
__global__ void __launch_bounds__(BLOCK_THREADS, MINB)
composable_nuts_kernel(
    const int* __restrict__ d_spec_ints, // [8]
    int B_shard,
    int n_chains,
    const int* __restrict__ N_vec,
    int N_max,
    int M,
    int D,
    const MatF* __restrict__ X_col_all,
    const MatB* __restrict__ X_row_all,
    const double* __restrict__ Y_all,
    const int* __restrict__ trials_all,
    const int* __restrict__ col_group,
    const double* __restrict__ col_aux_all, // [B_shard * M]
    const double* __restrict__ fixed_priors,
    const double* __restrict__ hyper_priors,
    int n_warmup,
    int n_post,
    int thin,
    double adapt_delta,
    int max_treedepth,
    const uint64_t* __restrict__ dataset_seeds,
    double* __restrict__ workspace,
    int need_weights,
    MatB* __restrict__ d_weights_all,   // [B_shard * S_tot * (M + 1)] : [Intercept, w_0..w_{M-1}]; double in fp64 mode
    double* __restrict__ d_hyper_draws, // [B_shard * S_tot * 12]
    int* __restrict__ d_diag_div,
    double* __restrict__ d_diag_eps,
    double* __restrict__ d_diag_lf,
    double* __restrict__ d_state_draws,   // [B_shard * S_tot * D] unconstrained state, or nullptr
    double* __restrict__ d_samp_draws     // [B_shard * S_tot * 6] sampler stats, or nullptr
) {
    int cid = blockIdx.x;
    if (cid >= B_shard * n_chains) return;

    int b   = cid / n_chains;
    int c   = cid % n_chains;
    int tid = threadIdx.x;

    int N = N_vec[b];
    const MatF*   X_col   = X_col_all   + (size_t)b * M * N_max;
    const MatB*   X_row   = X_row_all   + (size_t)b * N_max * M;
    const double* Y       = Y_all       + (size_t)b * N_max;
    const int*    trials  = (trials_all != nullptr) ? (trials_all + (size_t)b * N_max) : nullptr;
    const double* col_aux = (col_aux_all != nullptr) ? (col_aux_all + (size_t)b * M) : nullptr;

    int family_id = d_spec_ints[0];
    int has_gp    = d_spec_ints[2];
    int gp_cov    = d_spec_ints[3];
    int D_gp      = d_spec_ints[4];
    int idx_gp    = d_spec_ints[6];
    int idx_z     = d_spec_ints[7];

    double* ws = workspace + (size_t)cid * TOTAL_WS_SLOTS * D;
    double* q0      = ws + WS_Q0 * D;
    double* g0      = ws + WS_G0 * D;
    double* q_minus = ws + WS_Q_MINUS * D;
    double* p_minus = ws + WS_P_MINUS * D;
    double* g_minus = ws + WS_G_MINUS * D;
    double* q_plus  = ws + WS_Q_PLUS * D;
    double* p_plus  = ws + WS_P_PLUS * D;
    double* g_plus  = ws + WS_G_PLUS * D;
    double* q_prop  = ws + WS_Q_PROP * D;
    double* g_prop  = ws + WS_G_PROP * D;
    double* q_sub   = ws + WS_Q_SUB * D;
    double* g_sub   = ws + WS_G_SUB * D;
    double* q_cur   = ws + WS_Q_CUR * D;
    double* p_cur   = ws + WS_P_CUR * D;
    double* g_cur   = ws + WS_G_CUR * D;
    double* p_sum   = ws + WS_P_SUM * D;
    double* M_inv   = ws + WS_M_INV * D;
    double* w_mean  = ws + WS_W_MEAN * D;
    double* w_m2    = ws + WS_W_M2 * D;
    double* stack_pfirst = ws + WS_STACK_PFIRST * D;
    double* stack_rho    = ws + WS_STACK_RHO * D;
    double* stack_plast  = ws + WS_STACK_PLAST * D;

    // hyper_priors[31] = sampler flags (0 = original behaviour):
    //   bit 0: Stan step-size re-initialisation (start from the current step size, log(0.8) threshold)
    //   bit 1: Stan's extra U-turn checks across subtree junctions (Stan >= 2.26)
    const int nuts_flags  = (int)(hyper_priors[31] + 0.5);
    const bool stan_eps   = (nuts_flags & 1) != 0;
    const bool extra_uturn = (nuts_flags & 2) != 0;

    // Shared buffers sized to this model at launch (nuts_smem_bytes()), not to the
    // compile-time maxima, so small models leave room for more chains per SM.
    extern __shared__ double nuts_smem[];
    double* s_red = nuts_smem;
    double* s_w   = s_red + 4 * NUM_WARPS;
    double* s_a   = s_w + (M > 0 ? M : 1);
    double* s_r   = s_a + (M > 0 ? M : 1);
    float*  s_wf  = reinterpret_cast<float*>(s_r + (std::is_same<MatB, double>::value ? N_max : 0));
    // s_wf is padded to a multiple of 4 floats so it never shares a word with s_rf
    // (compute-sanitizer racecheck reported a hazard between them when M = 1).
    float*  s_rf  = s_wf + (std::is_same<MatF, float>::value ? (((M > 0 ? M : 1) + 3) / 4 * 4) : 0);
    __shared__ double s_rand_u;
    __shared__ int    s_dir;

    uint64_t chain_seed = dataset_seeds[b] * 6364136223846793005ULL + (uint64_t)(c + 1) * 1442695040888963407ULL;
    ChainRNG rng;
    // Stream depends only on (dataset seed, chain), not on the block index, so a
    // dataset gets the same draws wherever it lands in a wave or on which GPU.
    if (tid == 0) rng.seed(chain_seed, (uint64_t)c);

    // Sensible family-aware intercept initialization
    double loc_y = 0.0;
    for (int i = tid; i < N; i += BLOCK_THREADS) loc_y += Y[i];
    double tot_y = block_reduce_sum(loc_y, s_red);
    double int0  = 0.0;
    if (family_id == 0) {
        double pp = (tot_y + 0.5) / ((double)N + 1.0);
        int0 = log(pp / (1.0 - pp));
    } else if (family_id == 2) {
        int0 = tot_y / fmax((double)N, 1.0);
    } else if (family_id == 3) {
        int0 = log(fmax(tot_y / fmax((double)N, 1.0), 0.1));
    } else {
        int0 = hyper_priors[0];
    }

    for (int d = tid; d < D; d += BLOCK_THREADS) {
        double z_jit = stateless_normal(chain_seed ^ 0xABCDEFULL, 0u, (uint32_t)d);
        double u_jit = 0.25 * tanh(z_jit);
        if (d == 0) {
            q0[d] = int0 + u_jit;
        } else if (d < idx_z) {
            q0[d] = log(0.5) + u_jit;
        } else {
            q0[d] = u_jit;
        }
        M_inv[d]  = 1.0;
        w_mean[d] = 0.0;
        w_m2[d]   = 0.0;
    }
    __syncthreads();

    double lp0 = eval_composable_logp_grad<MatF, MatB>(
        d_spec_ints, N, M, D, N_max, X_col, X_row, Y, trials,
        col_group, col_aux, fixed_priors, hyper_priors,
        q0, g0, s_w, s_a, s_r, s_wf, s_rf, s_red
    );

    auto find_reasonable_eps = [&](double eps_in, uint32_t tag) -> double {
        double eps_try = fmin(fmax(eps_in, 1e-4), 2.0);
        double loc_kin0 = 0.0;
        for (int d = tid; d < D; d += BLOCK_THREADS) {
            double z = stateless_normal(chain_seed, 900000u + tag, (uint32_t)d);
            double pd = z / sqrt(M_inv[d]);
            p_minus[d] = pd;
            loc_kin0 += 0.5 * M_inv[d] * pd * pd;
        }
        double kin0 = block_reduce_sum(loc_kin0, s_red);
        double H0_e = -lp0 + kin0;

        auto one_step_dH = [&](double e_step) -> double {
            for (int d = tid; d < D; d += BLOCK_THREADS) {
                double ph = p_minus[d] + 0.5 * e_step * g0[d];
                q_cur[d] = q0[d] + e_step * M_inv[d] * ph;
                p_cur[d] = ph;
            }
            __syncthreads();
            double lp1 = eval_composable_logp_grad<MatF, MatB>(
                d_spec_ints, N, M, D, N_max, X_col, X_row, Y, trials,
                col_group, col_aux, fixed_priors, hyper_priors,
                q_cur, g_cur, s_w, s_a, s_r, s_wf, s_rf, s_red
            );
            double loc_kin1 = 0.0;
            for (int d = tid; d < D; d += BLOCK_THREADS) {
                double pe = p_cur[d] + 0.5 * e_step * g_cur[d];
                loc_kin1 += 0.5 * M_inv[d] * pe * pe;
            }
            double kin1 = block_reduce_sum(loc_kin1, s_red);
            double H1 = -lp1 + kin1;
            return isfinite(H1) ? (H1 - H0_e) : 1e30;
        };

        const double log_thr = stan_eps ? -0.2231435513142097 /* log 0.8 */ : -0.6931471805599453 /* log 0.5 */;
        double dH = one_step_dH(eps_try);
        int dir_a = (-dH > log_thr) ? 1 : -1;
        for (int it = 0; it < 16; ++it) {
            if ((double)dir_a * (-dH) <= (double)dir_a * log_thr) break;
            eps_try *= (dir_a == 1) ? 2.0 : 0.5;
            if (eps_try < 1e-5 || eps_try > 5.0) break;
            dH = one_step_dH(eps_try);
        }
        return fmin(fmax(eps_try, 1e-5), 5.0);
    };

    double eps = find_reasonable_eps(0.2, 1u);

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
    int max_td = (max_treedepth > MAX_DEPTH_CAP) ? MAX_DEPTH_CAP : max_treedepth;
    int post_div_count = 0;
    long long post_lf_count = 0;
    int saved_idx = 0;

    for (int iter = 0; iter < total_iters; ++iter) {
        double loc_kin0 = 0.0;
        for (int d = tid; d < D; d += BLOCK_THREADS) {
            double z = stateless_normal(chain_seed, (uint32_t)(iter + 1), (uint32_t)d);
            double pd = z / sqrt(M_inv[d]);
            p_minus[d] = pd; p_plus[d] = pd; p_sum[d] = pd;
            q_minus[d] = q0[d]; q_plus[d] = q0[d];
            g_minus[d] = g0[d]; g_plus[d] = g0[d];
            q_prop[d]  = q0[d]; g_prop[d] = g0[d];
            loc_kin0 += 0.5 * M_inv[d] * pd * pd;
        }
        double kin0 = block_reduce_sum(loc_kin0, s_red);
        double H0 = -lp0 + kin0;
        double lp_prop = lp0;
        double log_w_sum = 0.0;

        bool iter_div = false;
        double accept_sum = 0.0;
        int n_lf = 0;
        int depth_reached = 0;

        for (int depth = 0; depth < max_td; ++depth) {
            depth_reached = depth + 1;
            if (tid == 0) s_dir = (rng.uniform() < 0.5) ? -1 : 1;
            __syncthreads();
            int dir = s_dir;
            double eps_dir = (dir == -1) ? -eps : eps;

            for (int d = tid; d < D; d += BLOCK_THREADS) {
                if (dir == -1) {
                    q_cur[d] = q_minus[d]; p_cur[d] = p_minus[d]; g_cur[d] = g_minus[d];
                } else {
                    q_cur[d] = q_plus[d];  p_cur[d] = p_plus[d];  g_cur[d] = g_plus[d];
                }
            }
            __syncthreads();

            double log_w_sub = -1e300;
            double lp_sub = lp0;
            bool valid_sub = true;
            int sp = 0;
            int n_steps = (1 << depth);

            for (int j = 0; j < n_steps; ++j) {
                for (int d = tid; d < D; d += BLOCK_THREADS) {
                    double ph = p_cur[d] + 0.5 * eps_dir * g_cur[d];
                    q_cur[d] += eps_dir * M_inv[d] * ph;
                    p_cur[d]  = ph;
                }
                __syncthreads();

                double lp_cur = eval_composable_logp_grad<MatF, MatB>(
                    d_spec_ints, N, M, D, N_max, X_col, X_row, Y, trials,
                    col_group, col_aux, fixed_priors, hyper_priors,
                    q_cur, g_cur, s_w, s_a, s_r, s_wf, s_rf, s_red
                );

                double loc_kin = 0.0;
                for (int d = tid; d < D; d += BLOCK_THREADS) {
                    double pe = p_cur[d] + 0.5 * eps_dir * g_cur[d];
                    p_cur[d] = pe;
                    loc_kin += 0.5 * M_inv[d] * pe * pe;
                }
                double kin = block_reduce_sum(loc_kin, s_red);
                double H_cur = -lp_cur + kin;
                double dH = isfinite(H_cur) ? (H_cur - H0) : 1e30;

                n_lf++;
                accept_sum += (dH <= 0.0) ? 1.0 : exp(-fmin(dH, 80.0));

                if (dH > 1000.0) {
                    iter_div  = true;
                    valid_sub = false;
                    break;
                }

                double lw = -dH;
                double lw_next = log_sum_exp_d(log_w_sub, lw);
                double p_pick = (log_w_sub < -1e290) ? 1.0 : exp(lw - lw_next);
                if (tid == 0) s_rand_u = rng.uniform();
                __syncthreads();
                if (s_rand_u < p_pick) {
                    for (int d = tid; d < D; d += BLOCK_THREADS) {
                        q_sub[d] = q_cur[d]; g_sub[d] = g_cur[d];
                    }
                    lp_sub = lp_cur;
                }
                log_w_sub = lw_next;

                double* pf_top  = stack_pfirst + sp * D;
                double* rho_top = stack_rho    + sp * D;
                double* pl_top  = stack_plast  + sp * D;
                for (int d = tid; d < D; d += BLOCK_THREADS) {
                    pf_top[d]  = p_cur[d];
                    rho_top[d] = p_cur[d];
                    pl_top[d]  = p_cur[d];
                }
                sp++;
                __syncthreads();

                int tmp_j = j;
                while ((tmp_j & 1) == 1) {
                    double* pf_left  = stack_pfirst + (sp - 2) * D;
                    double* rho_left = stack_rho    + (sp - 2) * D;
                    double* pl_left  = stack_plast  + (sp - 2) * D;
                    double* pf_rt    = stack_pfirst + (sp - 1) * D;
                    double* rho_rt   = stack_rho    + (sp - 1) * D;
                    double* pl_rt    = stack_plast  + (sp - 1) * D;

                    // Merged subtree (left = built first): whole-subtree criterion, plus
                    // (optionally) Stan's two checks across the junction.
                    double loc_d1 = 0.0, loc_d2 = 0.0, loc_e1 = 0.0, loc_e2 = 0.0;
                    double loc_e3 = 0.0, loc_e4 = 0.0;
                    for (int d = tid; d < D; d += BLOCK_THREADS) {
                        double minv_d = M_inv[d];
                        double rl = rho_left[d], rr = rho_rt[d];
                        double rm = rl + rr;
                        loc_d1 += rm * minv_d * pf_left[d];
                        loc_d2 += rm * minv_d * p_cur[d];
                        if (extra_uturn) {
                            double rx1 = rl + pf_rt[d];      // left subtree + first point of right
                            loc_e1 += rx1 * minv_d * pf_left[d];
                            loc_e2 += rx1 * minv_d * pf_rt[d];
                            double rx2 = rr + pl_left[d];    // right subtree + last point of left
                            loc_e3 += rx2 * minv_d * pl_left[d];
                            loc_e4 += rx2 * minv_d * pl_rt[d];
                        }
                        rho_left[d] = rm;
                        pl_left[d]  = pl_rt[d];
                    }
                    double d1, d2, e1 = 1.0, e2 = 1.0, e3 = 1.0, e4 = 1.0;
                    block_reduce_4(loc_d1, loc_d2, loc_e1, loc_e2, s_red, d1, d2, e1, e2);
                    if (extra_uturn) {
                        double dz0, dz1;
                        block_reduce_4(loc_e3, loc_e4, 0.0, 0.0, s_red, e3, e4, dz0, dz1);
                    } else {
                        e1 = e2 = e3 = e4 = 1.0;
                    }
                    sp--;
                    if (!(d1 > 0.0 && d2 > 0.0 && e1 > 0.0 && e2 > 0.0 && e3 > 0.0 && e4 > 0.0)) {
                        valid_sub = false;
                        break;
                    }
                    tmp_j >>= 1;
                }
                if (!valid_sub) break;
            }

            if (!valid_sub) break;

            // Stan's extra checks between the old tree and the new subtree, in trajectory order
            // (bck = earlier in time, fwd = later). Uses the old ends, so compute before updating them.
            bool junction_ok = true;
            if (extra_uturn) {
                const double* rho_new = stack_rho;      // whole new subtree
                const double* pf_new  = stack_pfirst;   // first-built leaf of the new subtree
                const double* pl_new  = stack_plast;    // last-built leaf
                double loc_a1 = 0.0, loc_a2 = 0.0, loc_b1 = 0.0, loc_b2 = 0.0;
                for (int d = tid; d < D; d += BLOCK_THREADS) {
                    double minv_d = M_inv[d];
                    double rho_bck, rho_fwd, p_bck_beg, p_bck_end, p_fwd_beg, p_fwd_end;
                    if (dir == 1) {   // old tree is backward, new subtree forward
                        rho_bck = p_sum[d]; rho_fwd = rho_new[d];
                        p_bck_beg = p_minus[d]; p_bck_end = p_plus[d];
                        p_fwd_beg = pf_new[d];  p_fwd_end = pl_new[d];
                    } else {          // new subtree is backward (built outward), old tree forward
                        rho_bck = rho_new[d]; rho_fwd = p_sum[d];
                        p_bck_beg = pl_new[d];  p_bck_end = pf_new[d];
                        p_fwd_beg = p_minus[d]; p_fwd_end = p_plus[d];
                    }
                    double rx1 = rho_bck + p_fwd_beg;
                    loc_a1 += rx1 * minv_d * p_bck_beg;
                    loc_a2 += rx1 * minv_d * p_fwd_beg;
                    double rx2 = rho_fwd + p_bck_end;
                    loc_b1 += rx2 * minv_d * p_bck_end;
                    loc_b2 += rx2 * minv_d * p_fwd_end;
                }
                double a1, a2, b1, b2;
                block_reduce_4(loc_a1, loc_a2, loc_b1, loc_b2, s_red, a1, a2, b1, b2);
                junction_ok = (a1 > 0.0 && a2 > 0.0 && b1 > 0.0 && b2 > 0.0);
            }

            for (int d = tid; d < D; d += BLOCK_THREADS) {
                if (dir == -1) {
                    q_minus[d] = q_cur[d]; p_minus[d] = p_cur[d]; g_minus[d] = g_cur[d];
                } else {
                    q_plus[d]  = q_cur[d]; p_plus[d]  = p_cur[d]; g_plus[d]  = g_cur[d];
                }
            }
            __syncthreads();

            double p_accept_sub = exp(fmin(0.0, log_w_sub - log_w_sum));
            if (tid == 0) s_rand_u = rng.uniform();
            __syncthreads();
            if (s_rand_u < p_accept_sub) {
                for (int d = tid; d < D; d += BLOCK_THREADS) {
                    q_prop[d] = q_sub[d]; g_prop[d] = g_sub[d];
                }
                lp_prop = lp_sub;
            }
            log_w_sum = log_sum_exp_d(log_w_sum, log_w_sub);

            double loc_dm = 0.0, loc_dp = 0.0;
            for (int d = tid; d < D; d += BLOCK_THREADS) {
                double ps = p_sum[d] + stack_rho[d];
                p_sum[d] = ps;
                double minv_d = M_inv[d];
                loc_dm += ps * minv_d * p_minus[d];
                loc_dp += ps * minv_d * p_plus[d];
            }
            double dm, dp, z0, z1;
            block_reduce_4(loc_dm, loc_dp, 0.0, 0.0, s_red, dm, dp, z0, z1);
            if (!(dm > 0.0 && dp > 0.0 && junction_ok)) break;
        }

        for (int d = tid; d < D; d += BLOCK_THREADS) {
            q0[d] = q_prop[d]; g0[d] = g_prop[d];
        }
        lp0 = lp_prop;
        __syncthreads();

        if (iter < n_warmup) {
            double avg_acc = (n_lf > 0) ? (accept_sum / (double)n_lf) : 0.0;
            da_step++;
            double eta_w = 1.0 / ((double)da_step + da_t0);
            h_bar = (1.0 - eta_w) * h_bar + eta_w * (adapt_delta - avg_acc);
            double log_eps = da_mu - (sqrt((double)da_step) / da_gamma) * h_bar;
            double m_pow = pow((double)da_step, -da_kappa);
            log_eps_bar = m_pow * log_eps + (1.0 - m_pow) * log_eps_bar;
            eps = fmin(fmax(exp(log_eps), 1e-5), 5.0);

            if (iter >= init_buf && iter < slow_end) {
                w_count++;
                for (int d = tid; d < D; d += BLOCK_THREADS) {
                    double x = q0[d];
                    double delta = x - w_mean[d];
                    w_mean[d] += delta / (double)w_count;
                    double delta2 = x - w_mean[d];
                    w_m2[d] += delta * delta2;
                }
                __syncthreads();

                if ((iter + 1 == next_win_end) || (iter + 1 == slow_end)) {
                    if (w_count >= 5) {
                        double nw = (double)w_count;
                        for (int d = tid; d < D; d += BLOCK_THREADS) {
                            double sv = w_m2[d] / (nw - 1.0);
                            double reg_v = (nw / (nw + 5.0)) * sv + 1e-3 * (5.0 / (nw + 5.0));
                            M_inv[d]  = fmin(fmax(reg_v, 1e-5), 1e3);
                            w_mean[d] = 0.0;
                            w_m2[d]   = 0.0;
                        }
                        __syncthreads();
                    }
                    w_count = 0;
                    eps = find_reasonable_eps(stan_eps ? eps : exp(log_eps_bar), (uint32_t)(iter + 100));
                    da_mu       = log(10.0 * eps);
                    log_eps_bar = log(eps);
                    h_bar       = 0.0;
                    da_step     = 0;

                    cur_win_len *= 2;
                    next_win_end = iter + 1 + cur_win_len;
                    if (slow_end - next_win_end < 25) next_win_end = slow_end;
                }
            }
            if (iter + 1 == n_warmup) {
                eps = fmin(fmax(exp(log_eps_bar), 1e-5), 5.0);
            }
        } else {
            if (iter_div) post_div_count++;
            post_lf_count += n_lf;

            int post_it = iter - n_warmup;
            if ((post_it % thin) == 0 && saved_idx < n_post) {
                int s_global = c * n_post + saved_idx;
                int S_tot    = n_chains * n_post;

                // Store up to 12 scalar summary draws per sample:
                // [Intercept, hyper_1..hyper_{idx_z-1}, fixed_b_1..] + lp__
                if (tid == 0) {
                    double* hp = d_hyper_draws + ((size_t)b * S_tot + s_global) * 12;
                    hp[0] = q0[0];
                    int n_sc = (D < 11) ? D : 11;
                    for (int h = 1; h < n_sc; ++h) {
                        hp[h] = (h < idx_z) ? exp(q0[h]) : q0[h];
                    }
                    for (int h = n_sc; h < 11; ++h) hp[h] = 0.0;
                    hp[11] = lp0;
                }
                if (d_state_draws != nullptr) {
                    double* st = d_state_draws + ((size_t)b * S_tot + s_global) * D;
                    for (int d = tid; d < D; d += BLOCK_THREADS) st[d] = q0[d];
                }
                if (d_samp_draws != nullptr && tid == 0) {
                    // Stan order: accept_stat__, stepsize__, treedepth__, n_leapfrog__, divergent__, energy__
                    // energy__ here is the Hamiltonian at the start of the transition (fresh momentum);
                    // Stan reports it at the selected point. They differ by the energy error of the move.
                    double* sp = d_samp_draws + ((size_t)b * S_tot + s_global) * 6;
                    sp[0] = (n_lf > 0) ? (accept_sum / (double)n_lf) : 0.0;
                    sp[1] = eps;
                    sp[2] = (double)depth_reached;
                    sp[3] = (double)n_lf;
                    sp[4] = iter_div ? 1.0 : 0.0;
                    sp[5] = H0;
                }

                if (d_weights_all != nullptr) {
                    MatB* w_dst = d_weights_all + ((size_t)b * S_tot + s_global) * (M + 1);
                    if (tid == 0) w_dst[0] = (MatB)q0[0];
                    double sdgp_s   = has_gp ? exp(q0[idx_gp])     : 1.0;
                    double lscale_s = has_gp ? exp(q0[idx_gp + 1]) : 1.0;
                    double gp_c0    = hyper_priors[26];
                    for (int m = tid; m < M; m += BLOCK_THREADS) {
                        int grp = col_group[m];
                        double am = 1.0;
                        if (grp >= 1 && grp <= MAX_SD_GROUPS) {
                            am = exp(q0[grp]);
                        } else if (grp == 100) {
                            double dtmp;
                            hsgp_spectral_amp(gp_cov, D_gp, gp_c0, sdgp_s, lscale_s, col_aux[m], am, dtmp);
                        }
                        w_dst[1 + m] = (MatB)(am * q0[idx_z + m]);
                    }
                }
                saved_idx++;
                __syncthreads();
            }
        }
    }

    if (tid == 0) {
        d_diag_div[cid] = post_div_count;
        d_diag_eps[cid] = eps;
        d_diag_lf[cid]  = (double)post_lf_count / (double)(n_post * thin);
    }
}

// ---- Grid & Group Prediction Kernels - -------------------------------------
__device__ __forceinline__ double inv_link(int family_id, double eta) {
    if (family_id == 0 || family_id == 1) return 1.0 / (1.0 + exp(-eta));
    if (family_id == 2) return eta;
    return exp(eta);
}

// Prediction kernels. T is the type of the stored weights and design values: double
// in fp64 mode (predictions then computed in double), float otherwise.
__device__ __forceinline__ float  fma_t(float a, float b, float c)    { return fmaf(a, b, c); }
__device__ __forceinline__ double fma_t(double a, double b, double c) { return fma(a, b, c); }

template <typename T>
__global__ void general_basis_grid_kernel(
    int family_id, int B_shard, int G, int M, int S_tot,
    const T* __restrict__ d_weights_all,
    const T* __restrict__ d_X_grid_col,
    double theta,
    double* __restrict__ d_epred_mean,
    double* __restrict__ d_pr_exceed
) {
    int b   = blockIdx.x;
    int g   = blockIdx.y * BLOCK_THREADS + threadIdx.x;
    int tid = threadIdx.x;
    if (b >= B_shard) return;

    __shared__ T s_w[MAX_M_BASIS + 1];
    const T* w_ds  = d_weights_all + (size_t)b * S_tot * (M + 1);
    const T* X_col = d_X_grid_col  + (size_t)b * M * G;
    double sum_p = 0.0;
    int cnt_exc = 0;

    for (int s = 0; s < S_tot; ++s) {
        const T* ws = w_ds + (size_t)s * (M + 1);
        for (int m = tid; m <= M; m += BLOCK_THREADS) s_w[m] = ws[m];
        __syncthreads();
        if (g < G) {
            T eta = s_w[0];
            for (int m = 0; m < M; ++m) {
                eta = fma_t(X_col[(size_t)m * G + g], s_w[1 + m], eta);
            }
            double mu = inv_link(family_id, (double)eta);
            sum_p += mu;
            if (mu >= theta) cnt_exc++;
        }
        __syncthreads();
    }

    if (g < G) {
        size_t idx = (size_t)b * G + g;
        d_epred_mean[idx] = sum_p / (double)S_tot;
        d_pr_exceed[idx]  = (double)cnt_exc / (double)S_tot;
    }
}

// Separable 2-D HSGP grid: G_axis x G_axis points, k_gp x k_gp basis (M = k_gp^2).
// Block (b, i1, tile) covers grid row i1 and columns i2 in [tile * 128, tile * 128 + 128),
// so any G_axis and k_gp work (the earlier version silently skipped i2, m2 >= 128).
#define SEP_TILE BLOCK_THREADS
template <typename T>
__global__ void hsgp_separable_grid_kernel(
    int family_id, int B_shard, int G_axis, int k_gp, int S_tot,
    const T* __restrict__ d_weights_all,
    const T* __restrict__ d_Phi1_grid,
    const T* __restrict__ d_Phi2_grid,
    double theta,
    double* __restrict__ d_epred_mean,
    double* __restrict__ d_pr_exceed
) {
    int b    = blockIdx.x;
    int i1   = blockIdx.y;
    int i2_0 = blockIdx.z * SEP_TILE;
    int tid  = threadIdx.x;
    if (b >= B_shard || i1 >= G_axis || i2_0 >= G_axis) return;
    int n_i2 = min(SEP_TILE, G_axis - i2_0);

    int M = k_gp * k_gp;
    extern __shared__ __align__(16) unsigned char sep_smem[];
    T* s_phi1 = reinterpret_cast<T*>(sep_smem);       // [k_gp]
    T* s_phi2 = s_phi1 + k_gp;                         // [n_i2 x k_gp], this tile's rows
    T* s_u    = s_phi2 + (size_t)SEP_TILE * k_gp;      // [k_gp + 1]

    for (int m = tid; m < k_gp; m += BLOCK_THREADS) s_phi1[m] = d_Phi1_grid[((size_t)b * G_axis + i1) * k_gp + m];
    for (int idx = tid; idx < n_i2 * k_gp; idx += BLOCK_THREADS) {
        s_phi2[idx] = d_Phi2_grid[((size_t)b * G_axis + i2_0) * k_gp + idx];
    }
    __syncthreads();

    const T* w_ds = d_weights_all + (size_t)b * S_tot * (M + 1);
    double sum_p = 0.0;
    int cnt_exc = 0;

    for (int s = 0; s < S_tot; ++s) {
        const T* ws = w_ds + (size_t)s * (M + 1);
        for (int m2 = tid; m2 < k_gp; m2 += BLOCK_THREADS) {
            T acc = (T)0;
            const T* w_row = ws + 1 + m2 * k_gp;
            for (int m1 = 0; m1 < k_gp; ++m1) acc = fma_t(w_row[m1], s_phi1[m1], acc);
            s_u[m2] = acc;
        }
        if (tid == 0) s_u[k_gp] = ws[0];
        __syncthreads();

        if (tid < n_i2) {
            T eta = s_u[k_gp];
            const T* p2 = s_phi2 + tid * k_gp;
            for (int m2 = 0; m2 < k_gp; ++m2) eta = fma_t(s_u[m2], p2[m2], eta);
            double mu = inv_link(family_id, (double)eta);
            sum_p += mu;
            if (mu >= theta) cnt_exc++;
        }
        __syncthreads();
    }

    if (tid < n_i2) {
        size_t out_idx = ((size_t)b * G_axis + i1) * G_axis + i2_0 + tid;
        d_epred_mean[out_idx] = sum_p / (double)S_tot;
        d_pr_exceed[out_idx]  = (double)cnt_exc / (double)S_tot;
    }
}

template <typename T>
__global__ void group_epred_kernel(
    int family_id, int B, int N_max, int M, int S_used, int S_stride,
    const int* __restrict__ d_N_vec,
    const int* __restrict__ d_in_group,
    const T* __restrict__ d_X_col_obs,
    const T* __restrict__ d_weights_all,
    double* __restrict__ d_mean_all,
    double* __restrict__ d_mean_in,
    double* __restrict__ d_mean_out
) {
    int b   = blockIdx.x;
    int s   = blockIdx.y;
    int tid = threadIdx.x;
    if (b >= B || s >= S_used) return;

    int N = d_N_vec[b];
    const T*   X_col    = d_X_col_obs + (size_t)b * M * N_max;
    const int* in_group = d_in_group  + (size_t)b * N_max;
    const T*   ws       = d_weights_all + ((size_t)b * S_stride + s) * (M + 1);

    __shared__ T      s_w[MAX_M_BASIS + 1];
    __shared__ double s_red[4 * NUM_WARPS];

    for (int m = tid; m <= M; m += BLOCK_THREADS) s_w[m] = ws[m];
    __syncthreads();

    T beta0 = s_w[0];
    double sum_all = 0.0, sum_in = 0.0, sum_out = 0.0;
    int cnt_in = 0;

    for (int i = tid; i < N; i += BLOCK_THREADS) {
        T eta = beta0;
        for (int m = 0; m < M; ++m) eta = fma_t(X_col[m * N_max + i], s_w[1 + m], eta);
        double p = inv_link(family_id, (double)eta);
        sum_all += p;
        if (in_group[i]) { sum_in += p; cnt_in++; }
        else { sum_out += p; }
    }
    __syncthreads();

    double tot_all, tot_in, tot_out, tot_cnt_in;
    block_reduce_4(sum_all, sum_in, sum_out, (double)cnt_in, s_red,
                   tot_all, tot_in, tot_out, tot_cnt_in);

    if (tid == 0) {
        int n_in  = (int)(tot_cnt_in + 0.5);
        int n_out = N - n_in;
        size_t out_idx = (size_t)b * S_used + s;
        d_mean_all[out_idx] = (N > 0) ? (tot_all / (double)N) : 0.0;
        d_mean_in[out_idx]   = (n_in > 0) ? (tot_in / (double)n_in) : -1.0;
        d_mean_out[out_idx]  = (n_out > 0) ? (tot_out / (double)n_out) : -1.0;
    }
}

template <typename T>
__global__ void newdata_epred_kernel(
    int family_id, int B, int N_new_max, int M, int S_used, int S_stride,
    const int* __restrict__ d_N_new,
    const T* __restrict__ d_X_col_new,
    const T* __restrict__ d_weights_all,
    double* __restrict__ d_new_mean
) {
    int b   = blockIdx.x;
    int j   = blockIdx.y * BLOCK_THREADS + threadIdx.x;
    int tid = threadIdx.x;
    if (b >= B) return;

    int N_new = d_N_new[b];
    if (N_new <= 0) return;

    const T* X_col = d_X_col_new + (size_t)b * M * N_new_max;
    const T* w_tr  = d_weights_all + (size_t)b * S_stride * (M + 1);

    __shared__ T s_w[MAX_M_BASIS + 1];
    double sum_p = 0.0;

    for (int s = 0; s < S_used; ++s) {
        const T* ws = w_tr + (size_t)s * (M + 1);
        for (int m = tid; m <= M; m += BLOCK_THREADS) s_w[m] = ws[m];
        __syncthreads();
        if (j < N_new) {
            T eta = s_w[0];
            for (int m = 0; m < M; ++m) eta = fma_t(X_col[m * N_new_max + j], s_w[1 + m], eta);
            sum_p += inv_link(family_id, (double)eta);
        }
        __syncthreads();
    }

    if (j < N_new) d_new_mean[(size_t)b * N_new_max + j] = sum_p / (double)S_used;
}

// ---- Per-Device Shard Worker ------------------------------------------------
// ---- Optional full-state capture (for building brmsfit objects) -----------------
static int g_capture_state = 0;
static std::vector<double> g_state_draws, g_samp_draws;
static int g_state_B = 0, g_state_S = 0, g_state_D = 0;

BRMSCUDA_EXPORT int brmscuda_set_state_capture(int on) { g_capture_state = on ? 1 : 0; return 0; }

// Copy the captured unconstrained draws [B * S * D] and sampler stats [B * S * 6] from the last run.
BRMSCUDA_EXPORT int brmscuda_get_state(int* dims_out, double* state_out, double* samp_out) {
    dims_out[0] = g_state_B; dims_out[1] = g_state_S; dims_out[2] = g_state_D;
    if (state_out) std::copy(g_state_draws.begin(), g_state_draws.end(), state_out);
    if (samp_out)  std::copy(g_samp_draws.begin(), g_samp_draws.end(), samp_out);
    return 0;
}

// Copy rows lo..hi (0-based) of the captured draws: out is [(hi-lo+1) x S x B].
BRMSCUDA_EXPORT int brmscuda_get_state_rows(int lo, int hi, double* out) {
    const int D = g_state_D, n = hi - lo + 1;
    if (lo < 0 || hi >= D || n < 1 || g_state_draws.empty()) return -1;
    const size_t SB = (size_t)g_state_S * g_state_B;
    for (size_t j = 0; j < SB; ++j)
        for (int r = 0; r < n; ++r) out[(size_t)r + n * j] = g_state_draws[(size_t)(lo + r) + (size_t)D * j];
    return 0;
}

// ---- Rank-normalised split-Rhat on the host, multithreaded ----------------------
// Same computation as R's .rhat_rank_arr() (Vehtari et al. 2021, as posterior::rhat()):
// max of bulk and folded split-Rhat, average ranks for ties, NaN for non-finite or
// constant draws, Inf when every chain is constant but chains differ.
// Normal scores come from `qtab` (computed in R with qnorm): for a split-chain sample of
// size S, an average rank r maps to qtab[2r - 1] = qnorm((r - 3/8) / (S + 1/4)).

// z[i] = normal score of the average rank of v[i] among v[0..S-1].
static void rhat_zscore(const double* v, int S, const double* qtab, int* idx, double* z) {
    for (int i = 0; i < S; ++i) idx[i] = i;
    std::sort(idx, idx + S, [v](int a, int b) { return v[a] < v[b]; });
    int i = 0;
    while (i < S) {
        int j = i + 1;
        while (j < S && v[idx[j]] == v[idx[i]]) ++j;
        const double q = qtab[i + j];          // twice the average rank (i+1+j)/2, minus 1
        for (int t = i; t < j; ++t) z[idx[t]] = q;
        i = j;
    }
}

// Split-Rhat of Z: K columns of length `half` (column-major).
static double rhat_basic(const double* Z, int half, int K, double* cm) {
    double mcm = 0.0;
    for (int k = 0; k < K; ++k) {
        double s = 0.0;
        for (int i = 0; i < half; ++i) s += Z[(size_t)k * half + i];
        cm[k] = s / half;
        mcm += cm[k];
    }
    mcm /= K;
    double w = 0.0, b = 0.0;
    for (int k = 0; k < K; ++k) {
        double s = 0.0;
        for (int i = 0; i < half; ++i) { const double d = Z[(size_t)k * half + i] - cm[k]; s += d * d; }
        w += s / (half - 1);
        b += (cm[k] - mcm) * (cm[k] - mcm);
    }
    w /= K;
    b = half * b / (K - 1);
    if (w <= 1e-12 * (w + b)) return b > 0 ? INFINITY : NAN;
    return sqrt(((half - 1.0) / half * w + b / half) / w);
}

// src: [P x (n_iter * C) x B], column-major, iterations fastest within a chain. NULL means
// the draws captured by the last run. Rows exp_lo..exp_hi (0-based) are exp()-ed first
// (scales stored on the log scale). out: [P x B]. nthreads <= 0: all hardware threads.
BRMSCUDA_EXPORT int brmscuda_rhat(const double* src, int P, int n_iter, int C, int B,
                                  int exp_lo, int exp_hi, const double* qtab, int nthreads, double* out) {
    const size_t S_tot = (size_t)n_iter * C;
    if (!src) {
        if ((size_t)g_state_D * g_state_S * g_state_B != (size_t)P * S_tot * B || g_state_draws.empty()) return -1;
        src = g_state_draws.data();
    }
    const size_t n_cols = (size_t)P * B;
    const int half = n_iter / 2;
    if (half < 2 || C < 1) {
        for (size_t c = 0; c < n_cols; ++c) out[c] = NAN;
        return 0;
    }
    const int K = 2 * C, S = half * K, L = n_iter * C;
    int nt = nthreads > 0 ? nthreads : (int)std::thread::hardware_concurrency();
    if (nt < 1) nt = 1;
    if ((size_t)nt > n_cols) nt = (int)n_cols;
    std::atomic<size_t> next(0);
    auto worker = [&]() {
        std::vector<double> x(L), xs(S), f(S), z(S), cm(K);
        std::vector<int> idx(S);
        for (;;) {
            const size_t c = next.fetch_add(1);
            if (c >= n_cols) break;
            const size_t p = c % P, b = c / P;
            const bool ex = (int)p >= exp_lo && (int)p <= exp_hi;
            bool finite = true;
            for (int s = 0; s < L; ++s) {
                double v = src[p + (size_t)P * (s + S_tot * b)];
                if (ex) v = exp(v);
                if (!std::isfinite(v)) { finite = false; break; }
                x[s] = v;
            }
            if (!finite) { out[c] = NAN; continue; }
            // Split chains: column 2k = first half of chain k, 2k+1 = its second half.
            for (int k = 0; k < C; ++k)
                for (int i = 0; i < half; ++i) {
                    xs[(size_t)(2 * k) * half + i]     = x[(size_t)k * n_iter + i];
                    xs[(size_t)(2 * k + 1) * half + i] = x[(size_t)k * n_iter + n_iter - half + i];
                }
            // Median and constant check over all draws.
            double lo = x[0], hi = x[0];
            for (int s = 1; s < L; ++s) { lo = std::min(lo, x[s]); hi = std::max(hi, x[s]); }
            if (!(hi > lo)) { out[c] = NAN; continue; }
            std::nth_element(x.begin(), x.begin() + L / 2, x.end());
            double med = x[L / 2];
            if (L % 2 == 0) med = (med + *std::max_element(x.begin(), x.begin() + L / 2)) / 2;
            rhat_zscore(xs.data(), S, qtab, idx.data(), z.data());
            const double rb = rhat_basic(z.data(), half, K, cm.data());
            for (int s = 0; s < S; ++s) f[s] = fabs(xs[s] - med);
            rhat_zscore(f.data(), S, qtab, idx.data(), z.data());
            const double rf = rhat_basic(z.data(), half, K, cm.data());
            out[c] = std::isnan(rb) ? rf : (std::isnan(rf) ? rb : std::max(rb, rf));
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < nt; ++t) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
    return 0;
}

// ---- Per-device NUTS kernel variant (chains per SM), set by brmscuda_tune() -----
static int g_nuts_minb[64] = {0};

template <typename F, typename B, int MINB, typename... A>
static void launch_nuts_t(int grid, size_t smem, A... a) {
    composable_nuts_kernel<F, B, MINB><<<grid, BLOCK_THREADS, smem>>>(a...);
}
template <typename F, typename B, typename... A>
static void launch_nuts(int minb, int grid, size_t smem, A... a) {
    switch (minb) {
        case 4:  launch_nuts_t<F, B, 4>(grid, smem, a...);  break;
        case 12: launch_nuts_t<F, B, 12>(grid, smem, a...); break;
        default: launch_nuts_t<F, B, 8>(grid, smem, a...);  break;
    }
}
template <typename F, typename B, int MINB>
static cudaError_t nuts_occ_t(int* nb, size_t smem) {
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(nb, composable_nuts_kernel<F, B, MINB>, BLOCK_THREADS, smem);
}
template <typename F, typename B>
static cudaError_t nuts_occ(int minb, int* nb, size_t smem) {
    switch (minb) {
        case 4:  return nuts_occ_t<F, B, 4>(nb, smem);
        case 12: return nuts_occ_t<F, B, 12>(nb, smem);
        default: return nuts_occ_t<F, B, 8>(nb, smem);
    }
}

BRMSCUDA_EXPORT int brmscuda_set_nuts_variant(int dev, int minb) {
    if (dev < 0 || dev >= 64) return -1;
    if (minb != 0 && minb != 4 && minb != 8 && minb != 12) return -2;
    g_nuts_minb[dev] = minb;
    return 0;
}

// Resident chains per SM for a variant/precision/model size on a device, and its SM count.
BRMSCUDA_EXPORT int brmscuda_nuts_occupancy(int dev, int M, int N_max, int prec, int minb,
                                            int* blocks_per_sm, int* sm_count) {
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return -1;
    *sm_count = p.multiProcessorCount;
    cudaError_t e;
    if (prec == 1)      e = nuts_occ<float, float>(minb, blocks_per_sm, nuts_smem_bytes(M, N_max, true, true));
    else if (prec == 2) e = nuts_occ<double, float>(minb, blocks_per_sm, nuts_smem_bytes(M, N_max, false, true));
    else                e = nuts_occ<double, double>(minb, blocks_per_sm, nuts_smem_bytes(M, N_max, false, false));
    return (e == cudaSuccess) ? 0 : -2;
}

// Frees the registered device pointers when it goes out of scope, so every exit path
// (including a failed CUDA call) releases what was allocated.
struct DevFree {
    std::vector<void**> p;
    template <typename T> void add(T** ptr) { p.push_back(reinterpret_cast<void**>(ptr)); }
    ~DevFree() { for (void** q : p) if (*q) { cudaFree(*q); *q = nullptr; } }
};

static int run_shard_composable(
    int dev_id,
    int b_start,
    int B_shard,
    const int* spec_ints_host, // [8]
    const int* N_vec,
    int N_max,
    int M,
    int D,
    const double* X_row_host,
    const double* Y_host,
    const int* trials_host,
    const int* col_group_host,
    const double* col_aux_host,
    const double* fixed_priors_host,
    const double* hyper_priors_host,
    int n_chains,
    int n_warmup,
    int n_post,
    int thin,
    double adapt_delta,
    int max_treedepth,
    int use_fp32_gemv,
    const uint64_t* seeds_host,
    int grid_mode, // 0 = none, 1 = general [G x M], 2 = separable 2D HSGP [G_axis x k_gp]
    int G,
    int G_axis,
    int k_gp,
    const double* grid_in1_host,
    const double* grid_in2_host,
    double theta_grid,
    int copy_weights_host,
    double* grid_mean_out,
    double* grid_exc_out,
    double* hyper_out,
    double* weights_out,
    int* diag_div_out,
    double* diag_eps_out,
    double* diag_lf_out,
    double* dev_ms_out,
    char* err_buf
) {
    if (B_shard <= 0) { *dev_ms_out = 0.0; return 0; }
    auto t0 = std::chrono::high_resolution_clock::now();

    #define CUDA_CHK(call) do { \
        cudaError_t _e = (call); \
        if (_e != cudaSuccess) { \
            snprintf(err_buf, 255, "CUDA error on dev %d (%s:%d): %s", dev_id, __FILE__, __LINE__, cudaGetErrorString(_e)); \
            return -2; \
        } \
    } while (0)

    CUDA_CHK(cudaSetDevice(dev_id));

    int S_tot = n_chains * n_post;
    int need_w = (grid_mode != 0 || copy_weights_host != 0) ? 1 : 0;
    size_t x_elems = (size_t)B_shard * N_max * M;
    const double* X_row_sh = X_row_host + (size_t)b_start * N_max * M;

    int*    d_spec = nullptr;
    int*    d_N = nullptr;
    double* d_Y = nullptr;
    int*    d_trials = nullptr;
    int*    d_cgrp = nullptr;
    double* d_caux = nullptr;
    double* d_fpri = nullptr;
    double* d_hpri = nullptr;
    uint64_t* d_seeds = nullptr;
    double* d_ws = nullptr;
    void*   d_weights = nullptr;            // double in fp64 mode, float otherwise
    const bool w64 = (use_fp32_gemv == 0);
    const size_t w_elt = w64 ? sizeof(double) : sizeof(float);
    double* d_hyper = nullptr;
    int*    d_div = nullptr;
    double* d_eps = nullptr;
    double* d_lf = nullptr;
    double* d_X_col_f64 = nullptr;
    double* d_X_row_f64 = nullptr;
    float*  d_X_col_f32 = nullptr;
    float*  d_X_row_f32 = nullptr;
    DevFree guard;
    guard.add(&d_spec); guard.add(&d_N); guard.add(&d_Y); guard.add(&d_trials); guard.add(&d_cgrp);
    guard.add(&d_caux); guard.add(&d_fpri); guard.add(&d_hpri); guard.add(&d_seeds); guard.add(&d_ws);
    guard.add(&d_weights); guard.add(&d_hyper); guard.add(&d_div); guard.add(&d_eps); guard.add(&d_lf);
    guard.add(&d_X_col_f64); guard.add(&d_X_row_f64); guard.add(&d_X_col_f32); guard.add(&d_X_row_f32);

    size_t m_alloc = (M > 0) ? (size_t)M : 1;
    CUDA_CHK(cudaMalloc(&d_spec, 8 * sizeof(int)));
    CUDA_CHK(cudaMalloc(&d_N, B_shard * sizeof(int)));
    CUDA_CHK(cudaMalloc(&d_Y, (size_t)B_shard * N_max * sizeof(double)));
    CUDA_CHK(cudaMalloc(&d_cgrp, m_alloc * sizeof(int)));
    CUDA_CHK(cudaMalloc(&d_fpri, 3 * m_alloc * sizeof(double)));
    CUDA_CHK(cudaMalloc(&d_hpri, 32 * sizeof(double)));
    CUDA_CHK(cudaMalloc(&d_seeds, B_shard * sizeof(uint64_t)));

    CUDA_CHK(cudaMemcpy(d_spec, spec_ints_host, 8 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_N, N_vec + b_start, B_shard * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_Y, Y_host + (size_t)b_start * N_max, (size_t)B_shard * N_max * sizeof(double), cudaMemcpyHostToDevice));
    if (M > 0) {
        CUDA_CHK(cudaMemcpy(d_cgrp, col_group_host, M * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_fpri, fixed_priors_host, 3 * M * sizeof(double), cudaMemcpyHostToDevice));
    }
    CUDA_CHK(cudaMemcpy(d_hpri, hyper_priors_host, 32 * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_seeds, seeds_host + b_start, B_shard * sizeof(uint64_t), cudaMemcpyHostToDevice));

    if (trials_host != nullptr) {
        CUDA_CHK(cudaMalloc(&d_trials, (size_t)B_shard * N_max * sizeof(int)));
        CUDA_CHK(cudaMemcpy(d_trials, trials_host + (size_t)b_start * N_max, (size_t)B_shard * N_max * sizeof(int), cudaMemcpyHostToDevice));
    }
    if (col_aux_host != nullptr) {
        CUDA_CHK(cudaMalloc(&d_caux, (size_t)B_shard * M * sizeof(double)));
        CUDA_CHK(cudaMemcpy(d_caux, col_aux_host + (size_t)b_start * M, (size_t)B_shard * M * sizeof(double), cudaMemcpyHostToDevice));
    }

    if (M > 0) {
        const bool need_f32_row = (use_fp32_gemv == 1 || use_fp32_gemv == 2);
        const bool need_f32_col = (use_fp32_gemv == 1);
        if (need_f32_row || need_f32_col) {
            std::vector<float> h_row(need_f32_row ? x_elems : 0);
            std::vector<float> h_col(need_f32_col ? x_elems : 0);
            for (int b = 0; b < B_shard; ++b) {
                for (int i = 0; i < N_max; ++i) {
                    for (int m = 0; m < M; ++m) {
                        float v = (float)X_row_sh[((size_t)b * N_max + i) * M + m];
                        if (need_f32_row) h_row[((size_t)b * N_max + i) * M + m] = v;
                        if (need_f32_col) h_col[((size_t)b * M + m) * N_max + i] = v;
                    }
                }
            }
            if (need_f32_row) {
                CUDA_CHK(cudaMalloc(&d_X_row_f32, x_elems * sizeof(float)));
                CUDA_CHK(cudaMemcpy(d_X_row_f32, h_row.data(), x_elems * sizeof(float), cudaMemcpyHostToDevice));
            }
            if (need_f32_col) {
                CUDA_CHK(cudaMalloc(&d_X_col_f32, x_elems * sizeof(float)));
                CUDA_CHK(cudaMemcpy(d_X_col_f32, h_col.data(), x_elems * sizeof(float), cudaMemcpyHostToDevice));
            }
        }
        if (use_fp32_gemv == 0 || use_fp32_gemv == 2) {
            std::vector<double> h_col(x_elems);
            for (int b = 0; b < B_shard; ++b) {
                for (int i = 0; i < N_max; ++i) {
                    for (int m = 0; m < M; ++m) {
                        h_col[((size_t)b * M + m) * N_max + i] = X_row_sh[((size_t)b * N_max + i) * M + m];
                    }
                }
            }
            if (use_fp32_gemv == 0) {
                CUDA_CHK(cudaMalloc(&d_X_row_f64, x_elems * sizeof(double)));
                CUDA_CHK(cudaMemcpy(d_X_row_f64, X_row_sh, x_elems * sizeof(double), cudaMemcpyHostToDevice));
            }
            CUDA_CHK(cudaMalloc(&d_X_col_f64, x_elems * sizeof(double)));
            CUDA_CHK(cudaMemcpy(d_X_col_f64, h_col.data(), x_elems * sizeof(double), cudaMemcpyHostToDevice));
        }
    }

    CUDA_CHK(cudaMalloc(&d_ws, (size_t)B_shard * n_chains * TOTAL_WS_SLOTS * D * sizeof(double)));
    if (need_w) {
        CUDA_CHK(cudaMalloc(&d_weights, (size_t)B_shard * S_tot * (M + 1) * w_elt));
    }
    CUDA_CHK(cudaMalloc(&d_hyper, (size_t)B_shard * S_tot * 12 * sizeof(double)));
    CUDA_CHK(cudaMalloc(&d_div,   (size_t)B_shard * n_chains * sizeof(int)));
    CUDA_CHK(cudaMalloc(&d_eps,   (size_t)B_shard * n_chains * sizeof(double)));
    CUDA_CHK(cudaMalloc(&d_lf,    (size_t)B_shard * n_chains * sizeof(double)));
    double* d_state = nullptr;
    double* d_samp  = nullptr;
    guard.add(&d_state); guard.add(&d_samp);
    if (g_capture_state) {
        CUDA_CHK(cudaMalloc(&d_state, (size_t)B_shard * S_tot * D * sizeof(double)));
        CUDA_CHK(cudaMalloc(&d_samp,  (size_t)B_shard * S_tot * 6 * sizeof(double)));
    }

    int tot_chains = B_shard * n_chains;
    int minb = (dev_id >= 0 && dev_id < 64 && g_nuts_minb[dev_id] > 0) ? g_nuts_minb[dev_id] : NUTS_DEFAULT_MINB;
    if (use_fp32_gemv == 1) {
        launch_nuts<float, float>(minb, tot_chains, nuts_smem_bytes(M, N_max, true, true),
            (const int*)d_spec, B_shard, n_chains, (const int*)d_N, N_max, M, D,
            (const float*)d_X_col_f32, (const float*)d_X_row_f32, (const double*)d_Y, (const int*)d_trials,
            (const int*)d_cgrp, (const double*)d_caux, (const double*)d_fpri, (const double*)d_hpri,
            n_warmup, n_post, thin, adapt_delta, max_treedepth,
            (const uint64_t*)d_seeds, d_ws, need_w, (float*)d_weights, d_hyper, d_div, d_eps, d_lf, d_state, d_samp);
    } else if (use_fp32_gemv == 2) {
        launch_nuts<double, float>(minb, tot_chains, nuts_smem_bytes(M, N_max, false, true),
            (const int*)d_spec, B_shard, n_chains, (const int*)d_N, N_max, M, D,
            (const double*)d_X_col_f64, (const float*)d_X_row_f32, (const double*)d_Y, (const int*)d_trials,
            (const int*)d_cgrp, (const double*)d_caux, (const double*)d_fpri, (const double*)d_hpri,
            n_warmup, n_post, thin, adapt_delta, max_treedepth,
            (const uint64_t*)d_seeds, d_ws, need_w, (float*)d_weights, d_hyper, d_div, d_eps, d_lf, d_state, d_samp);
    } else {
        launch_nuts<double, double>(minb, tot_chains, nuts_smem_bytes(M, N_max, false, false),
            (const int*)d_spec, B_shard, n_chains, (const int*)d_N, N_max, M, D,
            (const double*)d_X_col_f64, (const double*)d_X_row_f64, (const double*)d_Y, (const int*)d_trials,
            (const int*)d_cgrp, (const double*)d_caux, (const double*)d_fpri, (const double*)d_hpri,
            n_warmup, n_post, thin, adapt_delta, max_treedepth,
            (const uint64_t*)d_seeds, d_ws, need_w, (double*)d_weights, d_hyper, d_div, d_eps, d_lf, d_state, d_samp);
    }
    CUDA_CHK(cudaGetLastError());

    double* d_gmean = nullptr;
    double* d_gexc  = nullptr;
    void*   d_g1    = nullptr;
    void*   d_g2    = nullptr;
    guard.add(&d_gmean); guard.add(&d_gexc); guard.add(&d_g1); guard.add(&d_g2);
    int family_id   = spec_ints_host[0];

    if (grid_mode == 1 && G > 0) {
        CUDA_CHK(cudaMalloc(&d_gmean, (size_t)B_shard * G * sizeof(double)));
        CUDA_CHK(cudaMalloc(&d_gexc,  (size_t)B_shard * G * sizeof(double)));
        size_t g_elems = (size_t)B_shard * G * M;
        const double* src = grid_in1_host + (size_t)b_start * G * M;
        CUDA_CHK(cudaMalloc(&d_g1, (g_elems ? g_elems : 1) * w_elt));
        dim3 gdim(B_shard, (G + BLOCK_THREADS - 1) / BLOCK_THREADS);
        if (w64) {
            std::vector<double> hg_col(g_elems);
            for (int b = 0; b < B_shard; ++b) for (int g = 0; g < G; ++g) for (int m = 0; m < M; ++m)
                hg_col[((size_t)b * M + m) * G + g] = src[((size_t)b * G + g) * M + m];
            if (g_elems) CUDA_CHK(cudaMemcpy(d_g1, hg_col.data(), g_elems * w_elt, cudaMemcpyHostToDevice));
            general_basis_grid_kernel<double><<<gdim, BLOCK_THREADS>>>(
                family_id, B_shard, G, M, S_tot, (const double*)d_weights, (const double*)d_g1, theta_grid, d_gmean, d_gexc);
        } else {
            std::vector<float> hg_col(g_elems);
            for (int b = 0; b < B_shard; ++b) for (int g = 0; g < G; ++g) for (int m = 0; m < M; ++m)
                hg_col[((size_t)b * M + m) * G + g] = (float)src[((size_t)b * G + g) * M + m];
            if (g_elems) CUDA_CHK(cudaMemcpy(d_g1, hg_col.data(), g_elems * w_elt, cudaMemcpyHostToDevice));
            general_basis_grid_kernel<float><<<gdim, BLOCK_THREADS>>>(
                family_id, B_shard, G, M, S_tot, (const float*)d_weights, (const float*)d_g1, theta_grid, d_gmean, d_gexc);
        }
        CUDA_CHK(cudaGetLastError());
    } else if (grid_mode == 2 && G_axis > 0) {
        if (k_gp < 1 || (long long)k_gp * k_gp != M || (long long)G_axis * G_axis != G || grid_in2_host == nullptr) {
            snprintf(err_buf, 255, "separable grid needs M = k_gp^2 (M=%d, k_gp=%d), G = G_axis^2 (G=%d, G_axis=%d) and grid_in2",
                     M, k_gp, G, G_axis);
            return -12;
        }
        CUDA_CHK(cudaMalloc(&d_gmean, (size_t)B_shard * G * sizeof(double)));
        CUDA_CHK(cudaMalloc(&d_gexc,  (size_t)B_shard * G * sizeof(double)));
        size_t g_elems = (size_t)B_shard * G_axis * k_gp;
        const double* s1 = grid_in1_host + (size_t)b_start * G_axis * k_gp;
        const double* s2 = grid_in2_host + (size_t)b_start * G_axis * k_gp;
        CUDA_CHK(cudaMalloc(&d_g1, g_elems * w_elt));
        CUDA_CHK(cudaMalloc(&d_g2, g_elems * w_elt));
        dim3 gdim(B_shard, G_axis, (G_axis + SEP_TILE - 1) / SEP_TILE);
        size_t smem = (size_t)(k_gp + (size_t)SEP_TILE * k_gp + k_gp + 1) * w_elt;
        if (smem > 48 * 1024) {
            snprintf(err_buf, 255, "separable grid: k_gp=%d needs %zu bytes of shared memory (limit 48 KB)", k_gp, smem);
            return -12;
        }
        if (w64) {
            CUDA_CHK(cudaMemcpy(d_g1, s1, g_elems * w_elt, cudaMemcpyHostToDevice));
            CUDA_CHK(cudaMemcpy(d_g2, s2, g_elems * w_elt, cudaMemcpyHostToDevice));
            hsgp_separable_grid_kernel<double><<<gdim, BLOCK_THREADS, smem>>>(
                family_id, B_shard, G_axis, k_gp, S_tot, (const double*)d_weights, (const double*)d_g1,
                (const double*)d_g2, theta_grid, d_gmean, d_gexc);
        } else {
            std::vector<float> hg1(g_elems), hg2(g_elems);
            for (size_t idx = 0; idx < g_elems; ++idx) { hg1[idx] = (float)s1[idx]; hg2[idx] = (float)s2[idx]; }
            CUDA_CHK(cudaMemcpy(d_g1, hg1.data(), g_elems * w_elt, cudaMemcpyHostToDevice));
            CUDA_CHK(cudaMemcpy(d_g2, hg2.data(), g_elems * w_elt, cudaMemcpyHostToDevice));
            hsgp_separable_grid_kernel<float><<<gdim, BLOCK_THREADS, smem>>>(
                family_id, B_shard, G_axis, k_gp, S_tot, (const float*)d_weights, (const float*)d_g1,
                (const float*)d_g2, theta_grid, d_gmean, d_gexc);
        }
        CUDA_CHK(cudaGetLastError());
    }

    CUDA_CHK(cudaDeviceSynchronize());

    if (grid_mode != 0 && G > 0) {
        CUDA_CHK(cudaMemcpy(grid_mean_out + (size_t)b_start * G, d_gmean, (size_t)B_shard * G * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHK(cudaMemcpy(grid_exc_out  + (size_t)b_start * G, d_gexc,  (size_t)B_shard * G * sizeof(double), cudaMemcpyDeviceToHost));
    }
    CUDA_CHK(cudaMemcpy(hyper_out + (size_t)b_start * S_tot * 12, d_hyper, (size_t)B_shard * S_tot * 12 * sizeof(double), cudaMemcpyDeviceToHost));
    if (g_capture_state) {
        CUDA_CHK(cudaMemcpy(g_state_draws.data() + (size_t)b_start * S_tot * D, d_state,
                            (size_t)B_shard * S_tot * D * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHK(cudaMemcpy(g_samp_draws.data() + (size_t)b_start * S_tot * 6, d_samp,
                            (size_t)B_shard * S_tot * 6 * sizeof(double), cudaMemcpyDeviceToHost));
    }
    if (copy_weights_host != 0 && weights_out != nullptr) {
        size_t nw = (size_t)B_shard * S_tot * (M + 1);
        double* dst = weights_out + (size_t)b_start * S_tot * (M + 1);
        if (w64) {
            CUDA_CHK(cudaMemcpy(dst, d_weights, nw * sizeof(double), cudaMemcpyDeviceToHost));
        } else {
            std::vector<float> tmp(nw);
            CUDA_CHK(cudaMemcpy(tmp.data(), d_weights, nw * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t k = 0; k < nw; ++k) dst[k] = (double)tmp[k];
        }
    }
    CUDA_CHK(cudaMemcpy(diag_div_out + (size_t)b_start * n_chains, d_div, (size_t)B_shard * n_chains * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(diag_eps_out + (size_t)b_start * n_chains, d_eps, (size_t)B_shard * n_chains * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(diag_lf_out  + (size_t)b_start * n_chains, d_lf,  (size_t)B_shard * n_chains * sizeof(double), cudaMemcpyDeviceToHost));

    // device buffers are freed by `guard`

    auto t1 = std::chrono::high_resolution_clock::now();
    *dev_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
    #undef CUDA_CHK
    return 0;
}

// ---- Exported C ABI ---------------------------------------------------------
BRMSCUDA_EXPORT int brmscuda_run_batch(
    const int* spec_ints, // [8]: [family_id, n_sd, has_gp, gp_cov, D_gp, has_sigma, idx_gp, idx_z]
    int B,
    const int* N_vec,
    int N_max,
    int M,
    int D,
    const double* X_row_host,
    const double* Y_host,
    const int* trials_host,
    const int* col_group_host,
    const double* col_aux_host,
    const double* fixed_priors_host,
    const double* hyper_priors_host,
    int n_chains,
    int n_warmup,
    int n_post,
    int thin,
    double adapt_delta,
    int max_treedepth,
    int use_fp32_gemv,
    const uint64_t* seeds_host,
    int grid_mode,
    int G,
    int G_axis,
    int k_gp,
    const double* grid_in1_host,
    const double* grid_in2_host,
    double theta_grid,
    int weights_mode, // 0 = discard, 1 = copy out, 2 = cache for brmscuda_group_epred()
    const int* device_ids,
    const double* device_weights,
    int n_devices,
    double* grid_mean_out,
    double* grid_exc_out,
    double* hyper_out,
    double* weights_out,
    int* diag_div_out,
    double* diag_eps_out,
    double* diag_lf_out,
    double* dev_ms_out,
    char* err_out
) {
    if (N_max > MAX_N_OBS) {
        snprintf(err_out, 255, "N_max=%d exceeds MAX_N_OBS=%d", N_max, MAX_N_OBS);
        return -10;
    }
    if (M > MAX_M_BASIS) {
        snprintf(err_out, 255, "M=%d exceeds MAX_M_BASIS=%d", M, MAX_M_BASIS);
        return -11;
    }

    int S_tot = n_chains * n_post;
    double* dst_weights = weights_out;
    int copy_w = (weights_mode != 0) ? 1 : 0;
    if (weights_mode == 2) {
        g_cached_weights.resize((size_t)B * S_tot * (M + 1));
        g_cached_B = B; g_cached_S = S_tot; g_cached_M = M; g_cached_fp64 = (use_fp32_gemv == 0);
        dst_weights = g_cached_weights.data();
    }

    if (g_capture_state) {
        g_state_draws.assign((size_t)B * S_tot * D, 0.0);
        g_samp_draws.assign((size_t)B * S_tot * 6, 0.0);
        g_state_B = B; g_state_S = S_tot; g_state_D = D;
    }
    int use_ndev = (n_devices > 1 && B >= 8) ? n_devices : 1;
    std::vector<int> starts(use_ndev, 0), counts(use_ndev, 0);
    if (use_ndev == 1) {
        starts[0] = 0; counts[0] = B;
    } else {
        double w_tot = 0.0;
        for (int d = 0; d < use_ndev; ++d) w_tot += device_weights[d];
        int acc = 0;
        for (int d = 0; d < use_ndev; ++d) {
            starts[d] = acc;
            int cnt = (d == use_ndev - 1) ? (B - acc) : (int)llround((double)B * (device_weights[d] / w_tot));
            if (cnt < 0) cnt = 0;
            if (acc + cnt > B) cnt = B - acc;
            counts[d] = cnt;
            acc += cnt;
        }
    }

    std::vector<int> rc(use_ndev, 0);
    std::vector<char> errs(use_ndev * 256, 0);
    std::vector<std::thread> workers;

    for (int d = 0; d < use_ndev; ++d) {
        workers.emplace_back([&, d]() {
            rc[d] = run_shard_composable(
                device_ids[d], starts[d], counts[d], spec_ints,
                N_vec, N_max, M, D, X_row_host, Y_host, trials_host,
                col_group_host, col_aux_host, fixed_priors_host, hyper_priors_host,
                n_chains, n_warmup, n_post, thin, adapt_delta, max_treedepth, use_fp32_gemv,
                seeds_host, grid_mode, G, G_axis, k_gp, grid_in1_host, grid_in2_host,
                theta_grid, copy_w, grid_mean_out, grid_exc_out, hyper_out, dst_weights,
                diag_div_out, diag_eps_out, diag_lf_out, &dev_ms_out[d], &errs[d * 256]
            );
        });
    }
    for (auto& th : workers) th.join();

    for (int d = 0; d < use_ndev; ++d) {
        if (rc[d] != 0) {
            if (weights_mode == 2) {
                g_cached_weights.clear(); g_cached_B = g_cached_S = g_cached_M = 0;
            }
            if (g_capture_state) {
                g_state_draws.clear(); g_samp_draws.clear(); g_state_B = g_state_S = g_state_D = 0;
            }
            strncpy(err_out, &errs[d * 256], 255);
            return rc[d];
        }
    }
    return 0;
}

// Device buffers freed on every exit path (also on CUDA errors).
struct DevBufs {
    std::vector<void*> p;
    template <typename T> cudaError_t alloc(T** ptr, size_t bytes) {
        cudaError_t e = cudaMalloc((void**)ptr, bytes ? bytes : 1);
        if (e == cudaSuccess) p.push_back((void*)*ptr);
        return e;
    }
    ~DevBufs() { for (void* q : p) cudaFree(q); }
};

template <typename T>
static int group_epred_impl(
    int family_id, int B, int N_max, int N_new_max, int M, int S_used, int S_stride,
    const int* N_vec, const int* in_group_host, const double* X_obs_row_host,
    const int* N_new_vec, const double* X_new_row_host,
    double* mean_all_host, double* mean_in_host, double* mean_out_host,
    double* new_mean_host, char* err_out
) {
    #define CUDA_CHK2(call) do { \
        cudaError_t _e = (call); \
        if (_e != cudaSuccess) { snprintf(err_out, 255, "CUDA error: %s", cudaGetErrorString(_e)); return -21; } \
    } while (0)
    DevBufs bufs;
    std::vector<T> h_w(g_cached_weights.size());
    for (size_t k = 0; k < h_w.size(); ++k) h_w[k] = (T)g_cached_weights[k];
    std::vector<T> h_obs_col((size_t)B * M * N_max);
    for (int b = 0; b < B; ++b)
        for (int i = 0; i < N_max; ++i)
            for (int m = 0; m < M; ++m)
                h_obs_col[((size_t)b * M + m) * N_max + i] = (T)X_obs_row_host[((size_t)b * N_max + i) * M + m];

    T *d_w = nullptr, *d_obs = nullptr;
    int *d_N = nullptr, *d_ingrp = nullptr;
    double *d_all = nullptr, *d_in = nullptr, *d_out = nullptr;
    CUDA_CHK2(bufs.alloc(&d_w,   h_w.size() * sizeof(T)));
    CUDA_CHK2(bufs.alloc(&d_obs, h_obs_col.size() * sizeof(T)));
    CUDA_CHK2(bufs.alloc(&d_N,   B * sizeof(int)));
    CUDA_CHK2(bufs.alloc(&d_ingrp, (size_t)B * N_max * sizeof(int)));
    CUDA_CHK2(bufs.alloc(&d_all, (size_t)B * S_used * sizeof(double)));
    CUDA_CHK2(bufs.alloc(&d_in,  (size_t)B * S_used * sizeof(double)));
    CUDA_CHK2(bufs.alloc(&d_out, (size_t)B * S_used * sizeof(double)));
    CUDA_CHK2(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(T), cudaMemcpyHostToDevice));
    if (!h_obs_col.empty()) CUDA_CHK2(cudaMemcpy(d_obs, h_obs_col.data(), h_obs_col.size() * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHK2(cudaMemcpy(d_N, N_vec, B * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHK2(cudaMemcpy(d_ingrp, in_group_host, (size_t)B * N_max * sizeof(int), cudaMemcpyHostToDevice));

    dim3 pgrid(B, S_used);
    group_epred_kernel<T><<<pgrid, BLOCK_THREADS>>>(
        family_id, B, N_max, M, S_used, S_stride, d_N, d_ingrp, d_obs, d_w, d_all, d_in, d_out);
    CUDA_CHK2(cudaGetLastError());

    int* d_nnew = nullptr; T* d_new = nullptr; double* d_pmn = nullptr;
    if (N_new_max > 0) {
        std::vector<T> h_new((size_t)B * M * N_new_max, (T)0);
        for (int b = 0; b < B; ++b) {
            int np = N_new_vec[b];
            for (int j = 0; j < np; ++j)
                for (int m = 0; m < M; ++m)
                    h_new[((size_t)b * M + m) * N_new_max + j] = (T)X_new_row_host[((size_t)b * N_new_max + j) * M + m];
        }
        CUDA_CHK2(bufs.alloc(&d_nnew, B * sizeof(int)));
        CUDA_CHK2(bufs.alloc(&d_new,  h_new.size() * sizeof(T)));
        CUDA_CHK2(bufs.alloc(&d_pmn,  (size_t)B * N_new_max * sizeof(double)));
        CUDA_CHK2(cudaMemset(d_pmn, 0, (size_t)B * N_new_max * sizeof(double)));
        CUDA_CHK2(cudaMemcpy(d_nnew, N_new_vec, B * sizeof(int), cudaMemcpyHostToDevice));
        if (!h_new.empty()) CUDA_CHK2(cudaMemcpy(d_new, h_new.data(), h_new.size() * sizeof(T), cudaMemcpyHostToDevice));
        dim3 newgrid(B, (N_new_max + BLOCK_THREADS - 1) / BLOCK_THREADS);
        newdata_epred_kernel<T><<<newgrid, BLOCK_THREADS>>>(
            family_id, B, N_new_max, M, S_used, S_stride, d_nnew, d_new, d_w, d_pmn);
        CUDA_CHK2(cudaGetLastError());
    }

    CUDA_CHK2(cudaDeviceSynchronize());
    CUDA_CHK2(cudaMemcpy(mean_all_host, d_all, (size_t)B * S_used * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHK2(cudaMemcpy(mean_in_host,  d_in,  (size_t)B * S_used * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHK2(cudaMemcpy(mean_out_host, d_out, (size_t)B * S_used * sizeof(double), cudaMemcpyDeviceToHost));
    if (N_new_max > 0) {
        CUDA_CHK2(cudaMemcpy(new_mean_host, d_pmn, (size_t)B * N_new_max * sizeof(double), cudaMemcpyDeviceToHost));
    }
    #undef CUDA_CHK2
    return 0;
}

BRMSCUDA_EXPORT int brmscuda_group_epred(
    int family_id, int dev_id, int B, int N_max, int N_new_max, int M, int S_used,
    const int* N_vec, const int* in_group_host, const double* X_obs_row_host,
    const int* N_new_vec, const double* X_new_row_host,
    double* mean_all_host, double* mean_in_host, double* mean_out_host,
    double* new_mean_host, char* err_out
) {
    if (B != g_cached_B || M != g_cached_M || g_cached_weights.empty()) {
        snprintf(err_out, 255, "Cached weights mismatch (B=%d/%d, M=%d/%d)", B, g_cached_B, M, g_cached_M);
        return -20;
    }
    int S_stride = g_cached_S;
    if (S_used > S_stride) S_used = S_stride;
    cudaError_t e = cudaSetDevice(dev_id);
    if (e != cudaSuccess) { snprintf(err_out, 255, "CUDA error: %s", cudaGetErrorString(e)); return -21; }
    int rc = g_cached_fp64
        ? group_epred_impl<double>(family_id, B, N_max, N_new_max, M, S_used, S_stride, N_vec, in_group_host,
                                   X_obs_row_host, N_new_vec, X_new_row_host, mean_all_host, mean_in_host,
                                   mean_out_host, new_mean_host, err_out)
        : group_epred_impl<float>(family_id, B, N_max, N_new_max, M, S_used, S_stride, N_vec, in_group_host,
                                  X_obs_row_host, N_new_vec, X_new_row_host, mean_all_host, mean_in_host,
                                  mean_out_host, new_mean_host, err_out);
    if (rc == 0) { g_cached_weights.clear(); g_cached_weights.shrink_to_fit(); }
    return rc;
}

// ---- Exact log-density / gradient evaluation (for validation against Stan) ---
// One block per parameter vector; same eval_composable_logp_grad() the sampler uses.
template <typename MatF, typename MatB>
__global__ void __launch_bounds__(BLOCK_THREADS)
logp_eval_kernel(const int* __restrict__ d_spec, int n_pts, int N, int M, int D,
                 const MatF* __restrict__ X_col, const MatB* __restrict__ X_row,
                 const double* __restrict__ Y, const int* __restrict__ trials,
                 const int* __restrict__ col_group, const double* __restrict__ col_aux,
                 const double* __restrict__ fixed_priors, const double* __restrict__ hyper_priors,
                 const double* __restrict__ q_all, double* __restrict__ lp_out, double* __restrict__ grad_all) {
    int k = blockIdx.x;
    if (k >= n_pts) return;
    __shared__ double s_w[MAX_M_BASIS];
    __shared__ double s_a[MAX_M_BASIS];
    __shared__ double s_r[MAX_N_OBS];
    __shared__ float  s_wf[MAX_M_BASIS];
    __shared__ float  s_rf[MAX_N_OBS];
    __shared__ double s_red[4 * NUM_WARPS];
    double lp = eval_composable_logp_grad<MatF, MatB>(
        d_spec, N, M, D, N, X_col, X_row, Y, trials, col_group, col_aux, fixed_priors, hyper_priors,
        q_all + (size_t)k * D, grad_all + (size_t)k * D, s_w, s_a, s_r, s_wf, s_rf, s_red);
    if (threadIdx.x == 0) lp_out[k] = lp;
}

BRMSCUDA_EXPORT int brmscuda_log_prob(
    const int* spec_ints, int N, int M, int D,
    const double* X_row_host, const double* Y_host, const int* trials_host,
    const int* col_group_host, const double* col_aux_host,
    const double* fixed_priors_host, const double* hyper_priors_host,
    int n_pts, const double* q_host, int use_fp32, int dev_id,
    double* lp_out, double* grad_out, char* err_out
) {
    #define CUDA_CHK3(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { \
        snprintf(err_out, 255, "CUDA error (%s:%d): %s", __FILE__, __LINE__, cudaGetErrorString(_e)); return -2; } } while (0)
    if (N > MAX_N_OBS || M > MAX_M_BASIS) { snprintf(err_out, 255, "N or M exceeds kernel limits"); return -10; }
    CUDA_CHK3(cudaSetDevice(dev_id));
    size_t xe = (size_t)N * M, me = (M > 0) ? (size_t)M : 1;
    int *d_spec = nullptr, *d_cg = nullptr, *d_tr = nullptr;
    double *d_Y = nullptr, *d_ca = nullptr, *d_fp = nullptr, *d_hp = nullptr, *d_q = nullptr, *d_lp = nullptr, *d_g = nullptr;
    void *d_xr = nullptr, *d_xc = nullptr;
    DevFree guard;
    guard.add(&d_spec); guard.add(&d_cg); guard.add(&d_tr); guard.add(&d_Y); guard.add(&d_ca); guard.add(&d_fp);
    guard.add(&d_hp); guard.add(&d_q); guard.add(&d_lp); guard.add(&d_g); guard.add(&d_xr); guard.add(&d_xc);
    CUDA_CHK3(cudaMalloc(&d_spec, 8 * sizeof(int)));
    CUDA_CHK3(cudaMalloc(&d_cg, me * sizeof(int)));
    CUDA_CHK3(cudaMalloc(&d_Y, N * sizeof(double)));
    CUDA_CHK3(cudaMalloc(&d_fp, 3 * me * sizeof(double)));
    CUDA_CHK3(cudaMalloc(&d_hp, 32 * sizeof(double)));
    CUDA_CHK3(cudaMalloc(&d_q, (size_t)n_pts * D * sizeof(double)));
    CUDA_CHK3(cudaMalloc(&d_lp, n_pts * sizeof(double)));
    CUDA_CHK3(cudaMalloc(&d_g, (size_t)n_pts * D * sizeof(double)));
    CUDA_CHK3(cudaMemcpy(d_spec, spec_ints, 8 * sizeof(int), cudaMemcpyHostToDevice));
    if (M > 0) {
        CUDA_CHK3(cudaMemcpy(d_cg, col_group_host, M * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHK3(cudaMemcpy(d_fp, fixed_priors_host, 3 * M * sizeof(double), cudaMemcpyHostToDevice));
    }
    CUDA_CHK3(cudaMemcpy(d_Y, Y_host, N * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHK3(cudaMemcpy(d_hp, hyper_priors_host, 32 * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHK3(cudaMemcpy(d_q, q_host, (size_t)n_pts * D * sizeof(double), cudaMemcpyHostToDevice));
    if (trials_host) {
        CUDA_CHK3(cudaMalloc(&d_tr, N * sizeof(int)));
        CUDA_CHK3(cudaMemcpy(d_tr, trials_host, N * sizeof(int), cudaMemcpyHostToDevice));
    }
    if (col_aux_host) {
        CUDA_CHK3(cudaMalloc(&d_ca, me * sizeof(double)));
        CUDA_CHK3(cudaMemcpy(d_ca, col_aux_host, M * sizeof(double), cudaMemcpyHostToDevice));
    }
    // use_fp32: 0 = fp64, 1 = fp32, 2 = mixed (fp64 forward / log density, fp32 backward / gradient)
    const bool col32 = (use_fp32 == 1), row32 = (use_fp32 == 1 || use_fp32 == 2);
    size_t ecol = col32 ? sizeof(float) : sizeof(double), erow = row32 ? sizeof(float) : sizeof(double);
    CUDA_CHK3(cudaMalloc(&d_xr, (xe ? xe : 1) * erow));
    CUDA_CHK3(cudaMalloc(&d_xc, (xe ? xe : 1) * ecol));
    if (xe) {
        std::vector<float> rf(xe), cf(xe); std::vector<double> cd(xe);
        for (int i = 0; i < N; ++i) for (int m = 0; m < M; ++m) {
            double v = X_row_host[(size_t)i * M + m];
            rf[(size_t)i * M + m] = (float)v; cf[(size_t)m * N + i] = (float)v; cd[(size_t)m * N + i] = v; }
        if (row32) CUDA_CHK3(cudaMemcpy(d_xr, rf.data(), xe * erow, cudaMemcpyHostToDevice));
        else       CUDA_CHK3(cudaMemcpy(d_xr, X_row_host, xe * erow, cudaMemcpyHostToDevice));
        if (col32) CUDA_CHK3(cudaMemcpy(d_xc, cf.data(), xe * ecol, cudaMemcpyHostToDevice));
        else       CUDA_CHK3(cudaMemcpy(d_xc, cd.data(), xe * ecol, cudaMemcpyHostToDevice));
    }
    if (use_fp32 == 1) {
        logp_eval_kernel<float, float><<<n_pts, BLOCK_THREADS>>>(d_spec, n_pts, N, M, D, (const float*)d_xc, (const float*)d_xr,
            d_Y, d_tr, d_cg, d_ca, d_fp, d_hp, d_q, d_lp, d_g);
    } else if (use_fp32 == 2) {
        logp_eval_kernel<double, float><<<n_pts, BLOCK_THREADS>>>(d_spec, n_pts, N, M, D, (const double*)d_xc, (const float*)d_xr,
            d_Y, d_tr, d_cg, d_ca, d_fp, d_hp, d_q, d_lp, d_g);
    } else {
        logp_eval_kernel<double, double><<<n_pts, BLOCK_THREADS>>>(d_spec, n_pts, N, M, D, (const double*)d_xc, (const double*)d_xr,
            d_Y, d_tr, d_cg, d_ca, d_fp, d_hp, d_q, d_lp, d_g);
    }
    CUDA_CHK3(cudaGetLastError());
    CUDA_CHK3(cudaDeviceSynchronize());
    CUDA_CHK3(cudaMemcpy(lp_out, d_lp, n_pts * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHK3(cudaMemcpy(grad_out, d_g, (size_t)n_pts * D * sizeof(double), cudaMemcpyDeviceToHost));
    #undef CUDA_CHK3
    return 0;
}

BRMSCUDA_EXPORT int brmscuda_query_devices(int* n_dev_out, char* info_buf, int buf_len) {
    int nd = 0;
    cudaError_t e = cudaGetDeviceCount(&nd);
    if (e != cudaSuccess) {
        *n_dev_out = 0;
        snprintf(info_buf, buf_len, "cudaGetDeviceCount failed: %s", cudaGetErrorString(e));
        return -1;
    }
    *n_dev_out = nd;
    int pos = 0;
    for (int i = 0; i < nd; ++i) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, i);
        pos += snprintf(info_buf + pos, buf_len - pos,
                        "GPU %d: %s | %zu MB | SM %d.%d (%d SMs)\n",
                        i, p.name, p.totalGlobalMem / (1024 * 1024), p.major, p.minor, p.multiProcessorCount);
    }
    return 0;
}

#include "bart_kernel.cuh"
