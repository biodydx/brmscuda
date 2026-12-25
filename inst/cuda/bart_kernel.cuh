// ============================================================================
// bart_cuda.cu — Cooperative 1-Block-Per-Chain Multi-GPU Binary Probit BART
//
// Implements exact Chipman, George & McCulloch (2010) + Albert & Chib (1993)
// Binary Probit Bayesian Additive Regression Trees (matching `dbarts::bart2`):
//   - Latent probit augmentation: z_i | F_i, y_i ~ TruncNorm(F_i, 1; y_i)
//   - Tree prior: p_split(d) = base * (1 + d)^(-power), d = 0..MAX_TREE_DEPTH-1
//   - Leaf prior: mu_{t,l} ~ Normal(0, sigma_mu^2), sigma_mu = 3.0 / (k * sqrt(m))
//   - Exact conjugate marginal likelihood Birth / Death / Change MH moves
//   - Zero SIMT warp divergence (128 threads cooperate on 1 chain's N rows)
//   - Online on-GPU grid prediction + cached ensemble subgroup/pop scoring
// ============================================================================

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <thread>
#include <vector>
#include <algorithm>

#ifdef _WIN32
#define BARTCUDA_EXPORT extern "C" __declspec(dllexport)
#else
#define BARTCUDA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#define BART_BLOCK_THREADS 128
#define BART_WARP_SIZE 32
#define BART_NUM_WARPS (BART_BLOCK_THREADS / BART_WARP_SIZE)
#define BART_MAX_N 1024
#define BART_MAX_P 16
#define BART_NCUTS 100
// Binary heap of max depth 4 (levels 0,1,2,3,4 => 31 nodes, indices 0..30;
// internal nodes 0..14 at depths 0..3, leaves up to depth 4 indices 15..30)
#define BART_MAX_DEPTH 4
#define BART_HEAP_SIZE 31
#define BART_INTERNAL_CAP 15

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440
#endif

struct BartNode {
    int16_t var;   // -1 = leaf, >= 0 = split predictor index 0..P-1
    int16_t cut_q; // 0..99 cutpoint index when var >= 0
    float   mu;    // leaf value when var == -1
};

static std::vector<BartNode> g_bart_trees;
static std::vector<float>    g_bart_xmin;
static std::vector<float>    g_bart_xmax;
static int g_bart_B = 0;
static int g_bart_S = 0;
static int g_bart_ntrees = 0;
static int g_bart_P = 0;

// ---- Fast Xoshiro256** & Counter Normal/TruncNorm RNG -----------------------
struct BartRNG {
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

    __device__ int randint(int n) {
        return (n <= 1) ? 0 : (int)(next_u64() % (uint64_t)n);
    }

    __device__ double normal() {
        double u1 = uniform();
        double u2 = uniform();
        return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
    }
};

__device__ __forceinline__ uint64_t mix64(uint64_t k) {
    k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ULL;
    k = (k ^ (k >> 27)) * 0x94D049BB133111EBULL;
    return k ^ (k >> 31);
}

__device__ __forceinline__ double counter_uniform(uint64_t seed, uint32_t iter, uint32_t i, uint32_t sub) {
    uint64_t h = mix64(seed + (uint64_t)iter * 0xD1B54A32D192ED03ULL +
                       (uint64_t)i * 0x9E3779B97F4A7C15ULL + (uint64_t)sub * 0x94D049BB133111EBULL);
    return ((h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

// Exact Albert-Chib truncated standard normal draw:
// If y == 1: Z ~ Normal(mean, 1) truncated to (0, +inf) <=> mean + eps, eps > -mean
// If y == 0: Z ~ Normal(mean, 1) truncated to (-inf, 0) <=> mean - eps, eps > +mean
__device__ __forceinline__ float sample_probit_z(
    float mean_f, int yi, uint64_t seed, uint32_t iter, uint32_t idx
) {
    double mu = (double)mean_f;
    // Sample standard normal X > a where a = (yi == 1) ? -mu : +mu
    double a = (yi == 1) ? (-mu) : mu;
    double x = 0.0;

    if (a <= 0.0) {
        // Bulk / >50% acceptance region: inverse-CDF is exact in 1 step!
        // Phi(a) = 0.5 * erfc(-a / sqrt(2))
        double pa = 0.5 * erfc(-a * M_SQRT1_2);
        double u  = counter_uniform(seed, iter, idx, 0u);
        double p  = pa + u * (1.0 - pa);
        p = fmin(fmax(p, 1e-15), 1.0 - 1e-15);
        x = sqrt(2.0) * erfinv(2.0 * p - 1.0);
    } else if (a < 3.5) {
        double pa = 0.5 * erfc(-a * M_SQRT1_2);
        double u  = counter_uniform(seed, iter, idx, 0u);
        double p  = pa + u * (1.0 - pa);
        p = fmin(fmax(p, 1e-15), 1.0 - 1e-15);
        x = sqrt(2.0) * erfinv(2.0 * p - 1.0);
    } else {
        // Robert (1995) optimal exponential rejection for extreme tail a >= 3.5
        double alpha = 0.5 * (a + sqrt(a * a + 4.0));
        for (int rep = 0; rep < 32; ++rep) {
            double u1 = counter_uniform(seed, iter, idx, (uint32_t)(2 * rep + 1));
            double u2 = counter_uniform(seed, iter, idx, (uint32_t)(2 * rep + 2));
            double z  = a - log(u1) / alpha;
            double diff = z - alpha;
            if (log(u2) <= -0.5 * diff * diff) {
                x = z;
                break;
            }
            x = a + 1.0 / a;
        }
    }

    return (yi == 1) ? (float)(mu + x) : (float)(mu - x);
}

// ---- Warp & Block Reductions ------------------------------------------------
__device__ __forceinline__ double b_warp_sum(double v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void b_block_reduce_4(
    double v0, double v1, double v2, double v3,
    double* s_buf,
    double& out0, double& out1, double& out2, double& out3
) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    v0 = b_warp_sum(v0); v1 = b_warp_sum(v1);
    v2 = b_warp_sum(v2); v3 = b_warp_sum(v3);
    if (lane == 0) {
        s_buf[wid]                 = v0;
        s_buf[BART_NUM_WARPS + wid]   = v1;
        s_buf[2*BART_NUM_WARPS + wid] = v2;
        s_buf[3*BART_NUM_WARPS + wid] = v3;
    }
    __syncthreads();
    if (wid == 0) {
        double t0 = (lane < BART_NUM_WARPS) ? s_buf[lane] : 0.0;
        double t1 = (lane < BART_NUM_WARPS) ? s_buf[BART_NUM_WARPS + lane] : 0.0;
        double t2 = (lane < BART_NUM_WARPS) ? s_buf[2*BART_NUM_WARPS + lane] : 0.0;
        double t3 = (lane < BART_NUM_WARPS) ? s_buf[3*BART_NUM_WARPS + lane] : 0.0;
        t0 = b_warp_sum(t0); t1 = b_warp_sum(t1);
        t2 = b_warp_sum(t2); t3 = b_warp_sum(t3);
        if (lane == 0) {
            s_buf[0] = t0; s_buf[1] = t1; s_buf[2] = t2; s_buf[3] = t3;
        }
    }
    __syncthreads();
    out0 = s_buf[0]; out1 = s_buf[1]; out2 = s_buf[2]; out3 = s_buf[3];
    __syncthreads();
}

// ---- Tree Geometry Helpers --------------------------------------------------
__device__ __forceinline__ int node_depth(int u) {
    // u in 0..30: 0->0, 1..2->1, 3..6->2, 7..14->3, 15..30->4
    if (u == 0) return 0;
    if (u <= 2) return 1;
    if (u <= 6) return 2;
    if (u <= 14) return 3;
    return 4;
}

__device__ __forceinline__ double p_split_depth(int d, double base, double power) {
    if (d >= BART_MAX_DEPTH) return 0.0;
    return base * pow(1.0 + (double)d, -power);
}

__device__ __forceinline__ float cut_val(int q, float xmin, float xmax) {
    return xmin + ((float)(q + 1) * (1.0f / (float)(BART_NCUTS + 1))) * (xmax - xmin);
}

__device__ __forceinline__ double leaf_log_ml(double n, double sum_r, double sig2_mu) {
    double denom = 1.0 + n * sig2_mu;
    return -0.5 * log(denom) + 0.5 * sig2_mu * sum_r * sum_r / denom;
}

// Available cutpoint range [lo_q, hi_q] at node u for predictor v from ancestors
__device__ __forceinline__ int avail_cuts_at_node(
    const BartNode* tree, int u, int v, int& lo_out, int& hi_out
) {
    int lo = 0, hi = BART_NCUTS - 1;
    int cur = u;
    while (cur > 0) {
        int par = (cur - 1) >> 1;
        if (tree[par].var == v) {
            int pq = (int)tree[par].cut_q;
            if ((cur & 1) == 1) {
                // cur is left child (x < cut_pq)
                if (pq - 1 < hi) hi = pq - 1;
            } else {
                // cur is right child (x >= cut_pq)
                if (pq + 1 > lo) lo = pq + 1;
            }
        }
        cur = par;
    }
    lo_out = lo;
    hi_out = hi;
    return (hi >= lo) ? (hi - lo + 1) : 0;
}

__device__ __forceinline__ bool node_can_split(const BartNode* tree, int u, int P) {
    if (u >= BART_INTERNAL_CAP) return false;
    for (int v = 0; v < P; ++v) {
        int lo, hi;
        if (avail_cuts_at_node(tree, u, v, lo, hi) > 0) return true;
    }
    return false;
}

// Enumerate active leaves, splittable leaves, and nogs by top-down traversal
__device__ void enumerate_tree_sets(
    const BartNode* tree, int P,
    int* leaves, int& n_leaves,
    int* grow_leaves, int& n_grow,
    int* nogs, int& n_nogs
) {
    n_leaves = 0; n_grow = 0; n_nogs = 0;
    int stack[BART_HEAP_SIZE];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int u = stack[--sp];
        if (tree[u].var < 0) {
            leaves[n_leaves++] = u;
            if (node_can_split(tree, u, P)) grow_leaves[n_grow++] = u;
        } else {
            int l = 2 * u + 1;
            int r = 2 * u + 2;
            if (tree[l].var < 0 && tree[r].var < 0) {
                nogs[n_nogs++] = u;
            }
            stack[sp++] = r;
            stack[sp++] = l;
        }
    }
}

// ---- Main Cooperative 1-Block-Per-Chain Binary Probit BART Kernel -----------
__global__ void __launch_bounds__(BART_BLOCK_THREADS, 4)
probit_bart_wave_kernel(
    int B_shard,
    int n_chains,
    const int* __restrict__ N_vec,
    int N_max,
    int P,
    const float* __restrict__ X_col_all, // [B_shard * P * N_max]
    const int*   __restrict__ Y_all,     // [B_shard * N_max]
    const float* __restrict__ xmin_all,  // [B_shard * P]
    const float* __restrict__ xmax_all,  // [B_shard * P]
    int n_trees,
    double k_bart,
    double power_bart,
    double base_bart,
    int n_burn,
    int n_post,
    int thin,
    const uint64_t* __restrict__ trial_seeds,
    BartNode* __restrict__ d_ws_trees,   // [B_shard * n_chains * n_trees * BART_HEAP_SIZE]
    int save_trees,
    BartNode* __restrict__ d_saved_trees // [B_shard * S_tot * n_trees * BART_HEAP_SIZE] or nullptr
) {
    int cid = blockIdx.x;
    if (cid >= B_shard * n_chains) return;

    int b   = cid / n_chains;
    int c   = cid % n_chains;
    int tid = threadIdx.x;

    int N = N_vec[b];
    const float* X_col = X_col_all + (size_t)b * P * N_max;
    const int*   Y     = Y_all     + (size_t)b * N_max;
    const float* xmin  = xmin_all  + (size_t)b * P;
    const float* xmax  = xmax_all  + (size_t)b * P;

    BartNode* chain_trees = d_ws_trees + (size_t)cid * n_trees * BART_HEAP_SIZE;

    __shared__ float    s_F[BART_MAX_N];
    __shared__ float    s_z[BART_MAX_N];
    __shared__ uint8_t  s_leaf[BART_MAX_N];
    __shared__ BartNode s_tree[BART_HEAP_SIZE];
    __shared__ float    s_xmin[BART_MAX_P];
    __shared__ float    s_xmax[BART_MAX_P];
    __shared__ double   s_red[4 * BART_NUM_WARPS];
    __shared__ int      s_cmd[4];    // [move_type, u_target, prop_var, prop_cut]
    __shared__ float    s_fcmd;      // proposed cut value
    __shared__ int      s_leaves[16];
    __shared__ int      s_n_leaves;
    __shared__ int      s_leaf_n[BART_HEAP_SIZE];
    __shared__ float    s_leaf_sum[BART_HEAP_SIZE];

    if (tid < P) {
        s_xmin[tid] = xmin[tid];
        s_xmax[tid] = xmax[tid];
    }
    for (int i = tid; i < N; i += BART_BLOCK_THREADS) {
        s_F[i] = 0.0f;
    }

    // Initialize all trees in global workspace as stumps (var = -1, mu = 0)
    int tot_nodes = n_trees * BART_HEAP_SIZE;
    for (int idx = tid; idx < tot_nodes; idx += BART_BLOCK_THREADS) {
        BartNode nd; nd.var = -1; nd.cut_q = 0; nd.mu = 0.0f;
        chain_trees[idx] = nd;
    }
    __syncthreads();

    uint64_t chain_seed = trial_seeds[b] * 6364136223846793005ULL + (uint64_t)(c + 1) * 1442695040888963407ULL;
    BartRNG rng;
    if (tid == 0) rng.seed(chain_seed, (uint64_t)cid);

    double sig_mu  = 3.0 / (k_bart * sqrt((double)n_trees));
    double sig2_mu = sig_mu * sig_mu;

    int total_iters = n_burn + n_post * thin;
    int saved_idx   = 0;
    int S_tot       = n_chains * n_post;

    for (int iter = 0; iter < total_iters; ++iter) {
        // Step 1: Parallel Albert-Chib latent Z draw across all N patients
        for (int i = tid; i < N; i += BART_BLOCK_THREADS) {
            s_z[i] = sample_probit_z(s_F[i], Y[i], chain_seed, (uint32_t)(iter + 1), (uint32_t)i);
        }
        __syncthreads();

        // Step 2: Backfitting sweep across all n_trees
        for (int t = 0; t < n_trees; ++t) {
            BartNode* g_tree = chain_trees + (size_t)t * BART_HEAP_SIZE;
            if (tid < BART_HEAP_SIZE) {
                s_tree[tid] = g_tree[tid];
            }
            __syncthreads();

            // 2a. Route all N observations through current s_tree & subtract its leaf mu
            for (int i = tid; i < N; i += BART_BLOCK_THREADS) {
                int u = 0;
                while (s_tree[u].var >= 0) {
                    int v = (int)s_tree[u].var;
                    float cv = cut_val((int)s_tree[u].cut_q, s_xmin[v], s_xmax[v]);
                    u = (X_col[v * N_max + i] < cv) ? (2 * u + 1) : (2 * u + 2);
                }
                s_leaf[i] = (uint8_t)u;
                s_F[i]   -= s_tree[u].mu;
            }
            __syncthreads();

            // 2b. Thread 0 proposes Birth (1), Death (2), or Change (3)
            int leaves[16], grow_leaves[16], nogs[16];
            int n_leaves = 0, n_grow = 0, n_nogs = 0;
            double log_prior_prop_ratio = 0.0;

            if (tid == 0) {
                enumerate_tree_sets(s_tree, P, leaves, n_leaves, grow_leaves, n_grow, nogs, n_nogs);
                s_cmd[0] = 0; // 0 = no-op

                double u_type = rng.uniform();
                if (u_type < 0.5 || n_nogs == 0) {
                    // Birth / Death family
                    double p_birth_cur = (n_nogs == 0) ? 1.0 : ((n_grow == 0) ? 0.0 : 0.5);
                    if (p_birth_cur > 0.0 && rng.uniform() < p_birth_cur) {
                        // Propose BIRTH on a splittable leaf u
                        int u = grow_leaves[rng.randint(n_grow)];
                        int valid_vars[BART_MAX_P];
                        int n_vv = 0;
                        for (int v = 0; v < P; ++v) {
                            int lo, hi;
                            if (avail_cuts_at_node(s_tree, u, v, lo, hi) > 0) valid_vars[n_vv++] = v;
                        }
                        if (n_vv > 0) {
                            int pv = valid_vars[rng.randint(n_vv)];
                            int lo, hi;
                            int nav = avail_cuts_at_node(s_tree, u, pv, lo, hi);
                            int pq = lo + rng.randint(nav);

                            int d = node_depth(u);
                            double p_sp_d  = p_split_depth(d, base_bart, power_bart);
                            double p_sp_d1 = p_split_depth(d + 1, base_bart, power_bart);
                            int sib = (u & 1) ? (u + 1) : (u - 1);
                            int par_was_nog = (u > 0 && s_tree[sib].var < 0) ? 1 : 0;
                            int n_nogs_new  = n_nogs + 1 - par_was_nog;

                            // Check if any splittable leaves exist in proposed tree
                            int child_can = (d + 1 < BART_MAX_DEPTH) ? 1 : 0;
                            int n_grow_new = (n_grow - 1) + 2 * child_can;
                            double p_death_rev = (n_grow_new > 0) ? 0.5 : 1.0;

                            // Prior * proposal ratio (note: p_bd family prob 0.5 vs 1.0 if n_nogs==0):
                            double fwd_prob = ((n_nogs == 0) ? 1.0 : 0.5) * p_birth_cur / (double)n_grow;
                            double rev_prob = 0.5 * p_death_rev / (double)n_nogs_new;
                            double prior_r  = (p_sp_d * (1.0 - p_sp_d1) * (1.0 - p_sp_d1)) / (1.0 - p_sp_d);
                            log_prior_prop_ratio = log(prior_r * rev_prob / fwd_prob);

                            s_cmd[0] = 1;
                            s_cmd[1] = u;
                            s_cmd[2] = pv;
                            s_cmd[3] = pq;
                            s_fcmd   = cut_val(pq, s_xmin[pv], s_xmax[pv]);
                        }
                    } else if (n_nogs > 0) {
                        // Propose DEATH on a nog node u
                        int u = nogs[rng.randint(n_nogs)];
                        int d = node_depth(u);
                        double p_sp_d  = p_split_depth(d, base_bart, power_bart);
                        double p_sp_d1 = p_split_depth(d + 1, base_bart, power_bart);

                        // Temporarily mark u as leaf to count exact n_grow_new & n_nogs_new
                        int16_t old_v = s_tree[u].var;
                        s_tree[u].var = -1;
                        int l_tmp[16], g_tmp[16], ng_tmp[16];
                        int nl2, ng2, nng2;
                        enumerate_tree_sets(s_tree, P, l_tmp, nl2, g_tmp, ng2, ng_tmp, nng2);
                        s_tree[u].var = old_v;

                        double p_death_cur = (n_grow == 0) ? 1.0 : 0.5;
                        double fwd_prob    = 0.5 * p_death_cur / (double)n_nogs;
                        double p_birth_rev = (nng2 == 0) ? 1.0 : 0.5;
                        double rev_prob    = ((nng2 == 0) ? 1.0 : 0.5) * p_birth_rev / (double)ng2;
                        double prior_r     = (1.0 - p_sp_d) / (p_sp_d * (1.0 - p_sp_d1) * (1.0 - p_sp_d1));
                        log_prior_prop_ratio = log(prior_r * rev_prob / fwd_prob);

                        s_cmd[0] = 2;
                        s_cmd[1] = u;
                    }
                } else {
                    // Propose CHANGE on a nog node u
                    int u = nogs[rng.randint(n_nogs)];
                    int valid_vars[BART_MAX_P];
                    int n_vv = 0;
                    for (int v = 0; v < P; ++v) {
                        int lo, hi;
                        if (avail_cuts_at_node(s_tree, u, v, lo, hi) > 0) valid_vars[n_vv++] = v;
                    }
                    if (n_vv > 0) {
                        int pv = valid_vars[rng.randint(n_vv)];
                        int lo, hi;
                        int nav = avail_cuts_at_node(s_tree, u, pv, lo, hi);
                        int pq = lo + rng.randint(nav);
                        s_cmd[0] = 3;
                        s_cmd[1] = u;
                        s_cmd[2] = pv;
                        s_cmd[3] = pq;
                        s_fcmd   = cut_val(pq, s_xmin[pv], s_xmax[pv]);
                    }
                }
            }
            __syncthreads();

            int move = s_cmd[0];
            int u_t  = s_cmd[1];

            if (move == 1) {
                // Parallel sufficient stats for Birth at leaf u_t
                int pv = s_cmd[2];
                float cv = s_fcmd;
                double nL_loc = 0.0, sL_loc = 0.0, nR_loc = 0.0, sR_loc = 0.0;
                for (int i = tid; i < N; i += BART_BLOCK_THREADS) {
                    if ((int)s_leaf[i] == u_t) {
                        double ri = (double)(s_z[i] - s_F[i]);
                        if (X_col[pv * N_max + i] < cv) { nL_loc += 1.0; sL_loc += ri; }
                        else                             { nR_loc += 1.0; sR_loc += ri; }
                    }
                }
                double nL, sL, nR, sR;
                b_block_reduce_4(nL_loc, sL_loc, nR_loc, sR_loc, s_red, nL, sL, nR, sR);

                if (tid == 0) {
                    s_cmd[0] = 0;
                    if (nL >= 1.0 && nR >= 1.0) {
                        double ll_diff = leaf_log_ml(nL, sL, sig2_mu) + leaf_log_ml(nR, sR, sig2_mu)
                                       - leaf_log_ml(nL + nR, sL + sR, sig2_mu);
                        if (log(rng.uniform()) < ll_diff + log_prior_prop_ratio) {
                            s_tree[u_t].var   = (int16_t)pv;
                            s_tree[u_t].cut_q = (int16_t)s_cmd[3];
                            s_tree[2 * u_t + 1].var = -1; s_tree[2 * u_t + 1].mu = 0.0f;
                            s_tree[2 * u_t + 2].var = -1; s_tree[2 * u_t + 2].mu = 0.0f;
                            s_cmd[0] = 1; // accepted!
                        }
                    }
                }
                __syncthreads();
                if (s_cmd[0] == 1) {
                    for (int i = tid; i < N; i += BART_BLOCK_THREADS) {
                        if ((int)s_leaf[i] == u_t) {
                            s_leaf[i] = (uint8_t)((X_col[pv * N_max + i] < cv) ? (2 * u_t + 1) : (2 * u_t + 2));
                        }
                    }
                    __syncthreads();
                }
            } else if (move == 2) {
                // Parallel sufficient stats for Death at nog u_t
                int uL = 2 * u_t + 1;
                int uR = 2 * u_t + 2;
                double nL_loc = 0.0, sL_loc = 0.0, nR_loc = 0.0, sR_loc = 0.0;
                for (int i = tid; i < N; i += BART_BLOCK_THREADS) {
                    int lf = (int)s_leaf[i];
                    if (lf == uL)      { nL_loc += 1.0; sL_loc += (double)(s_z[i] - s_F[i]); }
                    else if (lf == uR) { nR_loc += 1.0; sR_loc += (double)(s_z[i] - s_F[i]); }
                }
                double nL, sL, nR, sR;
                b_block_reduce_4(nL_loc, sL_loc, nR_loc, sR_loc, s_red, nL, sL, nR, sR);

                if (tid == 0) {
                    s_cmd[0] = 0;
                    double ll_diff = leaf_log_ml(nL + nR, sL + sR, sig2_mu)
                                   - leaf_log_ml(nL, sL, sig2_mu) - leaf_log_ml(nR, sR, sig2_mu);
                    if (log(rng.uniform()) < ll_diff + log_prior_prop_ratio) {
                        s_tree[u_t].var = -1;
                        s_tree[u_t].mu  = 0.0f;
                        s_cmd[0] = 1;
                    }
                }
                __syncthreads();
                if (s_cmd[0] == 1) {
                    for (int i = tid; i < N; i += BART_BLOCK_THREADS) {
                        int lf = (int)s_leaf[i];
                        if (lf == uL || lf == uR) s_leaf[i] = (uint8_t)u_t;
                    }
                    __syncthreads();
                }
            } else if (move == 3) {
                // Parallel sufficient stats for Change at nog u_t
                int uL = 2 * u_t + 1;
                int uR = 2 * u_t + 2;
                int pv = s_cmd[2];
                float cv = s_fcmd;
                double nLo = 0.0, sLo = 0.0, nRo = 0.0, sRo = 0.0;
                double nLn = 0.0, sLn = 0.0, nRn = 0.0, sRn = 0.0;
                for (int i = tid; i < N; i += BART_BLOCK_THREADS) {
                    int lf = (int)s_leaf[i];
                    if (lf == uL || lf == uR) {
                        double ri = (double)(s_z[i] - s_F[i]);
                        if (lf == uL) { nLo += 1.0; sLo += ri; } else { nRo += 1.0; sRo += ri; }
                        if (X_col[pv * N_max + i] < cv) { nLn += 1.0; sLn += ri; }
                        else                             { nRn += 1.0; sRn += ri; }
                    }
                }
                double c_nLo, c_sLo, c_nRo, c_sRo;
                double c_nLn, c_sLn, c_nRn, c_sRn;
                b_block_reduce_4(nLo, sLo, nRo, sRo, s_red, c_nLo, c_sLo, c_nRo, c_sRo);
                b_block_reduce_4(nLn, sLn, nRn, sRn, s_red, c_nLn, c_sLn, c_nRn, c_sRn);

                if (tid == 0) {
                    s_cmd[0] = 0;
                    if (c_nLn >= 1.0 && c_nRn >= 1.0) {
                        double ll_diff = (leaf_log_ml(c_nLn, c_sLn, sig2_mu) + leaf_log_ml(c_nRn, c_sRn, sig2_mu))
                                       - (leaf_log_ml(c_nLo, c_sLo, sig2_mu) + leaf_log_ml(c_nRo, c_sRo, sig2_mu));
                        if (log(rng.uniform()) < ll_diff) {
                            s_tree[u_t].var   = (int16_t)pv;
                            s_tree[u_t].cut_q = (int16_t)s_cmd[3];
                            s_cmd[0] = 1;
                        }
                    }
                }
                __syncthreads();
                if (s_cmd[0] == 1) {
                    for (int i = tid; i < N; i += BART_BLOCK_THREADS) {
                        int lf = (int)s_leaf[i];
                        if (lf == uL || lf == uR) {
                            s_leaf[i] = (uint8_t)((X_col[pv * N_max + i] < cv) ? uL : uR);
                        }
                    }
                    __syncthreads();
                }
            }

            // 2c. Conjugate Gibbs draw for all active leaf values mu_{t, u}
            if (tid < BART_HEAP_SIZE) {
                s_leaf_n[tid]   = 0;
                s_leaf_sum[tid] = 0.0f;
            }
            if (tid == 0) {
                int g_tmp[16], ng_tmp[16], n_g2, n_ng2;
                enumerate_tree_sets(s_tree, P, s_leaves, s_n_leaves, g_tmp, n_g2, ng_tmp, n_ng2);
            }
            __syncthreads();

            for (int i = tid; i < N; i += BART_BLOCK_THREADS) {
                int lf = (int)s_leaf[i];
                atomicAdd(&s_leaf_n[lf], 1);
                atomicAdd(&s_leaf_sum[lf], s_z[i] - s_F[i]);
            }
            __syncthreads();

            if (tid == 0) {
                for (int li = 0; li < s_n_leaves; ++li) {
                    int u = s_leaves[li];
                    double nl = (double)s_leaf_n[u];
                    double sl = (double)s_leaf_sum[u];
                    double post_v = sig2_mu / (1.0 + nl * sig2_mu);
                    double post_m = post_v * sl;
                    s_tree[u].mu  = (float)(post_m + sqrt(post_v) * rng.normal());
                }
            }
            __syncthreads();

            // 2d. Add updated leaf predictions back to s_F and write back s_tree
            for (int i = tid; i < N; i += BART_BLOCK_THREADS) {
                s_F[i] += s_tree[(int)s_leaf[i]].mu;
            }
            if (tid < BART_HEAP_SIZE) {
                g_tree[tid] = s_tree[tid];
            }
            __syncthreads();
        }

        // Step 3: Save post-burnin ensemble draw if requested
        if (iter >= n_burn) {
            int post_it = iter - n_burn;
            if ((post_it % thin) == 0 && saved_idx < n_post) {
                if (save_trees && d_saved_trees != nullptr) {
                    int s_global = c * n_post + saved_idx;
                    BartNode* dst = d_saved_trees + ((size_t)b * S_tot + s_global) * n_trees * BART_HEAP_SIZE;
                    for (int idx = tid; idx < tot_nodes; idx += BART_BLOCK_THREADS) {
                        dst[idx] = chain_trees[idx];
                    }
                }
                saved_idx++;
                __syncthreads();
            }
        }
    }
}

// ---- Grid Prediction Kernel for Saved BART Ensembles ------------------------
__global__ void bart_grid_predict_kernel(
    int B_shard, int G, int P, int n_trees, int S_tot,
    const BartNode* __restrict__ d_saved_trees,
    const float* __restrict__ d_xmin,
    const float* __restrict__ d_xmax,
    const float* __restrict__ d_X_grid_col, // [B_shard * P * G]
    double theta,
    double* __restrict__ d_orr_mean,
    double* __restrict__ d_pr_exceed
) {
    int b   = blockIdx.x;
    int g   = blockIdx.y * BART_BLOCK_THREADS + threadIdx.x;
    int tid = threadIdx.x;
    if (b >= B_shard) return;

    __shared__ float    s_xmin[BART_MAX_P];
    __shared__ float    s_xmax[BART_MAX_P];
    __shared__ BartNode s_tree[BART_HEAP_SIZE];

    if (tid < P) {
        s_xmin[tid] = d_xmin[b * P + tid];
        s_xmax[tid] = d_xmax[b * P + tid];
    }
    __syncthreads();

    float xg[BART_MAX_P];
    if (g < G) {
        const float* Xg = d_X_grid_col + (size_t)b * P * G;
        for (int v = 0; v < P; ++v) xg[v] = Xg[(size_t)v * G + g];
    }

    double sum_p = 0.0;
    int cnt_exc  = 0;

    for (int s = 0; s < S_tot; ++s) {
        const BartNode* ens = d_saved_trees + ((size_t)b * S_tot + s) * n_trees * BART_HEAP_SIZE;
        float f_sum = 0.0f;
        for (int t = 0; t < n_trees; ++t) {
            if (tid < BART_HEAP_SIZE) s_tree[tid] = ens[t * BART_HEAP_SIZE + tid];
            __syncthreads();
            if (g < G) {
                int u = 0;
                while (s_tree[u].var >= 0) {
                    int v = (int)s_tree[u].var;
                    float cv = cut_val((int)s_tree[u].cut_q, s_xmin[v], s_xmax[v]);
                    u = (xg[v] < cv) ? (2 * u + 1) : (2 * u + 2);
                }
                f_sum += s_tree[u].mu;
            }
            __syncthreads();
        }
        if (g < G) {
            double prob = 0.5 * erfc(-(double)f_sum * M_SQRT1_2);
            sum_p += prob;
            if (prob >= theta) cnt_exc++;
        }
    }

    if (g < G) {
        size_t out_idx = (size_t)b * G + g;
        d_orr_mean[out_idx]  = sum_p / (double)S_tot;
        d_pr_exceed[out_idx] = (double)cnt_exc / (double)S_tot;
    }
}

// ---- Subgroup & Reference Population Scoring Kernel for BART ----------------
__global__ void bart_score_enrolled_kernel(
    int B, int N_max, int P, int n_trees, int S_used, int S_stride,
    const int* __restrict__ d_N_vec,
    const int* __restrict__ d_in_R,
    const float* __restrict__ d_X_pat_col,
    const float* __restrict__ d_xmin,
    const float* __restrict__ d_xmax,
    const BartNode* __restrict__ d_saved_trees,
    double* __restrict__ d_p_ALL,
    double* __restrict__ d_p_R,
    double* __restrict__ d_p_NR
) {
    int b   = blockIdx.x;
    int s   = blockIdx.y;
    int tid = threadIdx.x;
    if (b >= B || s >= S_used) return;

    int N = d_N_vec[b];
    const float* X_col = d_X_pat_col + (size_t)b * P * N_max;
    const int*   in_R  = d_in_R      + (size_t)b * N_max;
    const BartNode* ens = d_saved_trees + ((size_t)b * S_stride + s) * n_trees * BART_HEAP_SIZE;

    __shared__ float    s_xmin[BART_MAX_P];
    __shared__ float    s_xmax[BART_MAX_P];
    __shared__ BartNode s_tree[BART_HEAP_SIZE];
    __shared__ float    s_f[BART_MAX_N];
    __shared__ double   s_red[4 * BART_NUM_WARPS];

    if (tid < P) {
        s_xmin[tid] = d_xmin[b * P + tid];
        s_xmax[tid] = d_xmax[b * P + tid];
    }
    for (int i = tid; i < N; i += BART_BLOCK_THREADS) s_f[i] = 0.0f;
    __syncthreads();

    for (int t = 0; t < n_trees; ++t) {
        if (tid < BART_HEAP_SIZE) s_tree[tid] = ens[t * BART_HEAP_SIZE + tid];
        __syncthreads();
        for (int i = tid; i < N; i += BART_BLOCK_THREADS) {
            int u = 0;
            while (s_tree[u].var >= 0) {
                int v = (int)s_tree[u].var;
                float cv = cut_val((int)s_tree[u].cut_q, s_xmin[v], s_xmax[v]);
                u = (X_col[v * N_max + i] < cv) ? (2 * u + 1) : (2 * u + 2);
            }
            s_f[i] += s_tree[u].mu;
        }
        __syncthreads();
    }

    double sum_all = 0.0, sum_r = 0.0, sum_nr = 0.0;
    int cnt_r = 0;
    for (int i = tid; i < N; i += BART_BLOCK_THREADS) {
        double p = 0.5 * erfc(-(double)s_f[i] * M_SQRT1_2);
        sum_all += p;
        if (in_R[i]) { sum_r += p; cnt_r++; } else { sum_nr += p; }
    }
    __syncthreads();

    double tot_all, tot_r, tot_nr, tot_cr;
    b_block_reduce_4(sum_all, sum_r, sum_nr, (double)cnt_r, s_red, tot_all, tot_r, tot_nr, tot_cr);

    if (tid == 0) {
        int nr  = (int)(tot_cr + 0.5);
        int nnr = N - nr;
        size_t idx = (size_t)b * S_used + s;
        d_p_ALL[idx] = (N > 0) ? (tot_all / (double)N) : 0.0;
        d_p_R[idx]   = (nr > 0) ? (tot_r / (double)nr) : -1.0;
        d_p_NR[idx]  = (nnr > 0) ? (tot_nr / (double)nnr) : -1.0;
    }
}

__global__ void bart_score_pop_kernel(
    int B, int P_max, int P, int n_trees, int S_used, int S_stride,
    const int* __restrict__ d_N_pop,
    const float* __restrict__ d_X_pop_col,
    const float* __restrict__ d_xmin,
    const float* __restrict__ d_xmax,
    const BartNode* __restrict__ d_saved_trees,
    double* __restrict__ d_p_pop_mean
) {
    int b   = blockIdx.x;
    int j   = blockIdx.y * BART_BLOCK_THREADS + threadIdx.x;
    int tid = threadIdx.x;
    if (b >= B) return;
    int N_pop = d_N_pop[b];
    if (N_pop <= 0) return;

    __shared__ float    s_xmin[BART_MAX_P];
    __shared__ float    s_xmax[BART_MAX_P];
    __shared__ BartNode s_tree[BART_HEAP_SIZE];

    if (tid < P) {
        s_xmin[tid] = d_xmin[b * P + tid];
        s_xmax[tid] = d_xmax[b * P + tid];
    }
    __syncthreads();

    float xj[BART_MAX_P];
    if (j < N_pop) {
        const float* Xp = d_X_pop_col + (size_t)b * P * P_max;
        for (int v = 0; v < P; ++v) xj[v] = Xp[(size_t)v * P_max + j];
    }

    double sum_p = 0.0;
    for (int s = 0; s < S_used; ++s) {
        const BartNode* ens = d_saved_trees + ((size_t)b * S_stride + s) * n_trees * BART_HEAP_SIZE;
        float f_sum = 0.0f;
        for (int t = 0; t < n_trees; ++t) {
            if (tid < BART_HEAP_SIZE) s_tree[tid] = ens[t * BART_HEAP_SIZE + tid];
            __syncthreads();
            if (j < N_pop) {
                int u = 0;
                while (s_tree[u].var >= 0) {
                    int v = (int)s_tree[u].var;
                    float cv = cut_val((int)s_tree[u].cut_q, s_xmin[v], s_xmax[v]);
                    u = (xj[v] < cv) ? (2 * u + 1) : (2 * u + 2);
                }
                f_sum += s_tree[u].mu;
            }
            __syncthreads();
        }
        if (j < N_pop) sum_p += 0.5 * erfc(-(double)f_sum * M_SQRT1_2);
    }

    if (j < N_pop) d_p_pop_mean[(size_t)b * P_max + j] = sum_p / (double)S_used;
}

// ---- Per-Device Shard Runner ------------------------------------------------
static int run_bart_shard(
    int dev_id, int b_start, int B_shard,
    const int* N_vec, int N_max, int P,
    const double* X_row_host, const int* Y_host,
    const float* xmin_host, const float* xmax_host,
    int n_trees, double k_bart, double power_bart, double base_bart,
    int n_chains, int n_burn, int n_post, int thin,
    const uint64_t* seeds_host,
    int G, const double* X_grid_row_host, double theta,
    int cache_trees_host, BartNode* trees_host_dst,
    double* grid_mean_out, double* grid_exc_out,
    double* dev_ms_out, char* err_buf
) {
    if (B_shard <= 0) { *dev_ms_out = 0.0; return 0; }
    auto t0 = std::chrono::high_resolution_clock::now();

    #define BCHK(call) do { \
        cudaError_t _e = (call); \
        if (_e != cudaSuccess) { \
            snprintf(err_buf, 255, "CUDA BART err dev %d (%d): %s", dev_id, __LINE__, cudaGetErrorString(_e)); \
            return -2; \
        } \
    } while (0)

    BCHK(cudaSetDevice(dev_id));

    int S_tot = n_chains * n_post;
    int need_saved = (G > 0 || cache_trees_host != 0) ? 1 : 0;

    std::vector<float> h_X_col((size_t)B_shard * P * N_max, 0.0f);
    const double* X_src = X_row_host + (size_t)b_start * N_max * P;
    for (int b = 0; b < B_shard; ++b) {
        int Nb = N_vec[b_start + b];
        for (int i = 0; i < Nb; ++i) {
            for (int v = 0; v < P; ++v) {
                h_X_col[((size_t)b * P + v) * N_max + i] = (float)X_src[((size_t)b * N_max + i) * P + v];
            }
        }
    }

    int *d_N = nullptr, *d_Y = nullptr;
    float *d_X = nullptr, *d_xmin = nullptr, *d_xmax = nullptr;
    uint64_t* d_seeds = nullptr;
    BartNode *d_ws = nullptr, *d_saved = nullptr;

    BCHK(cudaMalloc(&d_N, B_shard * sizeof(int)));
    BCHK(cudaMalloc(&d_Y, (size_t)B_shard * N_max * sizeof(int)));
    BCHK(cudaMalloc(&d_X, h_X_col.size() * sizeof(float)));
    BCHK(cudaMalloc(&d_xmin, (size_t)B_shard * P * sizeof(float)));
    BCHK(cudaMalloc(&d_xmax, (size_t)B_shard * P * sizeof(float)));
    BCHK(cudaMalloc(&d_seeds, B_shard * sizeof(uint64_t)));
    BCHK(cudaMalloc(&d_ws, (size_t)B_shard * n_chains * n_trees * BART_HEAP_SIZE * sizeof(BartNode)));
    if (need_saved) {
        BCHK(cudaMalloc(&d_saved, (size_t)B_shard * S_tot * n_trees * BART_HEAP_SIZE * sizeof(BartNode)));
    }

    BCHK(cudaMemcpy(d_N, N_vec + b_start, B_shard * sizeof(int), cudaMemcpyHostToDevice));
    BCHK(cudaMemcpy(d_Y, Y_host + (size_t)b_start * N_max, (size_t)B_shard * N_max * sizeof(int), cudaMemcpyHostToDevice));
    BCHK(cudaMemcpy(d_X, h_X_col.data(), h_X_col.size() * sizeof(float), cudaMemcpyHostToDevice));
    BCHK(cudaMemcpy(d_xmin, xmin_host + (size_t)b_start * P, (size_t)B_shard * P * sizeof(float), cudaMemcpyHostToDevice));
    BCHK(cudaMemcpy(d_xmax, xmax_host + (size_t)b_start * P, (size_t)B_shard * P * sizeof(float), cudaMemcpyHostToDevice));
    BCHK(cudaMemcpy(d_seeds, seeds_host + b_start, B_shard * sizeof(uint64_t), cudaMemcpyHostToDevice));

    probit_bart_wave_kernel<<<B_shard * n_chains, BART_BLOCK_THREADS>>>(
        B_shard, n_chains, d_N, N_max, P, d_X, d_Y, d_xmin, d_xmax,
        n_trees, k_bart, power_bart, base_bart, n_burn, n_post, thin,
        d_seeds, d_ws, need_saved, d_saved
    );
    BCHK(cudaGetLastError());

    float*  d_Xg    = nullptr;
    double* d_gmean = nullptr;
    double* d_gexc  = nullptr;

    if (G > 0 && X_grid_row_host != nullptr) {
        std::vector<float> h_Xg((size_t)B_shard * P * G);
        const double* gs = X_grid_row_host + (size_t)b_start * G * P;
        for (int b = 0; b < B_shard; ++b) {
            for (int g = 0; g < G; ++g) {
                for (int v = 0; v < P; ++v) {
                    h_Xg[((size_t)b * P + v) * G + g] = (float)gs[((size_t)b * G + g) * P + v];
                }
            }
        }
        BCHK(cudaMalloc(&d_Xg, h_Xg.size() * sizeof(float)));
        BCHK(cudaMalloc(&d_gmean, (size_t)B_shard * G * sizeof(double)));
        BCHK(cudaMalloc(&d_gexc,  (size_t)B_shard * G * sizeof(double)));
        BCHK(cudaMemcpy(d_Xg, h_Xg.data(), h_Xg.size() * sizeof(float), cudaMemcpyHostToDevice));

        dim3 gdim(B_shard, (G + BART_BLOCK_THREADS - 1) / BART_BLOCK_THREADS);
        bart_grid_predict_kernel<<<gdim, BART_BLOCK_THREADS>>>(
            B_shard, G, P, n_trees, S_tot, d_saved, d_xmin, d_xmax, d_Xg, theta, d_gmean, d_gexc
        );
        BCHK(cudaGetLastError());
    }

    BCHK(cudaDeviceSynchronize());

    if (G > 0 && X_grid_row_host != nullptr) {
        BCHK(cudaMemcpy(grid_mean_out + (size_t)b_start * G, d_gmean, (size_t)B_shard * G * sizeof(double), cudaMemcpyDeviceToHost));
        BCHK(cudaMemcpy(grid_exc_out  + (size_t)b_start * G, d_gexc,  (size_t)B_shard * G * sizeof(double), cudaMemcpyDeviceToHost));
    }
    if (cache_trees_host != 0 && trees_host_dst != nullptr) {
        size_t n_elem = (size_t)B_shard * S_tot * n_trees * BART_HEAP_SIZE;
        BCHK(cudaMemcpy(trees_host_dst + (size_t)b_start * S_tot * n_trees * BART_HEAP_SIZE,
                        d_saved, n_elem * sizeof(BartNode), cudaMemcpyDeviceToHost));
    }

    cudaFree(d_N); cudaFree(d_Y); cudaFree(d_X); cudaFree(d_xmin); cudaFree(d_xmax);
    cudaFree(d_seeds); cudaFree(d_ws); cudaFree(d_saved);
    cudaFree(d_Xg); cudaFree(d_gmean); cudaFree(d_gexc);

    auto t1 = std::chrono::high_resolution_clock::now();
    *dev_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
    #undef BCHK
    return 0;
}

// ---- Exported C ABI ---------------------------------------------------------
BARTCUDA_EXPORT int bartcuda_run_batch(
    int B, const int* N_vec, int N_max, int P,
    const double* X_row_host, const int* Y_host,
    int n_trees, double k_bart, double power_bart, double base_bart,
    int n_chains, int n_burn, int n_post, int thin,
    const uint64_t* seeds_host,
    int G, const double* X_grid_row_host, double theta,
    int cache_trees,
    const int* device_ids, const double* device_weights, int n_devices,
    double* grid_mean_out, double* grid_exc_out,
    double* dev_ms_out, char* err_out
) {
    if (N_max > BART_MAX_N) { snprintf(err_out, 255, "N_max=%d > %d", N_max, BART_MAX_N); return -10; }
    if (P > BART_MAX_P)     { snprintf(err_out, 255, "P=%d > %d", P, BART_MAX_P); return -11; }

    std::vector<float> xmin((size_t)B * P, 0.0f), xmax((size_t)B * P, 1.0f);
    for (int b = 0; b < B; ++b) {
        int Nb = N_vec[b];
        for (int v = 0; v < P; ++v) {
            float mn = 1e30f, mx = -1e30f;
            for (int i = 0; i < Nb; ++i) {
                float val = (float)X_row_host[((size_t)b * N_max + i) * P + v];
                if (val < mn) mn = val;
                if (val > mx) mx = val;
            }
            if (!(mx > mn)) { mx = mn + 1.0f; }
            xmin[b * P + v] = mn;
            xmax[b * P + v] = mx;
        }
    }

    int S_tot = n_chains * n_post;
    BartNode* dst_trees = nullptr;
    if (cache_trees != 0) {
        g_bart_trees.resize((size_t)B * S_tot * n_trees * BART_HEAP_SIZE);
        g_bart_xmin = xmin;
        g_bart_xmax = xmax;
        g_bart_B = B; g_bart_S = S_tot; g_bart_ntrees = n_trees; g_bart_P = P;
        dst_trees = g_bart_trees.data();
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
            cnt = std::max(0, std::min(cnt, B - acc));
            counts[d] = cnt;
            acc += cnt;
        }
    }

    std::vector<int> rc(use_ndev, 0);
    std::vector<char> errs(use_ndev * 256, 0);
    std::vector<std::thread> workers;
    for (int d = 0; d < use_ndev; ++d) {
        workers.emplace_back([&, d]() {
            rc[d] = run_bart_shard(
                device_ids[d], starts[d], counts[d], N_vec, N_max, P,
                X_row_host, Y_host, xmin.data(), xmax.data(),
                n_trees, k_bart, power_bart, base_bart, n_chains, n_burn, n_post, thin,
                seeds_host, G, X_grid_row_host, theta, cache_trees, dst_trees,
                grid_mean_out, grid_exc_out, &dev_ms_out[d], &errs[d * 256]
            );
        });
    }
    for (auto& th : workers) th.join();
    for (int d = 0; d < use_ndev; ++d) {
        if (rc[d] != 0) { strncpy(err_out, &errs[d * 256], 255); return rc[d]; }
    }
    return 0;
}

BARTCUDA_EXPORT int bartcuda_score_subgroups(
    int dev_id, int B, int N_max, int P_max, int P, int S_used,
    const int* N_vec, const int* in_R_host, const double* X_pat_row_host,
    const int* N_pop_vec, const double* X_pop_row_host,
    double* p_ALL_out, double* p_R_out, double* p_NR_out,
    double* p_pop_mean_out, char* err_out
) {
    if (B != g_bart_B || P != g_bart_P || g_bart_trees.empty()) {
        snprintf(err_out, 255, "Cached BART ensemble mismatch (B=%d/%d)", B, g_bart_B);
        return -20;
    }
    int S_stride = g_bart_S;
    if (S_used > S_stride) S_used = S_stride;
    int n_trees = g_bart_ntrees;

    #define BCHK2(call) do { \
        cudaError_t _e = (call); \
        if (_e != cudaSuccess) { snprintf(err_out, 255, "CUDA err: %s", cudaGetErrorString(_e)); return -21; } \
    } while (0)

    BCHK2(cudaSetDevice(dev_id));

    std::vector<float> h_pat_col((size_t)B * P * N_max, 0.0f);
    for (int b = 0; b < B; ++b) {
        int Nb = N_vec[b];
        for (int i = 0; i < Nb; ++i) {
            for (int v = 0; v < P; ++v) {
                h_pat_col[((size_t)b * P + v) * N_max + i] = (float)X_pat_row_host[((size_t)b * N_max + i) * P + v];
            }
        }
    }

    BartNode* d_trees = nullptr;
    float *d_pat = nullptr, *d_xmin = nullptr, *d_xmax = nullptr;
    int *d_N = nullptr, *d_inR = nullptr;
    double *d_all = nullptr, *d_r = nullptr, *d_nr = nullptr;

    BCHK2(cudaMalloc(&d_trees, g_bart_trees.size() * sizeof(BartNode)));
    BCHK2(cudaMalloc(&d_pat,   h_pat_col.size() * sizeof(float)));
    BCHK2(cudaMalloc(&d_xmin,  g_bart_xmin.size() * sizeof(float)));
    BCHK2(cudaMalloc(&d_xmax,  g_bart_xmax.size() * sizeof(float)));
    BCHK2(cudaMalloc(&d_N,     B * sizeof(int)));
    BCHK2(cudaMalloc(&d_inR,   (size_t)B * N_max * sizeof(int)));
    BCHK2(cudaMalloc(&d_all,   (size_t)B * S_used * sizeof(double)));
    BCHK2(cudaMalloc(&d_r,     (size_t)B * S_used * sizeof(double)));
    BCHK2(cudaMalloc(&d_nr,    (size_t)B * S_used * sizeof(double)));

    BCHK2(cudaMemcpy(d_trees, g_bart_trees.data(), g_bart_trees.size() * sizeof(BartNode), cudaMemcpyHostToDevice));
    BCHK2(cudaMemcpy(d_pat,   h_pat_col.data(), h_pat_col.size() * sizeof(float), cudaMemcpyHostToDevice));
    BCHK2(cudaMemcpy(d_xmin,  g_bart_xmin.data(), g_bart_xmin.size() * sizeof(float), cudaMemcpyHostToDevice));
    BCHK2(cudaMemcpy(d_xmax,  g_bart_xmax.data(), g_bart_xmax.size() * sizeof(float), cudaMemcpyHostToDevice));
    BCHK2(cudaMemcpy(d_N,     N_vec, B * sizeof(int), cudaMemcpyHostToDevice));
    BCHK2(cudaMemcpy(d_inR,   in_R_host, (size_t)B * N_max * sizeof(int), cudaMemcpyHostToDevice));

    dim3 pgrid(B, S_used);
    bart_score_enrolled_kernel<<<pgrid, BART_BLOCK_THREADS>>>(
        B, N_max, P, n_trees, S_used, S_stride, d_N, d_inR, d_pat, d_xmin, d_xmax, d_trees, d_all, d_r, d_nr
    );
    BCHK2(cudaGetLastError());

    int* d_npop = nullptr; float* d_pop = nullptr; double* d_pmn = nullptr;
    if (P_max > 0 && X_pop_row_host != nullptr) {
        std::vector<float> h_pop((size_t)B * P * P_max, 0.0f);
        for (int b = 0; b < B; ++b) {
            int np = N_pop_vec[b];
            for (int j = 0; j < np; ++j) {
                for (int v = 0; v < P; ++v) {
                    h_pop[((size_t)b * P + v) * P_max + j] = (float)X_pop_row_host[((size_t)b * P_max + j) * P + v];
                }
            }
        }
        BCHK2(cudaMalloc(&d_npop, B * sizeof(int)));
        BCHK2(cudaMalloc(&d_pop,  h_pop.size() * sizeof(float)));
        BCHK2(cudaMalloc(&d_pmn,  (size_t)B * P_max * sizeof(double)));
        BCHK2(cudaMemset(d_pmn, 0, (size_t)B * P_max * sizeof(double)));
        BCHK2(cudaMemcpy(d_npop, N_pop_vec, B * sizeof(int), cudaMemcpyHostToDevice));
        BCHK2(cudaMemcpy(d_pop,  h_pop.data(), h_pop.size() * sizeof(float), cudaMemcpyHostToDevice));

        dim3 popgrid(B, (P_max + BART_BLOCK_THREADS - 1) / BART_BLOCK_THREADS);
        bart_score_pop_kernel<<<popgrid, BART_BLOCK_THREADS>>>(
            B, P_max, P, n_trees, S_used, S_stride, d_npop, d_pop, d_xmin, d_xmax, d_trees, d_pmn
        );
        BCHK2(cudaGetLastError());
    }

    BCHK2(cudaDeviceSynchronize());
    BCHK2(cudaMemcpy(p_ALL_out, d_all, (size_t)B * S_used * sizeof(double), cudaMemcpyDeviceToHost));
    BCHK2(cudaMemcpy(p_R_out,   d_r,   (size_t)B * S_used * sizeof(double), cudaMemcpyDeviceToHost));
    BCHK2(cudaMemcpy(p_NR_out,  d_nr,  (size_t)B * S_used * sizeof(double), cudaMemcpyDeviceToHost));
    if (P_max > 0 && X_pop_row_host != nullptr) {
        BCHK2(cudaMemcpy(p_pop_mean_out, d_pmn, (size_t)B * P_max * sizeof(double), cudaMemcpyDeviceToHost));
    }

    cudaFree(d_trees); cudaFree(d_pat); cudaFree(d_xmin); cudaFree(d_xmax);
    cudaFree(d_N); cudaFree(d_inR); cudaFree(d_all); cudaFree(d_r); cudaFree(d_nr);
    cudaFree(d_npop); cudaFree(d_pop); cudaFree(d_pmn);
    g_bart_trees.clear(); g_bart_trees.shrink_to_fit();
    #undef BCHK2
    return 0;
}
