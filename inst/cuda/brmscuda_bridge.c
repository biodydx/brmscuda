// ============================================================================
// brmscuda_bridge.c — Cross-Platform Dynamic Loader Bridge for R (.Call)
// ============================================================================

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <stdint.h>
#include <stdlib.h>
#include <R.h>
#include <Rinternals.h>

typedef int (*fn_run_batch_t)(
    const int* spec_ints, int B, const int* N_vec, int N_max, int M, int D,
    const double* X_row_host, const double* Y_host, const int* trials_host,
    const int* col_group_host, const double* col_aux_host,
    const double* fixed_priors_host, const double* hyper_priors_host,
    int n_chains, int n_warmup, int n_post, int thin,
    double adapt_delta, int max_treedepth, int use_fp32_gemv,
    const uint64_t* seeds_host, int grid_mode, int G, int G_axis, int k_gp,
    const double* grid_in1_host, const double* grid_in2_host,
    double theta_grid, int weights_mode,
    const int* device_ids, const double* device_weights, int n_devices,
    double* grid_mean_out, double* grid_exc_out, double* hyper_out,
    double* weights_out, int* diag_div_out, double* diag_eps_out,
    double* diag_lf_out, double* dev_ms_out, char* err_out
);

typedef int (*fn_group_epred_t)(
    int family_id, int dev_id, int B, int N_max, int N_new_max, int M, int S_used,
    const int* N_vec, const int* in_group_host, const double* X_obs_row_host,
    const int* N_new_vec, const double* X_new_row_host,
    double* mean_all_host, double* mean_in_host, double* mean_out_host,
    double* new_mean_host, char* err_out
);

typedef int (*fn_query_dev_t)(int* n_dev_out, char* info_buf, int buf_len);

typedef int (*fn_log_prob_t)(
    const int* spec_ints, int N, int M, int D,
    const double* X_row_host, const double* Y_host, const int* trials_host,
    const int* col_group_host, const double* col_aux_host,
    const double* fixed_priors_host, const double* hyper_priors_host,
    int n_pts, const double* q_host, int use_fp32, int dev_id,
    double* lp_out, double* grad_out, char* err_out
);

typedef int (*fn_set_variant_t)(int dev, int minb);
typedef int (*fn_set_capture_t)(int on);
typedef int (*fn_get_state_t)(int* dims_out, double* state_out, double* samp_out);
typedef int (*fn_state_rows_t)(int lo, int hi, double* out);
typedef int (*fn_rhat_t)(const double* src, int P, int n_iter, int C, int B, int exp_lo, int exp_hi,
                         const double* qtab, int nthreads, double* out);
typedef int (*fn_occupancy_t)(int dev, int M, int N_max, int prec, int minb, int* blocks_per_sm, int* sm_count);

typedef int (*fn_bart_batch_t)(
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
);

typedef int (*fn_bart_score_t)(
    int dev_id, int B, int N_max, int P_max, int P, int S_used,
    const int* N_vec, const int* in_R_host, const double* X_pat_row_host,
    const int* N_pop_vec, const double* X_pop_row_host,
    double* p_ALL_out, double* p_R_out, double* p_NR_out,
    double* p_pop_mean_out, char* err_out
);

#ifdef _WIN32
static HMODULE g_lib = NULL;
#else
static void* g_lib = NULL;
#endif

static fn_run_batch_t  g_run_batch  = NULL;
static fn_group_epred_t  g_group_epred  = NULL;
static fn_query_dev_t  g_query_dev  = NULL;
static fn_log_prob_t   g_log_prob   = NULL;
static fn_set_variant_t g_set_variant = NULL;
static fn_occupancy_t  g_occupancy  = NULL;
static fn_set_capture_t g_set_capture = NULL;
static fn_get_state_t  g_get_state  = NULL;
static fn_rhat_t       g_rhat       = NULL;
static fn_state_rows_t g_state_rows = NULL;
static fn_bart_batch_t g_bart_batch = NULL;
static fn_bart_score_t g_bart_score = NULL;

SEXP C_brmscuda_load(SEXP s_path) {
    const char* path = CHAR(STRING_ELT(s_path, 0));
#ifdef _WIN32
    if (g_lib) { FreeLibrary(g_lib); g_lib = NULL; }
    g_lib = LoadLibraryExA(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!g_lib) Rf_error("Failed to load '%s' (Win32 error %lu)", path, (unsigned long)GetLastError());
    g_run_batch  = (fn_run_batch_t)GetProcAddress(g_lib, "brmscuda_run_batch");
    g_group_epred  = (fn_group_epred_t)GetProcAddress(g_lib, "brmscuda_group_epred");
    g_query_dev  = (fn_query_dev_t)GetProcAddress(g_lib, "brmscuda_query_devices");
    g_log_prob   = (fn_log_prob_t)GetProcAddress(g_lib, "brmscuda_log_prob");
    g_set_variant = (fn_set_variant_t)GetProcAddress(g_lib, "brmscuda_set_nuts_variant");
    g_occupancy  = (fn_occupancy_t)GetProcAddress(g_lib, "brmscuda_nuts_occupancy");
    g_set_capture = (fn_set_capture_t)GetProcAddress(g_lib, "brmscuda_set_state_capture");
    g_get_state  = (fn_get_state_t)GetProcAddress(g_lib, "brmscuda_get_state");
    g_rhat       = (fn_rhat_t)GetProcAddress(g_lib, "brmscuda_rhat");
    g_state_rows = (fn_state_rows_t)GetProcAddress(g_lib, "brmscuda_get_state_rows");
    g_bart_batch = (fn_bart_batch_t)GetProcAddress(g_lib, "bartcuda_run_batch");
    g_bart_score = (fn_bart_score_t)GetProcAddress(g_lib, "bartcuda_score_subgroups");
#else
    if (g_lib) { dlclose(g_lib); g_lib = NULL; }
    g_lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!g_lib) Rf_error("Failed to load '%s': %s", path, dlerror());
    g_run_batch  = (fn_run_batch_t)dlsym(g_lib, "brmscuda_run_batch");
    g_group_epred  = (fn_group_epred_t)dlsym(g_lib, "brmscuda_group_epred");
    g_query_dev  = (fn_query_dev_t)dlsym(g_lib, "brmscuda_query_devices");
    g_log_prob   = (fn_log_prob_t)dlsym(g_lib, "brmscuda_log_prob");
    g_set_variant = (fn_set_variant_t)dlsym(g_lib, "brmscuda_set_nuts_variant");
    g_occupancy  = (fn_occupancy_t)dlsym(g_lib, "brmscuda_nuts_occupancy");
    g_set_capture = (fn_set_capture_t)dlsym(g_lib, "brmscuda_set_state_capture");
    g_get_state  = (fn_get_state_t)dlsym(g_lib, "brmscuda_get_state");
    g_rhat       = (fn_rhat_t)dlsym(g_lib, "brmscuda_rhat");
    g_state_rows = (fn_state_rows_t)dlsym(g_lib, "brmscuda_get_state_rows");
    g_bart_batch = (fn_bart_batch_t)dlsym(g_lib, "bartcuda_run_batch");
    g_bart_score = (fn_bart_score_t)dlsym(g_lib, "bartcuda_score_subgroups");
#endif
    if (!g_run_batch || !g_group_epred || !g_query_dev || !g_log_prob || !g_set_variant || !g_occupancy || !g_set_capture || !g_get_state || !g_rhat || !g_state_rows || !g_bart_batch || !g_bart_score) {
        Rf_error("Missing exported symbols in brmscuda shared library.");
    }
    int nd = 0;
    char buf[2048]; buf[0] = '\0';
    g_query_dev(&nd, buf, sizeof(buf));
    return Rf_mkString(buf);
}

SEXP C_brmscuda_unload(void) {
    if (g_lib) {
#ifdef _WIN32
        FreeLibrary(g_lib);
#else
        dlclose(g_lib);
#endif
        g_lib = NULL;
    }
    g_run_batch = NULL;
    g_group_epred = NULL;
    g_query_dev = NULL;
    g_log_prob = NULL;
    g_set_variant = NULL;
    g_occupancy = NULL;
    g_set_capture = NULL;
    g_get_state = NULL;
    g_rhat = NULL;
    g_state_rows = NULL;
    g_bart_batch = NULL;
    g_bart_score = NULL;
    return R_NilValue;
}

SEXP C_brmscuda_run_batch(
    SEXP s_spec_ints,     // int[8]
    SEXP s_cfg_ints,      // int[13]: [B, N_max, M, D, n_chains, n_warmup, n_post, thin, max_td, use_fp32, grid_mode, G, G_axis, k_gp, weights_mode] -> 15 ints
    SEXP s_cfg_dbls,      // double[2]: [adapt_delta, theta_grid]
    SEXP s_N_vec,         // int[B]
    SEXP s_X_row,         // double[B * N_max * M]
    SEXP s_Y,             // double[B * N_max]
    SEXP s_trials,        // int[B * N_max] or R_NilValue
    SEXP s_col_group,     // int[M]
    SEXP s_col_aux,       // double[B * M] or R_NilValue
    SEXP s_fixed_priors,  // double[3 * M]
    SEXP s_hyper_priors,  // double[32]
    SEXP s_seeds,         // int[B]
    SEXP s_grid_in1,      // double[...] or R_NilValue
    SEXP s_grid_in2,      // double[...] or R_NilValue
    SEXP s_dev_ids,       // int[n_dev]
    SEXP s_dev_weights    // double[n_dev]
) {
    if (!g_run_batch) Rf_error("brmscuda library is not loaded.");
    if (TYPEOF(s_cfg_ints) != INTSXP || Rf_length(s_cfg_ints) < 15) Rf_error("cfg_ints must be an integer vector of length 15.");
    if (TYPEOF(s_cfg_dbls) != REALSXP || Rf_length(s_cfg_dbls) < 2) Rf_error("cfg_dbls must be a double vector of length 2.");
    if (TYPEOF(s_spec_ints) != INTSXP || Rf_length(s_spec_ints) != 8) Rf_error("spec_ints must be an integer vector of length 8.");

    const int* cp = INTEGER(s_cfg_ints);
    int B             = cp[0];
    int N_max         = cp[1];
    int M             = cp[2];
    int D             = cp[3];
    int n_chains      = cp[4];
    int n_warmup      = cp[5];
    int n_post        = cp[6];
    int thin          = cp[7];
    int max_treedepth = cp[8];
    int use_fp32      = cp[9];
    int grid_mode     = cp[10];
    int G             = cp[11];
    int G_axis        = cp[12];
    int k_gp          = cp[13];
    int weights_mode  = cp[14];

    double adapt_delta = REAL(s_cfg_dbls)[0];
    double theta_grid  = REAL(s_cfg_dbls)[1];

    int n_dev = Rf_length(s_dev_ids);

    // Validate sizes before any pointer is handed to the runtime.
    if (B < 1 || N_max < 1 || M < 0 || D < 1 || n_chains < 1 || n_warmup < 1 || n_post < 1 || thin < 1)
        Rf_error("invalid dimensions (B=%d, N_max=%d, M=%d, D=%d, chains=%d, warmup=%d, post=%d, thin=%d).",
                 B, N_max, M, D, n_chains, n_warmup, n_post, thin);
    if (max_treedepth < 1 || max_treedepth > 15) Rf_error("max_treedepth must be in 1..15.");
    if (!(REAL(s_cfg_dbls)[0] > 0.0 && REAL(s_cfg_dbls)[0] < 1.0)) Rf_error("adapt_delta must be in (0, 1).");
    if (use_fp32 < 0 || use_fp32 > 2) Rf_error("unknown precision code %d.", use_fp32);
    if (weights_mode < 0 || weights_mode > 2) Rf_error("unknown weights_mode %d.", weights_mode);
    if ((double)n_chains * (double)n_post > 2147483647.0) Rf_error("chains * draws is too large.");
    {
        const int* sp = INTEGER(s_spec_ints);
        if (N_max > 1024 || M > 700) Rf_error("N_max or M exceeds kernel limits.");
        if (sp[0] < 0 || sp[0] > 3 || sp[1] < 0 || sp[1] > 6 ||
            (sp[2] != 0 && sp[2] != 1) || sp[5] != (sp[0] == 2) ||
            sp[6] != 1 + sp[1] || sp[7] != sp[6] + 2 * sp[2] + sp[5])
            Rf_error("inconsistent family, scales or state offsets in spec_ints.");
        if (sp[2] && (sp[3] < 0 || sp[3] > 3 || sp[4] < 1 || s_col_aux == R_NilValue))
            Rf_error("GP models need a valid covariance, dimension and col_aux.");
        if (D != sp[7] + M) Rf_error("D (%d) must equal idx_z (%d) + M (%d).", D, sp[7], M);
        if (sp[0] == 1 && s_trials == R_NilValue) Rf_error("binomial models need trials.");
    }
    R_xlen_t BN = (R_xlen_t)B * N_max;
    if (TYPEOF(s_N_vec) != INTSXP || Rf_length(s_N_vec) != B) Rf_error("N_vec must have length B.");
    for (int b = 0; b < B; ++b) {
        int nb = INTEGER(s_N_vec)[b];
        if (nb < 1 || nb > N_max) Rf_error("N_vec[%d] = %d is outside 1..N_max (%d).", b + 1, nb, N_max);
    }
    if (TYPEOF(s_X_row) != REALSXP || XLENGTH(s_X_row) != BN * M) Rf_error("X_row must have length B * N_max * M.");
    if (TYPEOF(s_Y) != REALSXP || XLENGTH(s_Y) != BN) Rf_error("Y must have length B * N_max.");
    if (s_trials != R_NilValue && (TYPEOF(s_trials) != INTSXP || XLENGTH(s_trials) != BN))
        Rf_error("trials must have length B * N_max.");
    if (TYPEOF(s_col_group) != INTSXP || Rf_length(s_col_group) != M) Rf_error("col_group must have length M.");
    for (int j = 0; j < M; ++j) {
        int group = INTEGER(s_col_group)[j];
        if ((group < 0 || group > INTEGER(s_spec_ints)[1]) && !(group == 100 && INTEGER(s_spec_ints)[2]))
            Rf_error("col_group is inconsistent with spec_ints.");
    }
    if (s_col_aux != R_NilValue && (TYPEOF(s_col_aux) != REALSXP || XLENGTH(s_col_aux) != (R_xlen_t)B * M))
        Rf_error("col_aux must have length B * M.");
    if (TYPEOF(s_fixed_priors) != REALSXP || Rf_length(s_fixed_priors) != 3 * M) Rf_error("fixed_priors must have length 3 * M.");
    if (TYPEOF(s_hyper_priors) != REALSXP || Rf_length(s_hyper_priors) != 32) Rf_error("hyper_priors must have length 32.");
    if (TYPEOF(s_seeds) != INTSXP || Rf_length(s_seeds) != B) Rf_error("seeds must have length B.");
    if (n_dev < 1 || TYPEOF(s_dev_ids) != INTSXP) Rf_error("at least one device id is required.");
    if (TYPEOF(s_dev_weights) != REALSXP || Rf_length(s_dev_weights) != n_dev) Rf_error("device_weights must have one entry per device.");
    if (grid_mode == 1 && G > 0 && M > 0 &&
        (s_grid_in1 == R_NilValue || TYPEOF(s_grid_in1) != REALSXP || XLENGTH(s_grid_in1) != (R_xlen_t)B * G * M))
        Rf_error("grid_in1 must have length B * G * M.");
    if (grid_mode < 0 || grid_mode > 2 || G < 0) Rf_error("invalid grid settings.");
    if (grid_mode == 2) {
        /* separable 2-D HSGP grid: G = G_axis^2 points, M = k_gp^2 basis functions */
        if (G_axis < 1 || k_gp < 1 || (double)G_axis * G_axis != (double)G || (double)k_gp * k_gp != (double)M)
            Rf_error("grid_mode 2 needs G == G_axis^2 and M == k_gp^2 (G=%d, G_axis=%d, M=%d, k_gp=%d).",
                     G, G_axis, M, k_gp);
        R_xlen_t ng = (R_xlen_t)B * G_axis * k_gp;
        if (s_grid_in1 == R_NilValue || TYPEOF(s_grid_in1) != REALSXP || XLENGTH(s_grid_in1) != ng ||
            s_grid_in2 == R_NilValue || TYPEOF(s_grid_in2) != REALSXP || XLENGTH(s_grid_in2) != ng)
            Rf_error("grid_in1 and grid_in2 must each have length B * G_axis * k_gp.");
        for (R_xlen_t k = 0; k < ng; ++k)
            if (!R_FINITE(REAL(s_grid_in1)[k]) || !R_FINITE(REAL(s_grid_in2)[k]))
                Rf_error("grid_in1 / grid_in2 must be finite.");
    }

    int S_tot = n_chains * n_post;

    uint64_t* seeds64 = (uint64_t*)R_alloc((size_t)B, sizeof(uint64_t));
    const int* s32 = INTEGER(s_seeds);
    for (int b = 0; b < B; ++b) seeds64[b] = (uint64_t)(uint32_t)s32[b];

    SEXP out_gmean  = (grid_mode != 0 && G > 0) ? PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)B * G)) : PROTECT(Rf_allocVector(REALSXP, 0));
    SEXP out_gexc   = (grid_mode != 0 && G > 0) ? PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)B * G)) : PROTECT(Rf_allocVector(REALSXP, 0));
    SEXP out_hyper  = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)B * S_tot * 12));
    SEXP out_div    = PROTECT(Rf_allocVector(INTSXP,  (R_xlen_t)B * n_chains));
    SEXP out_eps    = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)B * n_chains));
    SEXP out_lf     = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)B * n_chains));
    SEXP out_dev_ms = PROTECT(Rf_allocVector(REALSXP, n_dev));
    SEXP out_w      = (weights_mode == 1)
                      ? PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)B * S_tot * (M + 1)))
                      : PROTECT(Rf_allocVector(REALSXP, 0));

    /* Weights come back as doubles (computed and stored in double in fp64 mode). */
    double* out_w_ptr = (weights_mode == 1) ? REAL(out_w) : NULL;

    char err_buf[256]; err_buf[0] = '\0';
    for (int d = 0; d < n_dev; ++d) REAL(out_dev_ms)[d] = 0.0;

    int rc = g_run_batch(
        INTEGER(s_spec_ints), B, INTEGER(s_N_vec), N_max, M, D,
        REAL(s_X_row), REAL(s_Y),
        (s_trials == R_NilValue) ? NULL : INTEGER(s_trials),
        INTEGER(s_col_group),
        (s_col_aux == R_NilValue) ? NULL : REAL(s_col_aux),
        REAL(s_fixed_priors), REAL(s_hyper_priors),
        n_chains, n_warmup, n_post, thin, adapt_delta, max_treedepth, use_fp32,
        seeds64, grid_mode, G, G_axis, k_gp,
        (s_grid_in1 == R_NilValue) ? NULL : REAL(s_grid_in1),
        (s_grid_in2 == R_NilValue) ? NULL : REAL(s_grid_in2),
        theta_grid, weights_mode,
        INTEGER(s_dev_ids), REAL(s_dev_weights), n_dev,
        (grid_mode != 0 && G > 0) ? REAL(out_gmean) : NULL,
        (grid_mode != 0 && G > 0) ? REAL(out_gexc)  : NULL,
        REAL(out_hyper), out_w_ptr,
        INTEGER(out_div), REAL(out_eps), REAL(out_lf),
        REAL(out_dev_ms), err_buf
    );

    if (rc != 0) {
        UNPROTECT(8);
        Rf_error("brmscuda_run_batch failed (rc=%d): %s", rc, err_buf);
    }

    SEXP res = PROTECT(Rf_allocVector(VECSXP, 8));
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 8));
    SET_VECTOR_ELT(res, 0, out_gmean);  SET_STRING_ELT(nms, 0, Rf_mkChar("epred_mean"));
    SET_VECTOR_ELT(res, 1, out_gexc);   SET_STRING_ELT(nms, 1, Rf_mkChar("pr_exceed"));
    SET_VECTOR_ELT(res, 2, out_hyper);  SET_STRING_ELT(nms, 2, Rf_mkChar("hyper_draws"));
    SET_VECTOR_ELT(res, 3, out_w);      SET_STRING_ELT(nms, 3, Rf_mkChar("weights"));
    SET_VECTOR_ELT(res, 4, out_div);    SET_STRING_ELT(nms, 4, Rf_mkChar("n_divergent"));
    SET_VECTOR_ELT(res, 5, out_eps);    SET_STRING_ELT(nms, 5, Rf_mkChar("eps"));
    SET_VECTOR_ELT(res, 6, out_lf);     SET_STRING_ELT(nms, 6, Rf_mkChar("leapfrogs"));
    SET_VECTOR_ELT(res, 7, out_dev_ms); SET_STRING_ELT(nms, 7, Rf_mkChar("dev_ms"));
    Rf_setAttrib(res, R_NamesSymbol, nms);

    UNPROTECT(10);
    return res;
}

SEXP C_brmscuda_group_epred(
    SEXP s_ints,       // [family_id, dev_id, B, N_max, N_new_max, M, S_used]
    SEXP s_N_vec,
    SEXP s_in_group,
    SEXP s_X_obs_row,
    SEXP s_N_new_vec,
    SEXP s_X_new_row
) {
    if (!g_group_epred) Rf_error("brmscuda library is not loaded.");
    if (TYPEOF(s_ints) != INTSXP || Rf_length(s_ints) < 7) Rf_error("ints must be an integer vector of length 7.");

    const int* ip = INTEGER(s_ints);
    int family_id = ip[0];
    int dev_id    = ip[1];
    int B         = ip[2];
    int N_max     = ip[3];
    int N_new_max     = ip[4];
    int M         = ip[5];
    int S_used    = ip[6];
    if (B < 1 || N_max < 1 || N_new_max < 0 || M < 0 || S_used < 1 || family_id < 0 || family_id > 3)
        Rf_error("invalid dimensions for group_epred.");
    if (TYPEOF(s_N_vec) != INTSXP || Rf_length(s_N_vec) != B) Rf_error("N_vec must have length B.");
    for (int b = 0; b < B; ++b) if (INTEGER(s_N_vec)[b] < 0 || INTEGER(s_N_vec)[b] > N_max) Rf_error("N_vec out of range.");
    if (TYPEOF(s_in_group) != INTSXP || XLENGTH(s_in_group) != (R_xlen_t)B * N_max) Rf_error("in_group must have length B * N_max.");
    if (TYPEOF(s_X_obs_row) != REALSXP || XLENGTH(s_X_obs_row) != (R_xlen_t)B * N_max * M) Rf_error("X_obs_row must have length B * N_max * M.");
    if (TYPEOF(s_N_new_vec) != INTSXP || Rf_length(s_N_new_vec) != B) Rf_error("N_new_vec must have length B.");
    for (int b = 0; b < B; ++b) if (INTEGER(s_N_new_vec)[b] < 0 || INTEGER(s_N_new_vec)[b] > N_new_max) Rf_error("N_new_vec out of range.");
    if (N_new_max > 0 &&
        (s_X_new_row == R_NilValue || TYPEOF(s_X_new_row) != REALSXP || XLENGTH(s_X_new_row) != (R_xlen_t)B * N_new_max * M))
        Rf_error("X_new_row must have length B * N_new_max * M.");

    SEXP out_all = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)B * S_used));
    SEXP out_r   = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)B * S_used));
    SEXP out_nr  = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)B * S_used));
    SEXP out_new = (N_new_max > 0) ? PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)B * N_new_max)) : PROTECT(Rf_allocVector(REALSXP, 0));

    char err_buf[256]; err_buf[0] = '\0';

    int rc = g_group_epred(
        family_id, dev_id, B, N_max, N_new_max, M, S_used,
        INTEGER(s_N_vec), INTEGER(s_in_group), REAL(s_X_obs_row),
        INTEGER(s_N_new_vec),
        (N_new_max > 0 && s_X_new_row != R_NilValue) ? REAL(s_X_new_row) : NULL,
        REAL(out_all), REAL(out_r), REAL(out_nr),
        (N_new_max > 0) ? REAL(out_new) : NULL,
        err_buf
    );

    if (rc != 0) {
        UNPROTECT(4);
        Rf_error("brmscuda_group_epred failed (rc=%d): %s", rc, err_buf);
    }

    SEXP res = PROTECT(Rf_allocVector(VECSXP, 4));
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 4));
    SET_VECTOR_ELT(res, 0, out_all); SET_STRING_ELT(nms, 0, Rf_mkChar("mean_all"));
    SET_VECTOR_ELT(res, 1, out_r);   SET_STRING_ELT(nms, 1, Rf_mkChar("mean_in"));
    SET_VECTOR_ELT(res, 2, out_nr);  SET_STRING_ELT(nms, 2, Rf_mkChar("mean_out"));
    SET_VECTOR_ELT(res, 3, out_new); SET_STRING_ELT(nms, 3, Rf_mkChar("new_mean"));
    Rf_setAttrib(res, R_NamesSymbol, nms);

    UNPROTECT(6);
    return res;
}

// Exact log density + gradient at n_pts parameter vectors (one dataset).
SEXP C_brmscuda_log_prob(SEXP s_spec_ints, SEXP s_dims, SEXP s_X_row, SEXP s_Y, SEXP s_trials,
                         SEXP s_col_group, SEXP s_col_aux, SEXP s_fixed_priors, SEXP s_hyper_priors,
                         SEXP s_q, SEXP s_opts) {
    if (!g_log_prob) Rf_error("brmscuda library is not loaded.");
    if (TYPEOF(s_spec_ints) != INTSXP || Rf_length(s_spec_ints) != 8) Rf_error("spec_ints must be an integer vector of length 8.");
    if (TYPEOF(s_dims) != INTSXP || Rf_length(s_dims) < 4) Rf_error("dims must be an integer vector of length 4.");
    if (TYPEOF(s_opts) != INTSXP || Rf_length(s_opts) < 2) Rf_error("opts must be an integer vector of length 2.");
    const int* dm = INTEGER(s_dims);       /* N, M, D, n_pts */
    const int* op = INTEGER(s_opts);       /* use_fp32, dev_id */
    int N = dm[0], M = dm[1], D = dm[2], n_pts = dm[3];
    if (N < 1 || N > 1024 || M < 0 || M > 700 || D < 1 || n_pts < 1) Rf_error("invalid dimensions for log_prob.");
    if (TYPEOF(s_X_row) != REALSXP || XLENGTH(s_X_row) != (R_xlen_t)N * M) Rf_error("X_row must have length N * M.");
    if (TYPEOF(s_Y) != REALSXP || XLENGTH(s_Y) != N) Rf_error("Y must have length N.");
    if (!Rf_isNull(s_trials) && (TYPEOF(s_trials) != INTSXP || XLENGTH(s_trials) != N)) Rf_error("trials must have length N.");
    if (TYPEOF(s_col_group) != INTSXP || Rf_length(s_col_group) != M) Rf_error("col_group must have length M.");
    if (!Rf_isNull(s_col_aux) && (TYPEOF(s_col_aux) != REALSXP || XLENGTH(s_col_aux) != M)) Rf_error("col_aux must have length M.");
    if (TYPEOF(s_fixed_priors) != REALSXP || Rf_length(s_fixed_priors) != 3 * M) Rf_error("fixed_priors must have length 3 * M.");
    if (TYPEOF(s_hyper_priors) != REALSXP || Rf_length(s_hyper_priors) != 32) Rf_error("hyper_priors must have length 32.");
    if (TYPEOF(s_q) != REALSXP || XLENGTH(s_q) != (R_xlen_t)n_pts * D) Rf_error("q must have length n_pts * D.");
    SEXP out_lp = PROTECT(Rf_allocVector(REALSXP, n_pts));
    SEXP out_g  = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n_pts * D));
    char err[256]; err[0] = '\0';
    int rc = g_log_prob(INTEGER(s_spec_ints), N, M, D, REAL(s_X_row), REAL(s_Y),
                        Rf_isNull(s_trials) ? NULL : INTEGER(s_trials), INTEGER(s_col_group),
                        Rf_isNull(s_col_aux) ? NULL : REAL(s_col_aux), REAL(s_fixed_priors), REAL(s_hyper_priors),
                        n_pts, REAL(s_q), op[0], op[1], REAL(out_lp), REAL(out_g), err);
    if (rc != 0) { UNPROTECT(2); Rf_error("brmscuda_log_prob failed (%d): %s", rc, err); }
    SEXP res = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(res, 0, out_lp); SET_VECTOR_ELT(res, 1, out_g);
    UNPROTECT(3);
    return res;
}

// Set the NUTS kernel variant (min chains per SM: 0 = default, 4, 8, 12) for a device.
SEXP C_brmscuda_set_nuts_variant(SEXP s_dev, SEXP s_minb) {
    if (!g_set_variant) Rf_error("brmscuda library is not loaded.");
    int rc = g_set_variant(Rf_asInteger(s_dev), Rf_asInteger(s_minb));
    if (rc != 0) Rf_error("invalid device or variant (%d)", rc);
    return R_NilValue;
}

// Resident chains per SM and SM count for (device, M, N_max, precision, variant).
SEXP C_brmscuda_nuts_occupancy(SEXP s_dev, SEXP s_dims) {
    if (!g_occupancy) Rf_error("brmscuda library is not loaded.");
    const int* d = INTEGER(s_dims); /* M, N_max, prec, minb */
    int nb = 0, nsm = 0;
    int rc = g_occupancy(Rf_asInteger(s_dev), d[0], d[1], d[2], d[3], &nb, &nsm);
    if (rc != 0) Rf_error("occupancy query failed (%d)", rc);
    SEXP out = PROTECT(Rf_allocVector(INTSXP, 2));
    INTEGER(out)[0] = nb; INTEGER(out)[1] = nsm;
    UNPROTECT(1);
    return out;
}

SEXP C_brmscuda_set_state_capture(SEXP s_on) {
    if (!g_set_capture) Rf_error("brmscuda library is not loaded.");
    g_set_capture(Rf_asLogical(s_on) == TRUE);
    return R_NilValue;
}

// Unconstrained draws [D x S x B] and sampler stats [6 x S x B] from the last run (column-major).
SEXP C_brmscuda_get_state(void) {
    if (!g_get_state) Rf_error("brmscuda library is not loaded.");
    int dims[3];
    g_get_state(dims, NULL, NULL);
    R_xlen_t nst = (R_xlen_t)dims[0] * dims[1] * dims[2], nsp = (R_xlen_t)dims[0] * dims[1] * 6;
    SEXP st = PROTECT(Rf_allocVector(REALSXP, nst));
    SEXP sp = PROTECT(Rf_allocVector(REALSXP, nsp));
    SEXP dm = PROTECT(Rf_allocVector(INTSXP, 3));
    INTEGER(dm)[0] = dims[0]; INTEGER(dm)[1] = dims[1]; INTEGER(dm)[2] = dims[2];
    g_get_state(dims, REAL(st), REAL(sp));
    SEXP res = PROTECT(Rf_allocVector(VECSXP, 3));
    SET_VECTOR_ELT(res, 0, dm); SET_VECTOR_ELT(res, 1, st); SET_VECTOR_ELT(res, 2, sp);
    UNPROTECT(4);
    return res;
}

// Split-Rhat per parameter and dataset. s_src: REALSXP [P x S x B] or NULL (the draws
// captured by the last run). s_dims: (P, n_iter, chains, B, nthreads). s_exp: 0-based
// first and last rows to exp() first. s_qtab: normal scores (see brmscuda_rhat).
SEXP C_brmscuda_rhat(SEXP s_src, SEXP s_dims, SEXP s_exp, SEXP s_qtab) {
    if (!g_rhat) Rf_error("brmscuda library is not loaded.");
    if (TYPEOF(s_dims) != INTSXP || Rf_length(s_dims) < 5) Rf_error("rhat: dims must be an integer vector of length 5.");
    if (TYPEOF(s_exp) != INTSXP || Rf_length(s_exp) < 2) Rf_error("rhat: exp range must be an integer vector of length 2.");
    if (TYPEOF(s_qtab) != REALSXP) Rf_error("rhat: qtab must be numeric.");
    const int* d = INTEGER(s_dims);
    const int P = d[0], n = d[1], C = d[2], B = d[3], nt = d[4];
    if (P < 1 || n < 1 || C < 1 || B < 1) Rf_error("rhat: invalid dimensions.");
    const double* src = NULL;
    if (!Rf_isNull(s_src)) {
        if (TYPEOF(s_src) != REALSXP || XLENGTH(s_src) != (R_xlen_t)P * n * C * B) Rf_error("rhat: draws have the wrong length.");
        src = REAL(s_src);
    }
    if (n / 2 >= 2 && XLENGTH(s_qtab) < (R_xlen_t)4 * (n / 2) * C) Rf_error("rhat: normal-score table too short.");
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)P * B));
    int rc = g_rhat(src, P, n, C, B, INTEGER(s_exp)[0], INTEGER(s_exp)[1], REAL(s_qtab), nt, REAL(out));
    if (rc != 0) Rf_error("rhat: no captured draws of the expected size (%d).", rc);
    UNPROTECT(1);
    return out;
}

// Rows lo..hi (0-based) of the captured draws, [(hi-lo+1) x S x B].
SEXP C_brmscuda_get_state_rows(SEXP s_lo, SEXP s_hi) {
    if (!g_get_state || !g_state_rows) Rf_error("brmscuda library is not loaded.");
    int dims[3];
    g_get_state(dims, NULL, NULL);
    const int lo = Rf_asInteger(s_lo), hi = Rf_asInteger(s_hi);
    if (lo < 0 || hi >= dims[2] || hi < lo) Rf_error("state rows out of range.");
    SEXP out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)(hi - lo + 1) * dims[1] * dims[0]));
    if (g_state_rows(lo, hi, REAL(out)) != 0) Rf_error("no captured draws.");
    UNPROTECT(1);
    return out;
}

SEXP C_brmscuda_run_bart(
    SEXP s_ints,       // [B, N_max, P, n_trees, n_chains, n_burn, n_post, thin, G, cache_trees]
    SEXP s_dbls,       // [k_bart, power_bart, base_bart, theta]
    SEXP s_N_vec,
    SEXP s_X_row,
    SEXP s_Y,
    SEXP s_seeds,
    SEXP s_X_grid_row,
    SEXP s_dev_ids,
    SEXP s_dev_weights
) {
    if (!g_bart_batch) Rf_error("brmscuda library is not loaded.");
    const int* ip = INTEGER(s_ints);
    int B = ip[0], N_max = ip[1], P = ip[2], n_trees = ip[3];
    int n_chains = ip[4], n_burn = ip[5], n_post = ip[6], thin = ip[7];
    int G = ip[8], cache_trees = ip[9];

    const double* dp = REAL(s_dbls);
    int n_dev = Rf_length(s_dev_ids);
    uint64_t* seeds64 = (uint64_t*)R_alloc((size_t)B, sizeof(uint64_t));
    const int* s32 = INTEGER(s_seeds);
    for (int b = 0; b < B; ++b) seeds64[b] = (uint64_t)(uint32_t)s32[b];

    SEXP out_gmean = (G > 0) ? PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)B * G)) : PROTECT(Rf_allocVector(REALSXP, 0));
    SEXP out_gexc  = (G > 0) ? PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)B * G)) : PROTECT(Rf_allocVector(REALSXP, 0));
    SEXP out_ms    = PROTECT(Rf_allocVector(REALSXP, n_dev));
    for (int d = 0; d < n_dev; ++d) REAL(out_ms)[d] = 0.0;

    char err_buf[256]; err_buf[0] = '\0';
    int rc = g_bart_batch(
        B, INTEGER(s_N_vec), N_max, P,
        REAL(s_X_row), INTEGER(s_Y),
        n_trees, dp[0], dp[1], dp[2],
        n_chains, n_burn, n_post, thin, seeds64,
        G, (G > 0 && s_X_grid_row != R_NilValue) ? REAL(s_X_grid_row) : NULL,
        dp[3], cache_trees,
        INTEGER(s_dev_ids), REAL(s_dev_weights), n_dev,
        (G > 0) ? REAL(out_gmean) : NULL,
        (G > 0) ? REAL(out_gexc)  : NULL,
        REAL(out_ms), err_buf
    );
    if (rc != 0) {
        UNPROTECT(3);
        Rf_error("bartcuda_run_batch failed (%d): %s", rc, err_buf);
    }

    SEXP res = PROTECT(Rf_allocVector(VECSXP, 3));
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 3));
    SET_VECTOR_ELT(res, 0, out_gmean); SET_STRING_ELT(nms, 0, Rf_mkChar("epred_mean"));
    SET_VECTOR_ELT(res, 1, out_gexc);  SET_STRING_ELT(nms, 1, Rf_mkChar("pr_exceed"));
    SET_VECTOR_ELT(res, 2, out_ms);    SET_STRING_ELT(nms, 2, Rf_mkChar("dev_ms"));
    Rf_setAttrib(res, R_NamesSymbol, nms);
    UNPROTECT(5);
    return res;
}

SEXP C_brmscuda_score_bart(
    SEXP s_ints, // [dev_id, B, N_max, P_max, P, S_used]
    SEXP s_N_vec,
    SEXP s_in_R,
    SEXP s_X_pat_row,
    SEXP s_N_pop_vec,
    SEXP s_X_pop_row
) {
    if (!g_bart_score) Rf_error("brmscuda library is not loaded.");
    const int* ip = INTEGER(s_ints);
    int dev_id = ip[0], B = ip[1], N_max = ip[2], P_max = ip[3], P = ip[4], S_used = ip[5];

    SEXP out_all = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)B * S_used));
    SEXP out_r   = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)B * S_used));
    SEXP out_nr  = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)B * S_used));
    SEXP out_pop = (P_max > 0) ? PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)B * P_max)) : PROTECT(Rf_allocVector(REALSXP, 0));

    char err_buf[256]; err_buf[0] = '\0';
    int rc = g_bart_score(
        dev_id, B, N_max, P_max, P, S_used,
        INTEGER(s_N_vec), INTEGER(s_in_R), REAL(s_X_pat_row),
        INTEGER(s_N_pop_vec),
        (P_max > 0 && s_X_pop_row != R_NilValue) ? REAL(s_X_pop_row) : NULL,
        REAL(out_all), REAL(out_r), REAL(out_nr),
        (P_max > 0) ? REAL(out_pop) : NULL,
        err_buf
    );
    if (rc != 0) {
        UNPROTECT(4);
        Rf_error("bartcuda_score_subgroups failed (%d): %s", rc, err_buf);
    }

    SEXP res = PROTECT(Rf_allocVector(VECSXP, 4));
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 4));
    SET_VECTOR_ELT(res, 0, out_all); SET_STRING_ELT(nms, 0, Rf_mkChar("p_ALL"));
    SET_VECTOR_ELT(res, 1, out_r);   SET_STRING_ELT(nms, 1, Rf_mkChar("p_R"));
    SET_VECTOR_ELT(res, 2, out_nr);  SET_STRING_ELT(nms, 2, Rf_mkChar("p_NR"));
    SET_VECTOR_ELT(res, 3, out_pop); SET_STRING_ELT(nms, 3, Rf_mkChar("p_pop_mean"));
    Rf_setAttrib(res, R_NamesSymbol, nms);
    UNPROTECT(6);
    return res;
}
