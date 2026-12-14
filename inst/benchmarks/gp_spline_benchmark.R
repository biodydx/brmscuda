# GP and spline throughput: brmscuda vs brms + CmdStan.
# CPU: 128 datasets on a 16-worker PSOCK cluster. GPU: 1024 datasets (the same 128 first,
# a second argument changes the number) on one GPU and on all GPUs. Speedups are per fit.
# Needs cmdstanr, CmdStan and (for "both") two GPUs. Run one model per call:
#   Rscript gp_spline_benchmark.R blrm | matern32 | calibrated | p3 | spline_p1 | tps_p1 | spline_p4 [n_gpu_fits]
# The 20x20 GP (p3) with diagnostics = "full" needs 512 GPU fits to fit in 16 GB.
suppressPackageStartupMessages({ library(brms); library(brmscuda) })
kind <- commandArgs(TRUE)[1]
f <- switch(kind,
  matern32 = y ~ gp(x1, x2, k = 12, c = 1.5, cov = "matern32"),
  calibrated = y ~ gp(x1, x2, k = 12, c = 1.5, cov = "exp_quad"),
  p3 = y ~ gp(x1, x2, k = 20, c = 5, cov = "exp_quad"),
  spline_p1 = y ~ t2(x1, x2, bs = "ps", k = c(8, 8)),
  spline_p4 = y ~ t2(x1, x2, bs = "ps", k = c(16, 16)),
  tps_p1 = y ~ s(x1, x2, k = 25),
  blrm = y ~ arm * bmpos,
  stop("unknown model"))
is_gp <- kind %in% c("matern32", "calibrated", "p3")
p <- if (kind == "blrm") {
  # BLRM for an enrichment design: treatment effect by biomarker subgroup
  c(prior(normal(-1, 1.5), class = Intercept), prior(normal(0, 1.5), class = b))
} else if (is_gp) {
  c(prior(normal(-1.09861, 0.9), class = Intercept), prior(student_t(3, 0, 2.5), class = sdgp),
    prior(lognormal(log(0.5), 0.5), class = lscale, coef = gpx1x2))
} else {
  c(prior(normal(-1.09861, 0.9), class = Intercept), prior(normal(0, 5), class = b),
    if (kind == "spline_p4") prior(student_t(3, 0, 2.5), class = sds) else prior(exponential(1.5), class = sds))
}
set.seed(1020)
B <- 128L                                   # CPU fits (same as the GP runs)
BG <- as.integer(if (length(commandArgs(TRUE)) > 1) commandArgs(TRUE)[2] else 1024L)  # GPU fits
dl_all <- lapply(seq_len(BG), function(i) {
  x1 <- as.numeric(scale(runif(150)))
  x2 <- as.numeric(scale(runif(150)))
  y <- rbinom(150, 1, plogis(-1.1 + sin(2*x1) * cos(2*x2) + 0.3*x2))
  data.frame(x1, x2, y)
})
dl <- dl_all[seq_len(B)]                    # first 128 are the GP runs' datasets
nd <- expand.grid(x1 = c(-1,0,1), x2 = c(-1,0,1))
if (kind == "blrm") {
  # Enrichment design: 200 patients, 1:1 arms, about half biomarker-positive.
  # Control 25%; treatment 45% in biomarker-positive, 28% in biomarker-negative.
  set.seed(1020)
  dl_all <- lapply(seq_len(BG), function(i) {
    arm <- rep(0:1, 100); bmpos <- rbinom(200, 1, 0.5)
    p <- ifelse(arm == 0, 0.25, ifelse(bmpos == 1, 0.45, 0.28))
    data.frame(arm, bmpos, y = rbinom(200, 1, p))
  })
  dl <- dl_all[seq_len(B)]
  nd <- expand.grid(arm = 0:1, bmpos = 0:1)
}
control <- list(adapt_delta = 0.98, max_treedepth = 12L)
run <- function(d, devices) brm_cuda_batch(f, d, prior = p, family = bernoulli(),
    newdata_list = nd, chains = 4, iter = 1500, warmup = 500, seeds = 1000,
    adapt_delta = control$adapt_delta, max_treedepth = control$max_treedepth, devices = devices,
    diagnostics = "full")
cat("Design",kind, "hash",digest::digest(dl),"\n")
print(f)
tmpl <- brm(f,data=dl[[1]],family=bernoulli(),prior=p,chains=0,backend="cmdstanr",silent=2,refresh=0)
print(prior_summary(tmpl))
fit_cpu <- function(i) {
  fit <- update(tmpl,newdata=dl[[i]],recompile=FALSE,chains=4,cores=1,warmup=500,iter=1500,
                refresh=0,silent=2,seed=2000L+i,control=control)
  pred <- colMeans(posterior_epred(fit,newdata=nd))
  np <- nuts_params(fit)
  c(pred,sum(np$Value[np$Parameter=="divergent__"]))
}
prev <- paste0(kind,"_cpu.csv")
if (file.exists(paste0(kind,"_ref.rds")) && file.exists(prev)) {
  ref <- readRDS(paste0(kind,"_ref.rds")); tc <- c(elapsed = read.csv(prev)$cpu)
  cat("CPU (reused)",tc,"\n")
} else {
invisible(fit_cpu(1))
cl <- parallel::makePSOCKcluster(16)
invisible(parallel::clusterEvalQ(cl, suppressPackageStartupMessages(library(brms))))
parallel::clusterExport(cl,c("fit_cpu","nd","tmpl","dl","control"))
tc <- system.time(ref <- parallel::parLapplyLB(cl,seq_len(B),fit_cpu))["elapsed"]
parallel::stopCluster(cl)
ref <- do.call(rbind,ref)
saveRDS(ref,paste0(kind,"_ref.rds")); write.csv(data.frame(cpu=tc),prev,row.names=FALSE)
cat("CPU",tc,"\n")
}
invisible(run(dl[1:2],NULL))
t1 <- system.time(a <- run(dl_all,NULL))["elapsed"]
cat("GPU1",t1,"\n")
invisible(run(dl_all,"all"))   # learn the two-GPU split at this batch size
t2 <- system.time(b <- run(dl_all,"all"))["elapsed"]
cat("GPU2",t2,"\n")
stopifnot(identical(a$predictions,b$predictions), identical(a$diagnostics,b$diagnostics),
          all(is.finite(ref)),all(is.finite(a$predictions$epred_mean)),all(b$gpu_ms>0))
err <- ref[,1:nrow(nd)] - a$predictions$epred_mean[seq_len(B),]
saveRDS(list(cpu=ref,gpu=a$predictions,diag=a$diagnostics),paste0(kind,"_results.rds"))
res <- data.frame(model=kind, B_cpu=B, B_gpu=BG, cpu=tc, single=t1, both=t2,
                  cpu_per_fit=tc/B, single_per_fit=t1/BG, both_per_fit=t2/BG,
                  speedup1=(tc/B)/(t1/BG), speedup2=(tc/B)/(t2/BG),
                  kernel1=sum(a$gpu_ms)/1000, kernel2=max(b$gpu_ms)/1000, route=a$prep_route,
                  rmse=sqrt(mean(err^2)), max_abs=max(abs(err)), div_cpu=sum(ref[,ncol(ref)]),
                  div_gpu=sum(a$diagnostics$n_divergent[seq_len(B)]),trials_div_cpu=sum(ref[,ncol(ref)]>0),
                  trials_div_gpu=sum(a$diagnostics$n_divergent[seq_len(B)]>0),
                  gpu_fits_div=sum(a$diagnostics$n_divergent>0), rhat_failed_all=sum(!is.finite(a$diagnostics$max_rhat) | a$diagnostics$max_rhat>1.01))
print(res)
write.csv(res,paste0(kind,"_results.csv"),row.names=FALSE)
