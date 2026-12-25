# GPU NUTS sampling smoke test (plan section 5 feature loop step 8 wiring:
# brmscuda_sample -> gpu_runner sample mode -> C_engine_run ->
# brmscuda_nuts.cuh). The full posterior-parity gate vs Stan lives in
# inst/validation/run_g3_short.R; this test only checks the wiring and basic
# sampler sanity at a fixed seed (deterministic on a given GPU).

test_that("brmscuda_sample runs the GPU NUTS sampler end to end", {
  skip_if_not(cuda_available(compile = TRUE),
              "CUDA GPU or nvcc toolchain not available")

  set.seed(20261210)
  N <- 120L
  x1 <- rnorm(N)
  x2 <- rnorm(N)
  d <- data.frame(y = rbinom(N, 1, plogis(-0.3 + 0.9 * x1 - 0.6 * x2)),
                  x1 = x1, x2 = x2)
  ir <- brmscuda::brmscuda_ir(brms::bf(y ~ x1 + x2), data = d,
                              family = brms::bernoulli())

  g <- brmscuda::brmscuda_sample(ir, chains = 2L, warmup = 200L, draws = 200L,
                                 seed = 42L, device = 0L)

  # Shapes + wiring
  expect_identical(dim(g$draws_q), c(400L, ir$D))
  expect_identical(length(g$lp), 400L)
  expect_identical(length(g$divergent), 400L)
  expect_identical(length(g$init_fail), 2L)
  expect_identical(g$meta$chains, 2L)

  # Sampler sanity
  expect_identical(sum(g$init_fail), 0L)
  expect_true(all(is.finite(g$draws_q)))
  expect_true(all(is.finite(g$lp)))
  expect_true(all(g$divergent %in% c(0L, 1L)))
  expect_true(all(g$accept > 0 & g$accept <= 1))
  expect_true(all(g$treedepth >= 0 & g$treedepth <= 10L))
  expect_true(all(g$stepsize > 0))

  # Posterior recovery at the generative truth (bernoulli default priors are
  # unbounded => identity transforms, draws_q is already on the constrained
  # scale). Fixed seed => deterministic; loose bands absorb MCSE noise.
  b1 <- g$draws_q[, 1]
  b2 <- g$draws_q[, 2]
  expect_lt(abs(mean(b1) - 0.9), 0.35)
  expect_lt(abs(mean(b2) + 0.6), 0.35)
  expect_gt(mean(g$lp), -Inf)
})

test_that("brmscuda_sample supports dense_e metric (Item 38)", {
  skip_if_not(cuda_available(compile = TRUE),
              "CUDA GPU or nvcc toolchain not available")

  set.seed(2026)
  N <- 150L
  z <- rnorm(N)
  x1 <- z + 0.15 * rnorm(N)
  x2 <- z + 0.15 * rnorm(N)
  d <- data.frame(y = 1.0 + 1.5 * x1 - 1.2 * x2 + rnorm(N, 0, 0.8),
                  x1 = x1, x2 = x2)
  ir <- brmscuda::brmscuda_ir(brms::bf(y ~ x1 + x2), data = d,
                              family = stats::gaussian())

  gd <- brmscuda::brmscuda_sample(ir, chains = 2L, warmup = 300L, draws = 300L,
                                  seed = 42L, device = 0L, metric = "dense_e",
                                  quiet = TRUE)
  expect_identical(gd$meta$metric, "dense_e")
  expect_identical(sum(gd$init_fail), 0L)
  expect_true(all(is.finite(gd$draws_q)))
  expect_identical(sum(gd$divergent), 0L)
  expect_lt(abs(mean(gd$draws_q[, 1L]) - 1.5), 0.5)
  expect_lt(abs(mean(gd$draws_q[, 2L]) + 1.2), 0.5)
})