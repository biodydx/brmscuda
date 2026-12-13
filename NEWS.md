# brmscuda 0.0.1

Experimental release for batched NUTS on one or more NVIDIA GPUs.

* Removed optional subset refits from batch sampling. Use
  `brmscuda_check_density()` to compare against Stan at shared points
  and `brmscuda_quadrature()` for balanced two-arm trial references.

* Fit Bernoulli, binomial, Gaussian and Poisson models with fixed effects,
  penalised smooths, independent group effects and approximate Gaussian processes.
* Normal and Student-t priors on the centred intercept and slopes can be
  specified separately. Set explicit priors for comparisons with brms.
* Batch checks include data-dependent GP length scales, factor coding,
  finite designs, scale priors and device allocation.
* Compare posterior summaries and predictions against brms with the scripts
  in inst/validation. The manual describes the validation and benchmarks.
* This replacement of 0.0.1 omits the experimental BART interface. Reinstall
  explicitly if you have the earlier build with the same version number.

* Batches of smooth, GP or group-level models with `newdata_list` now prepare
  their datasets on several CPU workers (from 64 datasets). This step was
  single-threaded and took longer than the GPU sampling for big batches.
  `options(brmscuda.prep_workers = n)` sets the number of workers; 1 turns it off.
  The designs, and so the draws, are unchanged.
* Batch R-hat now runs in compiled code on all CPU threads (about 30x faster,
  same values). `options(brmscuda.rhat_threads = n)` limits the threads. Full
  diagnostics no longer copy every draw into R.
* The two-GPU split is only learned from batches that fill every GPU, so a small
  batch no longer skews the split for the next big one.
* The README is short; the detail is in the manual, `vignette("brmscuda")`.
