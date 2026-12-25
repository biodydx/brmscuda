# References and provenance

brmscuda re-implements published algorithms in CUDA C++. Parts of its density
code are ports of functions of the Stan Math Library (BSD 3-Clause, see `inst/COPYRIGHTS`).
It does not copy code from brms, mgcv or dbarts. brms and mgcv are imported packages.

## Algorithms

| Component | Reference |
|---|---|
| No-U-Turn Sampler, multinomial trajectory sampling, generalised U-turn criterion | Hoffman, M. D. and Gelman, A. (2014). The No-U-Turn Sampler. *JMLR* 15, 1593–1623. Betancourt, M. (2017). A conceptual introduction to Hamiltonian Monte Carlo. arXiv:1701.02434. Behaviour follows the Stan Reference Manual (MCMC sampling chapter). |
| Dual-averaging step-size adaptation; windowed diagonal metric adaptation (75 / 25 / 50 windows) | Hoffman and Gelman (2014), Section 3.2; Stan Reference Manual, "HMC algorithm parameters". Welford, B. P. (1962). *Technometrics* 4, 419–420. |
| Rank-normalised split-R-hat (bulk and folded) | Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. and Bürkner, P.-C. (2021). Rank-normalization, folding, and localization: an improved R-hat. *Bayesian Analysis* 16, 667–718. |
| Hilbert-space approximate Gaussian processes and spectral densities | Solin, A. and Särkkä, S. (2020). *Statistics and Computing* 30, 419–446. Riutort-Mayol, G. et al. (2023). *Statistics and Computing* 33, 17. |
| Smooths as mixed-model terms | Wood, S. N. (2017). *Generalized Additive Models* (2nd ed.), CRC. Bases from `mgcv::smoothCon()` / `mgcv::smooth2random()`. |
| Bayesian additive regression trees | Chipman, H. A., George, E. I. and McCulloch, R. E. (2010). BART: Bayesian additive regression trees. *Annals of Applied Statistics* 4, 266–298. |
| Simulation-based calibration | Talts, S., Betancourt, M., Simpson, D., Vehtari, A. and Gelman, A. (2018). arXiv:1804.06788. |
| Random numbers: xoshiro256** per chain, seeded with SplitMix64; momenta from a stateless SplitMix64 hash with the Box–Muller transform | Blackman, D. and Vigna, S. (2021). Scrambled linear pseudorandom number generators. *ACM TOMS* 47(4), 36. Steele, G. L., Lea, D. and Flood, C. H. (2014). Fast splittable pseudorandom number generators. *OOPSLA '14*. Box, G. E. P. and Muller, M. E. (1958). *Ann. Math. Stat.* 29, 610–611. |

## Software used at run time

- **brms** (Bürkner, P.-C. (2017). *Journal of Statistical Software* 80(1)),
  GPL-2: builds the design matrices, priors and, for `brm_cuda()`, the
  returned `brmsfit`. Predictions of smooth terms on new data call brms's own
  internal `s2rPred()`; brmscuda does not include a copy of it.
- **mgcv** (Wood), GPL (>= 2): smooth bases.
- **rstan**: holds the draws inside the returned `brmsfit`.
- **posterior**: draws formats and diagnostics.

brmscuda's own code is MIT-licensed. Installing it installs brms and mgcv,
which keep their own (GPL) licences.
