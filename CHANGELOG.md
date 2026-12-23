# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

## [0.5.0] - 2026-12-23

### Added
- Added `sarsa.multisession` for pooled multi-session fitting of a single subject: `fit_subject`, `run_subject`, `run_and_loss_subject`, and `SubjectFitResult`. A per-parameter `share_mask` selects which canonical/user parameters are shared across sessions versus session-specific; `Q` is threaded across session boundaries with a configurable gap rule (`carry`/`decay`/`reset`) and fixed `gap_decay`.
- Added optional stratified multi-start optimization (`n_starts`, `seed`) and MAP estimation (`prior_logpdf`) to `sarsa.fit()` and `multisession.fit_subject()`, along with exact normalized prior builders `beta_logpdf`, `gamma_logpdf`, `normal_logpdf`, `make_sarsa_prior`, and `multisession.make_subject_prior`.

### Changed
- Tightened canonical SARSA bounds to strict open-interval interior boxes: `alpha ∈ (EPS, 1 - EPS)`, `beta ∈ (EPS, MAX_BETA]` (`MAX_BETA = 20`), and `gamma ∈ (EPS, 1 - EPS)` to exclude degenerate boundary edges under pure MLE as well as MAP.
- Extracted `sarsa.priors` and `sarsa.optim` modules to decompose prior builders, subspace validation, and shared multi-start optimization while preserving all existing re-exports on `sarsa.sarsa`.

### Fixed
- Fixed causal policy timing in `sarsa.run()`: for consecutive on-policy SARSA transitions, action `a_t` (`t >= 1`) is now scored under pre-update `Q_{t-1}` (and `a_0` under `Q_0`) rather than post-update `Q_t`, eliminating future-action leakage when states repeat (`s_t == s_{t-1}`) and restoring normalized conditional likelihoods and unbiased parameter recovery.
- Replaced `np.nanmean` with `np.mean` in `cross_entropy()` and validated finiteness of `q0` and callback-returned rewards so corrupted/overflowed rollouts cannot be silently dropped from the loss.
- Prevented premature overflow in `action_logprob()` by shifting action values before scaling by `beta` (with exact uniform short-circuit at `beta == 0`), and prevented catastrophic cancellation at `alpha == 1` and integer-dtype truncation in `update()`.
- Emitted a `RuntimeWarning` in `fit()` and `fit_subject()` when L-BFGS-B terminates with `res.success == False`.
- Added domain validation for trainable `p0`, `user_param_bounds` ordering/finiteness, `policy_beta <= MAX_BETA`, and `run_subject()` `gap_rule`/`gap_decay`/non-empty `sessions`; updated `EPS` description in `docs/manual.md`.

## [0.4.0] - 2026-04-13

### Changed
- `fit()` now treats `beta` as a fixed policy hyperparameter by default and only optimizes it when `fit_beta=True` is requested.
- Fixed parameters are now removed from the optimization subspace instead of being overwritten inside the objective, improving conditioning when parameters such as `beta` are held constant.
- `fit()` now selects `L-BFGS-B` explicitly for bounded optimization.
- Canonical SARSA bounds now use edge-safe box domains: `alpha ∈ [0, 1]`, `beta ∈ [0, ∞)`, and `gamma ∈ [0, 1)`.
- `fit()` now warns when trainable canonical SARSA parameters land on active bounds, since this often indicates weak identifiability or conditioning.
- Explicit fixed parameters supplied through `static_params` are now validated against their declared bounds.

## [0.3.0] - 2026-04-11

### Added
- Added `concat_params()` and `split_params()` helpers to centralize packing and unpacking of flat optimizer vectors into SARSA-owned and user-defined parameter blocks.

### Changed
- Refactored parameter handling around explicit `sarsa_params` and `user_params` blocks while preserving a single flat optimizer vector internally.
- Changed the reward callback contract: `transition_reward_func` now receives `user_params` rather than the full parameter vector — **breaking change**.
- Introduced `user_param_bounds` as the preferred `fit()` argument name; `custom_param_bounds` remains accepted as a deprecated compatibility alias.
- Switched package metadata to file-backed dynamic versioning with `src/sarsa/__about__.py` as the single source of truth.

## [0.2.0] - 2026-04-11

### Added
- Added vanilla SARSA mode: `run`/`fit` use `Quintuple.r2` directly when no `transition_reward_func` is provided, removing boilerplate for standard reward setups.
- Added validation that extra trainable parameters require a reward callback.

### Changed
- Refactored reward callback to transition-based signature (`transition_reward_func` now receives `(params, s1, a1, s2)` and returns `(s2, reward)`) — **breaking change**.
- Added validation for quintuples and Q-table shapes in `run`/`fit`, raising clearer errors for invalid indices.

### Fixed
- Fixed SARSA updates to propagate Q-values sequentially during `run` and `fit`.

## [0.1.0] - 2025-01-10

### Added
- Documented Ruff linting and formatting commands in `AGENTS.md`.
- Provided an `examples` optional dependency that includes JupyterLab for notebook workflows.

### Changed
- Applied `uvx ruff format` across the repository to enforce consistent style.
- Converted the source tree to a `src/sarsa` package layout for distribution.
- Relocated the SARSA runner and experiment helpers into a top-level `examples/` directory to keep algorithms standalone.
- Removed the package-level entry point and captured orchestration inside `examples/sarsa.ipynb` as an interactive example.
- Kept experiment helpers next to the walkthrough so the `sarsa` package remains task-agnostic.
- Computed stepwise rewards during `run` so `update` can consume them directly, keeping reward-related parameters consistent across trajectories.

[Unreleased]: https://github.com/yuanz271/sarsa/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/yuanz271/sarsa/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/yuanz271/sarsa/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/yuanz271/sarsa/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/yuanz271/sarsa/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/yuanz271/sarsa/releases/tag/v0.1.0
