# `jax_fit` — Shared JAX GPU Physical-Modeling & Fitting Core

`soundbench/scripts/models/jax_fit/` is the unified GPU synthesis, loss,
optimization, and held-out reporting library shared across Soundbench's
instruments.

## Module layout

- **`dsp.py`**: Reusable JAX DSP building blocks — power-of-2 fractional delay
  lines (`read_pow2`), exact bilinear filters (`butter1_hp_response`,
  `butter3_lp_response`, `peaking_eq_response`, `bell_coeffs_jax`,
  `phase_delay_jax`), homomorphic minimum-phase spectra
  (`minimum_phase_spectrum_jax`), causal modal banks (`modal_bank_response_jax`,
  `wooden_corpus_response_jax`), deterministic residual noise/bloom beds
  (`residual_bloom_noise_jax`), and parametric player-gesture grammars.
- **`oscillators.py`**: `jax.lax.scan` + `jax.vmap` nonlinear self-sustained
  oscillator twins matching Soundbench's Numba CPU engines (`brass_scan`,
  `clarinet_scan`, `flute_scan`, `fiddle_single_scan`, `fiddle_four_scan`).
- **`losses.py`**: Unified GPU losses — A-weighted multi-resolution STFT
  (`multi_scale_stft_loss`), envelope + modulation spectrum
  (`envelope_and_mod_loss`), per-partial slow beating/shimmer
  (`partial_beating_metrics`, `slow_modulation_loss_jax`), and vectorized
  Helmholtz corridor stability (`helmholtz_metrics_jax`).
- **`optimize.py`**: Unified batched global search (`sobol_explore`,
  `batched_de`, `batched_cmaes`, `run_gpu_global_fit`) for bifurcating
  nonlinear oscillators, plus JAX autodiff (`run_gradient_fit` with Optax Adam
  + cosine decay) for smooth differentiable stages.
- **`report.py`**: Shared held-out evaluation, loudness-matched (`pyloudnorm`)
  real-then-model MP3 pair export, and 4-panel comparison triptychs.

## Implemented adapters and family mapping

### Implemented adapters on `jax_fit`

- **Chamber winds** (`soundbench/scripts/models/chamber_fit/gpu_fit.py`, `trajectory_fit.py`): batched trumpet parameter fitting (`oscillators.brass_scan`, `dsp.{bell,butter,peaking}`, `run_gpu_global_fit`), multi-second phrase gesture fitting (`multi_scale_stft_loss` + `envelope_and_mod_loss`), and `residual_bloom_noise_jax` polish (`run_gradient_fit`).
- **Bowed strings** (`soundbench/scripts/bowed_gpu.py`, `trajectory_fit.py`): full-compass Helmholtz corridor calibration (`oscillators.fiddle_single_scan`, `helmholtz_metrics_jax`), differentiable wooden-corpus body fitting (`dsp.wooden_corpus_response_jax`, `multi_scale_stft_loss` + `slow_modulation_loss_jax`, `run_gradient_fit`), and multi-second phrase gesture fitting (`run_gpu_global_fit`).

### Mapping existing linear fitters onto `jax_fit`

Existing instrument fitters (`banjo_fit/`, `electric_guitar_fit/`, `bars_fit.py`, `shaken_fit.py`) remain standalone today and map cleanly onto the same shared primitives when migrated:

| Instrument family | Synthesis twin | Loss terms | Optimizer |
|---|---|---|---|
| **Plucked strings** (`banjo`, `electric_guitar`, `guitar`, `mandolin`, `dobro`, `bass`) | Frequency-domain waveguide loop + `dsp.minimum_phase_spectrum_jax` + `dsp.modal_bank_response_jax` | `multi_scale_stft_loss` + partial decay | `run_gradient_fit` (Adam + cosine decay), optional `sobol_explore` multi-start |
| **Struck bars & percussion** (`bars`, `shaken`, `drums`) | `dsp.modal_bank_response_jax` + `dsp.residual_bloom_noise_jax` | `multi_scale_stft_loss` + `envelope_and_mod_loss` | `run_gpu_global_fit` (branch/click/collision geometry) + `run_gradient_fit` (modal damping/gains) |
