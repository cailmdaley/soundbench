"""Shared JAX GPU physical-modeling & instrument-fitting library for Soundbench.

Unifies DSP primitives, nonlinear `lax.scan` oscillator twins, acoustic losses,
batched global + gradient optimizers, and held-out reporting across all
Soundbench instruments.
"""
from soundbench.scripts.models.jax_fit.dsp import (
    BOWED_GESTURE_BOUNDS,
    BOWED_GESTURE_KEYS,
    WIND_GESTURE_BOUNDS,
    WIND_GESTURE_KEYS,
    apply_freq_response,
    bell_coeffs_jax,
    biquad_lowpass_jax,
    butter1_hp_response,
    butter1_lp_response,
    butter2_hp_response,
    butter2_lp_response,
    butter3_lp_response,
    decay_rate_jax,
    discrete_loop_jax,
    extract_causal_ir,
    fir_loss_jax,
    inv_sigmoid,
    minimum_phase_spectrum_jax,
    modal_bank_response_jax,
    peaking_eq_response,
    phase_delay_jax,
    read_pow2,
    residual_bloom_noise_jax,
    rlc_lowpass_response_jax,
    wooden_corpus_response_jax,
)
from soundbench.scripts.models.jax_fit.losses import (
    a_weight_linear,
    envelope_and_mod_loss,
    helmholtz_metrics_jax,
    multi_scale_stft_loss,
    partial_beating_metrics,
    slow_modulation_loss_jax,
    stft_mag_jax,
)
from soundbench.scripts.models.jax_fit.optimize import (
    GlobalFitResult,
    GradientFitResult,
    batched_cmaes,
    batched_de,
    run_gpu_global_fit,
    run_gradient_fit,
    sobol_explore,
)
from soundbench.scripts.models.jax_fit.oscillators import (
    brass_scan,
    clarinet_scan,
    fiddle_four_scan,
    fiddle_single_scan,
    flute_scan,
)
from soundbench.scripts.models.jax_fit.report import (
    match_lufs,
    plot_comparison_triptych,
    write_audio_mp3,
    write_loudness_matched_pair_mp3,
)

__all__ = [
    # dsp
    "read_pow2", "biquad_lowpass_jax", "bell_coeffs_jax", "phase_delay_jax",
    "butter1_hp_response", "butter1_lp_response", "butter2_hp_response", "butter2_lp_response",
    "butter3_lp_response", "rlc_lowpass_response_jax", "decay_rate_jax", "fir_loss_jax",
    "discrete_loop_jax", "inv_sigmoid",
    "peaking_eq_response", "apply_freq_response", "minimum_phase_spectrum_jax",
    "modal_bank_response_jax", "wooden_corpus_response_jax", "residual_bloom_noise_jax",
    "extract_causal_ir", "WIND_GESTURE_KEYS", "WIND_GESTURE_BOUNDS",
    "BOWED_GESTURE_KEYS", "BOWED_GESTURE_BOUNDS",
    # oscillators
    "brass_scan", "clarinet_scan", "flute_scan", "fiddle_single_scan", "fiddle_four_scan",
    # losses
    "a_weight_linear", "stft_mag_jax", "multi_scale_stft_loss",
    "envelope_and_mod_loss", "partial_beating_metrics", "slow_modulation_loss_jax",
    "helmholtz_metrics_jax",
    # optimize
    "GlobalFitResult", "GradientFitResult", "sobol_explore", "batched_de",
    "batched_cmaes", "run_gpu_global_fit", "run_gradient_fit",
    # report
    "match_lufs", "write_loudness_matched_pair_mp3", "write_audio_mp3", "plot_comparison_triptych",
]
