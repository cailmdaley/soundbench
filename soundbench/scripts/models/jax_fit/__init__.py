"""Shared JAX GPU physical-modeling & instrument-fitting library for Soundbench.

Unifies DSP primitives, nonlinear `lax.scan` oscillator twins, acoustic losses,
batched global + gradient optimizers, and held-out reporting across all
Soundbench instruments. Submodules load lazily so pure-NumPy helpers (such as
`batched_cmaes`) can be imported without JAX installed.
"""
from importlib import import_module

_SUBMODULE_EXPORTS = {
    "dsp": (
        "BOWED_GESTURE_BOUNDS", "BOWED_GESTURE_KEYS", "WIND_GESTURE_BOUNDS", "WIND_GESTURE_KEYS",
        "apply_freq_response", "bell_coeffs_jax", "biquad_lowpass_jax",
        "butter1_hp_response", "butter1_lp_response", "butter2_hp_response",
        "butter2_lp_response", "butter3_lp_response", "decay_rate_jax", "discrete_loop_jax",
        "extract_causal_ir", "fir_loss_jax", "inv_sigmoid", "minimum_phase_spectrum_jax",
        "modal_bank_response_jax", "peaking_eq_response", "phase_delay_jax", "read_pow2",
        "residual_bloom_noise_jax", "rlc_lowpass_response_jax", "wooden_corpus_response_jax",
    ),
    "losses": (
        "a_weight_linear", "envelope_and_mod_loss", "helmholtz_metrics_jax",
        "multi_scale_stft_loss", "partial_beating_metrics", "slow_modulation_loss_jax",
        "stft_mag_jax",
    ),
    "optimize": (
        "GlobalFitResult", "GradientFitResult", "batched_cmaes", "batched_de",
        "run_gpu_global_fit", "run_gradient_fit", "sobol_explore",
    ),
    "oscillators": (
        "brass_scan", "clarinet_scan", "fiddle_four_scan", "fiddle_single_scan", "flute_scan",
    ),
    "report": (
        "match_lufs", "plot_comparison_triptych", "write_audio_mp3",
        "write_loudness_matched_pair_mp3",
    ),
}

_SYMBOL_TO_SUBMODULE = {
    symbol: sub for sub, symbols in _SUBMODULE_EXPORTS.items() for symbol in symbols
}
__all__ = list(_SYMBOL_TO_SUBMODULE)


def __getattr__(name: str):
    sub = _SYMBOL_TO_SUBMODULE.get(name)
    if sub is not None:
        mod = import_module(f"{__name__}.{sub}")
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
