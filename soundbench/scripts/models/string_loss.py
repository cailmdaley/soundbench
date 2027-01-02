"""Contractive FIR waveguide loss and dispersion stages fitted to string partials.

A minimum-phase FIR avoids spending the delay budget on a linear-phase filter.
A Lipschitz bound between frequency samples certifies contraction on the entire
unit circle, not just the design grid. Pitch compensation uses the actual FIR
phase at the fundamental. The bank interpolates adjacent MIDI pitches; convex
interpolation preserves contraction.
"""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import threading

import numpy as np
from scipy.fft import rfft as _rfft
from scipy.optimize import minimize_scalar
from scipy.signal import firwin2, minimum_phase

TAPS = 65
PITCHES = np.arange(21.0, 110.0)


def _cache_dir() -> Path:
    base = os.environ.get("SOUNDBENCH_CACHE_DIR")
    return Path(base) if base else Path.home() / ".cache" / "soundbench"


def cached_arrays(namespace: str, key_str: str, compute):
    """Load or compute and atomically cache a tuple of NumPy arrays on disk."""
    digest = hashlib.sha256(key_str.encode()).hexdigest()[:24]
    path = _cache_dir() / namespace / f"{digest}.npz"
    if path.is_file():
        try:
            with np.load(path) as data:
                return tuple(data[f"a{i}"] for i in range(len(data.files)))
        except Exception:
            pass
    arrays = compute()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{digest}.{os.getpid()}.{threading.get_ident()}.tmp.npz")
        np.savez(tmp, **{f"a{i}": np.asarray(a) for i, a in enumerate(arrays)})
        os.replace(tmp, path)
    except OSError:
        pass
    return arrays


@lru_cache(maxsize=8)
def _design_grid(fs):
    grid = np.linspace(0, fs / 2, 4097)
    return grid, np.log(np.maximum(grid, 1))


@lru_cache(maxsize=16)
def _tap_indices(taps):
    return np.arange(taps, dtype=float)


def design_loss(frequency, rates, fundamental, taps=TAPS, fs=48000):
    grid, log_grid = _design_grid(fs)
    rate = np.interp(log_grid, np.log(frequency), rates)
    target = np.exp(-rate / fundamental)
    linear = firwin2(2 * taps - 1, grid, target ** 2, fs=fs)
    h = minimum_phase(linear, n_fft=32768)
    # |dH/dw| <= sum k*|h[k]|. Every w is within pi/N of a grid point.
    count = 32768
    response = _rfft(h, count)
    bound = np.max(np.abs(response)) + np.pi / count * np.sum(_tap_indices(len(h)) * np.abs(h))
    if bound >= 1 - 1e-7:
        h *= (1 - 1e-7) / bound
    return h


def loss_bank(strings, *, paired: bool = True, min_t60: float | None = 3.0):
    """Build and cache a contractive loss-filter bank for a string table."""
    keys = ("decay_hz", "decay_t60", "polarization_rate")
    payload = {k: strings[k] for k in keys if k in strings}
    return _loss_bank(json.dumps(payload, sort_keys=True), paired, min_t60)


@lru_cache(maxsize=16)
def _loss_bank(serialized: str, paired: bool, min_t60: float | None):
    def _build():
        strings = json.loads(serialized)
        frequency = np.array(strings["decay_hz"], dtype=float)
        rates = np.log(1000.0) / np.array(strings["decay_t60"], dtype=float)
        count = len(rates)
        lanes = 2 * count if paired else count
        multipliers = strings.get("polarization_rate", [1.0] * count)
        min_rate = (np.log(1000.0) / min_t60) if min_t60 is not None else None
        bank = np.empty((lanes, len(PITCHES), TAPS))
        lane_cache = {}
        f0s = 440.0 * 2.0 ** ((PITCHES - 69.0) / 12.0)
        for lane in range(lanes):
            s = lane % count
            lane_rates = rates[s] * (multipliers[s] if (paired and lane >= count) else 1.0)
            if min_rate is not None:
                lane_rates = np.maximum(lane_rates, min_rate)
            key = lane_rates.tobytes()
            if key in lane_cache:
                bank[lane] = bank[lane_cache[key]]
                continue
            for i, f0 in enumerate(f0s):
                bank[lane, i] = design_loss(frequency, lane_rates, f0)
            lane_cache[key] = lane
        return (bank,)
    cache_key = f"{serialized}|paired={paired}|min_t60={min_t60}"
    return cached_arrays("loss_bank_v2", cache_key, _build)[0]


def _allpass_phase(a, w):
    return np.angle((a + np.exp(-1j * w)) / (1.0 + a * np.exp(-1j * w)))


def dispersion_stages(strings, sr: int = 48000, *, min_t60: float | None = None):
    """Fit or load three equal allpass stages per lane that stretch partials like a stiff string."""
    keys = ("open_midi", "inharmonicity", "dispersion", "dispersion_stages", "decay_hz", "decay_t60", "polarization_rate")
    payload = {k: strings[k] for k in keys if k in strings}
    return _dispersion_stages(json.dumps(payload, sort_keys=True), sr, min_t60)


@lru_cache(maxsize=16)
def _dispersion_stages(serialized: str, sr: int, min_t60: float | None):
    def _build():
        from soundbench.scripts.models.banjo import _rich_coefficients

        s = json.loads(serialized)
        if "dispersion_stages" in s:
            st = np.array(s["dispersion_stages"], dtype=float)
            return (np.vstack((st, st)),)
        count = len(s["open_midi"])
        bank = loss_bank(s, paired=True, min_t60=min_t60)
        stages = np.zeros((2 * count, 3))
        w = np.linspace(1e-4, 2 * np.pi * 4500 / sr, 20000)
        for string, (pitch, B) in enumerate(zip(s["open_midi"], s["inharmonicity"])):
            if B <= 0:
                continue
            f0 = 440.0 * 2.0 ** ((pitch - 69.0) / 12.0)
            n = np.arange(1, int(4000 / f0) + 1)
            target = 1200.0 * np.log2(np.sqrt(1.0 + B * n * n) / np.sqrt(1.0 + B))

            def error(a):
                integer, thiran, h = _rich_coefficients(float(pitch), sr, s["dispersion"][string], bank, string, np.full(3, a))
                phase = -w * integer + _allpass_phase(thiran, w) + _allpass_phase(s["dispersion"][string], w) + 3 * _allpass_phase(a, w)
                phase += np.angle(np.polyval(h[::-1], np.exp(-1j * w)))
                cents = 1200.0 * np.log2(np.interp(2 * np.pi * n, np.unwrap(-phase), w) * sr / (2 * np.pi) / (n * f0))
                return np.sum((cents - target) ** 2 / n ** 2)

            a = minimize_scalar(error, bounds=(-0.9, 0.0), method="bounded", options=dict(xatol=1e-3)).x
            stages[string] = stages[string + count] = a
        return (stages,)
    cache_key = f"{serialized}|sr={sr}|min_t60={min_t60}"
    return cached_arrays("dispersion_stages_v2", cache_key, _build)[0]
