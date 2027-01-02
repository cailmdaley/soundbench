"""Permanent cross-instrument correctness contracts and bug regression tests.

Covers all registered runnable physical models for:
  - exact seed determinism and finite, non-clipping output
  - bounded DC offset and silent release tails
  - tuning across the instrument's compass
  - release/retrigger click freedom and anti-aliasing on nonlinear stages
"""
from __future__ import annotations

import copy
import importlib
import io
import json
import math
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import mido
import numpy as np
import pytest
from scipy import signal
import soundfile as sf

import soundbench
from soundbench import Note
from soundbench.scripts.model_dispatch import RENDERERS
from soundbench.scripts.models import (
    banjo,
    bass,
    chamber_winds,
    drum_machine,
    electric_bass,
    electric_piano,
    hand_percussion,
    mallorca_winds,
    organ,
    piano,
    pipe_organ,
)
from soundbench.scripts.paths import preset_path, read_preset

SR = 48000
_MOD_CACHE: dict[str, object] = {}


def _settings_key(model: str) -> str:
    return "tr808_model" if model == "tr808-bass" else model.replace("-", "_") + "_model"


def _render_inproc(model: str, notes=None, *, preset=None, midi=None, settings=None, controls=()):
    """Run the exact renderer manifest pipeline in-process for fast contract checks."""
    performance = soundbench.notes_to_midi(notes, controls) if midi is None else midi
    indices = [i for i, tr in enumerate(performance.tracks) if any(m.type == "note_on" and m.velocity for m in tr)]
    st = copy.deepcopy(settings or {})
    st["instruments"] = {str(n + 1): {"model": model} for n in range(len(indices))}
    if preset is not None:
        st.setdefault(_settings_key(model), {})["preset"] = str(preset)
    stem = RENDERERS[model][0].stem
    if stem not in _MOD_CACHE:
        _MOD_CACHE[stem] = importlib.import_module("soundbench.scripts." + stem)
    mod = _MOD_CACHE[stem]
    with tempfile.TemporaryDirectory(prefix="sb-contract-") as d:
        root = Path(d)
        midi_path = root / "notes.mid"
        performance.save(midi_path)
        jobs = [{"index": i, "output": str(root / f"part-{i}.wav")} for i in indices]
        manifest = root / f"render.{model}.json"
        manifest.write_text(json.dumps({
            "model": model, "instrument": model,
            "performed_midi": str(midi_path), "score_midi": str(midi_path),
            "settings": st, "jobs": jobs, "workers": 1,
        }))
        old_argv = sys.argv
        sys.argv = [stem, str(manifest)]
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                if model in ("flabiol", "xeremia"):
                    from soundbench.scripts import render_winds
                    render_winds.main(model)
                else:
                    mod.main()
        finally:
            sys.argv = old_argv
        stems = [sf.read(job["output"], dtype="float64", always_2d=True)[0] for job in jobs]
        frames = max(len(a) for a in stems)
        channels = max(a.shape[1] for a in stems)
        out = np.zeros((frames, channels), dtype=np.float64)
        for a in stems:
            out[:len(a)] += a
        return out


def _midi_hz(pitch: float) -> float:
    return 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))


def _measure_cents(seg: np.ndarray, expected_hz: float, sr: int = SR) -> float:
    """Measure pitch error in cents via parabolic-interpolated FFT peak (fundamental or lowest strong harmonic)."""
    x = np.asarray(seg, dtype=np.float64)
    x = x - np.mean(x)
    win = signal.windows.blackmanharris(len(x))
    nfft = max(1 << 17, 1 << int(math.ceil(math.log2(len(x) * 4))))
    spec = np.abs(np.fft.rfft(x * win, n=nfft))
    mag = 20.0 * np.log10(np.maximum(spec, 1e-15))
    df = sr / nfft
    top_db = float(np.max(mag[max(1, int(20 / df)):int(min(14000, sr * 0.48) / df)]))

    def peak_near(f_c: float):
        lo = max(1, int(f_c * 0.92 / df))
        hi = min(len(spec) - 2, int(f_c * 1.08 / df))
        idx = lo + int(np.argmax(mag[lo:hi + 1]))
        y0, y1, y2 = mag[idx - 1], mag[idx], mag[idx + 1]
        denom = y0 - 2.0 * y1 + y2
        delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom)) if denom < -1e-12 else 0.0
        return (idx + delta) * df, float(mag[idx])

    f1, db1 = peak_near(expected_hz)
    if db1 >= top_db - 28.0:
        return 1200.0 * math.log2(f1 / expected_hz)
    for k in (2, 3, 4, 5, 6):
        if expected_hz * k < sr * 0.45:
            fk, dbk = peak_near(expected_hz * k)
            if dbk >= top_db - 25.0:
                return 1200.0 * math.log2((fk / k) / expected_hz)
    return 1200.0 * math.log2(f1 / expected_hz)


def _release_d2_ratio(audio: np.ndarray, t_off: float, sr: int = SR) -> float:
    """Ratio of peak 2nd-difference at release to steady-state 99.5th percentile."""
    arr = np.atleast_2d(audio.T) if audio.ndim == 2 else audio[None, :]
    off_i = int(round(t_off * sr))
    pre = slice(max(0, off_i - int(0.060 * sr)), max(1, off_i - int(0.005 * sr)))
    rel = slice(max(0, off_i - int(0.002 * sr)), min(arr.shape[1], off_i + int(0.015 * sr)))
    worst = 0.0
    for x in arr:
        d2 = np.abs(np.diff(x, n=2, prepend=(0.0, 0.0)))
        scale = max(float(np.percentile(d2[pre], 99.5)), float(np.sqrt(np.mean(d2[pre] ** 2))) * 3.0, 1e-7)
        worst = max(worst, float(np.max(d2[rel])) / scale)
    return worst


def _release_hp_jump_db(audio: np.ndarray, t_off: float, sr: int = SR) -> float:
    """Jump in >6 kHz RMS (dB) across note release."""
    x = audio.mean(axis=1) if audio.ndim == 2 else audio
    sos = signal.butter(4, 6000.0, btype="highpass", fs=sr, output="sos")
    hp = signal.sosfilt(sos, x)
    off_i = int(round(t_off * sr))
    pre_rms = float(np.sqrt(np.mean(hp[off_i - int(0.060 * sr):off_i - int(0.005 * sr)] ** 2)))
    rel_rms = float(np.sqrt(np.mean(hp[off_i - int(0.002 * sr):off_i + int(0.008 * sr)] ** 2)))
    return 20.0 * math.log10(max(rel_rms, 1e-12) / max(pre_rms, 1e-12))


# ---------------------------------------------------------------------------
# 1. Targeted regression checks (aliasing, release/retrigger clicks, DC, edge cases)
# ---------------------------------------------------------------------------

def test_organ_preamp_4x_oversampling_suppresses_aliasing():
    cfg = organ.load_config(preset_path("organ", "default"))
    cfg["leslie"]["enabled"] = False
    cfg["contacts"]["click_gain"] = 0.0
    # 2' + 1' drawbars on C6 + C7 fold onto wheel 108 (4186 Hz) in phase, driving the real drive=5.0 preamp.
    cfg["drawbars"]["registration"] = "000008008"
    cfg["drawbars"]["closed_leakage"] = 0.0
    cfg["tonewheels"]["leakage"] = 0.0
    cfg["tonewheels"]["wobble"] = 0.0
    cfg["tonewheels"]["shaft_wobble"] = 0.0
    notes = [
        {"pitch": 84, "velocity": 90, "time": 0.05, "off": 0.85},
        {"pitch": 96, "velocity": 90, "time": 0.05, "off": 0.85},
    ]
    y = organ.render(notes, 1.2, cfg)[:, 0]
    seg = y[int(0.20 * SR):int(0.75 * SR)]
    win = signal.windows.blackmanharris(len(seg))
    nfft = 1 << 17
    spec = np.abs(np.fft.rfft(seg * win, n=nfft))
    mag = 20.0 * np.log10(np.maximum(spec, 1e-15))
    df = SR / nfft
    f0 = organ.wheel_frequency(108)  # ~4186 Hz
    # 7*f0 = 29302 -> folds to 18698 Hz; 9*f0 = 37674 -> folds to 10326 Hz; 11*f0 = 46046 -> folds to 1954 Hz
    f1_db = float(np.max(mag[int((f0 - 40) / df):int((f0 + 40) / df)]))
    alias_peaks = []
    for k in (7, 9, 11):
        f_fold = abs(k * f0 - round(k * f0 / SR) * SR)
        pk = float(np.max(mag[int((f_fold - 40) / df):int((f_fold + 40) / df)]))
        alias_peaks.append(pk - f1_db)
    assert max(alias_peaks) < -65.0, f"Audible organ preamp aliasing: {alias_peaks}"


def test_organ_tonewheel_release_and_contact_click_are_smooth():
    cfg = organ.load_config(preset_path("organ", "jazz"))
    cfg["leslie"]["enabled"] = False
    # Pure release envelope smoothness (without contact noise)
    cfg_noclick = copy.deepcopy(cfg)
    cfg_noclick["contacts"]["click_gain"] = 0.0
    y_nc = organ.render([{"pitch": 36, "velocity": 90, "time": 0.05, "off": 0.85}], 1.4, cfg_noclick)
    assert _release_d2_ratio(y_nc, 0.85) < 8.0
    # With contact click enabled, onset of the release click must not inject a single-sample jump
    y_cl = organ.render([{"pitch": 36, "velocity": 90, "time": 0.05, "off": 0.85}], 1.4, cfg)
    off_i = round(0.85 * SR)
    step = float(np.max(np.abs(np.diff(y_cl[off_i - 4:off_i + 8], axis=0))))
    pre_slope = float(np.max(np.abs(np.diff(y_cl[off_i - 2000:off_i - 200], axis=0))))
    assert step < max(pre_slope * 2.5, 5e-4)


def test_electric_piano_release_has_no_differentiated_click():
    cfg = electric_piano.load_config(preset_path("electric-piano", "default"))
    y = electric_piano.render([{"pitch": 29, "velocity": 90, "time": 0.05, "off": 0.95}], 1.6, cfg)
    ratio = _release_d2_ratio(y, 0.95)
    assert ratio < 4.5, f"Electric piano release click too high: {ratio:.1f}x"


def test_piano_damper_release_has_no_1ms_staircase_click():
    cfg = piano.load_config(preset_path("piano", "default"))
    y = piano.render([{"pitch": 21, "velocity": 75, "time": 0.05, "off": 0.95}], 1.8, cfg)
    ratio = _release_d2_ratio(y, 0.95)
    assert ratio < 4.0, f"Piano damper release staircase click too high: {ratio:.1f}x"


def test_electric_bass_and_banjo_waveguide_releases_do_not_click():
    eb_cfg = electric_bass.load_config(preset_path("electric-bass", "waveguide"))
    eb_y = electric_bass.render(electric_bass.note(0.05, 0.65, 38, 90, 2, 0), 1.4, config=eb_cfg)[0]
    assert _release_d2_ratio(eb_y, 0.65) < 4.0
    assert _release_hp_jump_db(eb_y, 0.65) < 8.0

    bj_cfg = banjo.load_config(preset_path("banjo", "steel"))
    ev = [
        [round(0.05 * SR), 0, 1, 0, 59, 90, 0, 1, 0, 0, 0],
        [round(0.65 * SR), 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    ]
    bj_y = banjo.render(ev, 1.4, config=bj_cfg)[0]
    assert _release_d2_ratio(bj_y, 0.65) < 4.0


def test_flute_has_negligible_steady_state_dc_offset():
    cfg = chamber_winds.load_config("flute")
    y = chamber_winds.render([{"time": 0.05, "off": 1.05, "pitch": 60, "velocity": 72}], 1.6, cfg, "flute")
    seg = y[int(0.25 * SR):int(0.95 * SR)]
    dc_ratio = abs(float(np.mean(seg))) / float(np.sqrt(np.mean(seg ** 2)))
    assert dc_ratio < 0.005, f"Flute steady-state DC ratio {dc_ratio:.4f}"


def test_drum_machine_dc_offset_and_oversampled_vca():
    cfg = drum_machine.load_config("tr808")
    y_bd = drum_machine.render([{"time": 0.05, "off": 0.25, "pitch": 36, "velocity": 110}], 3.5, "tr808", cfg)
    assert abs(float(np.mean(y_bd))) < 5e-5
    y_bass = drum_machine.render([{"time": 0.05, "off": 1.05, "pitch": 25, "velocity": 96}], 4.2, "tr808", cfg, bass=True)
    assert abs(float(np.mean(y_bass))) < 5e-5
    seg = y_bass[int(0.25 * SR):int(0.95 * SR), 0]
    w = np.hanning(len(seg))
    dc_hann = abs(float(np.sum(w * seg) / np.sum(w)))
    assert dc_hann / float(np.sqrt(np.mean(seg ** 2))) < 0.005

    # High-frequency tone through transistor VCA must not produce loud Nyquist foldback
    t = np.arange(SR // 2) / SR
    x = np.sin(2.0 * np.pi * 10000.0 * t)
    env = np.sin(np.pi * np.arange(len(t)) / len(t)) ** 2
    out = drum_machine.vca(x, env, drive=1.5, bias=0.3)
    win = signal.windows.blackmanharris(len(out))
    spec = np.abs(np.fft.rfft(out * win, n=1 << 16))
    mag = 20.0 * np.log10(np.maximum(spec, 1e-15))
    df = SR / (1 << 16)
    f1_db = float(np.max(mag[int(9900 / df):int(10100 / df)]))
    # 3*10kHz = 30kHz -> folds to 18kHz; 2*10kHz = 20kHz (in-band); 4*10kHz = 40kHz -> folds to 8kHz
    fold_18k = float(np.max(mag[int(17900 / df):int(18100 / df)])) - f1_db
    fold_8k = float(np.max(mag[int(7900 / df):int(8100 / df)])) - f1_db
    assert max(fold_18k, fold_8k) < -70.0, f"808 VCA aliasing foldback: 18k={fold_18k:.1f}dB, 8k={fold_8k:.1f}dB"


def test_bass_same_string_retrigger_avoids_single_sample_step():
    cfg = bass.load_config()
    note2 = bass.note(0.30, 0.55, 43, 95, 1, 1)
    y_retrig = bass.render(bass.note(0.05, 0.30, 43, 95, 1, 0) + note2, 1.2, config=cfg)[0]
    y_single = bass.render(note2, 1.2, config=cfg)[0]
    # Subtracting the isolated second pluck removes its attack noise and leaves the cut of note 1.
    diff = y_retrig - y_single
    k = round(0.30 * SR)
    step = float(np.max(np.abs(np.diff(diff[k - 4:k + 6]))))
    peak = float(np.max(np.abs(y_retrig)))
    assert step / peak < 0.01, f"Bass retrigger step too sharp: {step / peak:.4f}"


def test_guiro_long_scrape_never_overruns_buffer():
    cfg = hand_percussion.load_config("hand-percussion")
    k = cfg["keys"]["73"]
    m = cfg["strokes"][k["stroke"]]
    for seed in range(10):
        y = hand_percussion.scrape(m, k, 0.8, 50.0, np.random.default_rng(seed))
        assert np.all(np.isfinite(y))
        assert float(np.max(np.abs(y))) > 1e-4


def test_flabiol_low_cc2_still_speaks_with_speak_s():
    cfg = mallorca_winds.load_config("flabiol", preset_path("flabiol", "recorder"))
    assert cfg["speak_s"] > 0
    cfg["breath_noise"] = 0.0
    cfg["chiff_noise"] = 0.0
    y = mallorca_winds.render(
        [{"time": 0.05, "off": 0.65, "pitch": 84, "velocity": 90}],
        1.0,
        cfg,
        "flabiol",
        controls=[{"time": 0.0, "control": 2, "value": 36}],
    )
    assert float(np.max(np.abs(y))) > 1e-3


def test_flute_negative_pitchwheel_and_mallorca_cc11_startup():
    cfg_f = chamber_winds.load_config("flute")
    y_f = chamber_winds.render(
        [{"time": 0.05, "off": 0.85, "pitch": 72, "velocity": 80}],
        1.4,
        cfg_f,
        "flute",
        bends=[{"time": 0.0, "cents": -200.0}],
    )
    assert np.all(np.isfinite(y_f))
    assert float(np.sqrt(np.mean(y_f[int(0.25 * SR):int(0.75 * SR)] ** 2))) > 1e-3

    cfg_w = mallorca_winds.load_config("flabiol")
    y_base = mallorca_winds.render([{"time": 0.0, "off": 0.3, "pitch": 84, "velocity": 90}], 0.6, cfg_w, "flabiol")
    y_cc11 = mallorca_winds.render(
        [{"time": 0.0, "off": 0.3, "pitch": 84, "velocity": 90}],
        0.6,
        cfg_w,
        "flabiol",
        controls=[{"time": 0.0, "control": 11, "value": 127}],
    )
    np.testing.assert_allclose(y_cc11, y_base, atol=1e-12)


def test_pipe_organ_high_frequency_spectrum_guard():
    cfg = pipe_organ.load_config()
    rng = np.random.default_rng(0)
    for fam_name in ("principal", "stopped8"):
        h, a = pipe_organ.spectrum(23000.0, cfg["family"][fam_name], rng)
        assert len(h) == 0 and len(a) == 0
        y = pipe_organ.pipe(23000.0, 2400, 4800, cfg["family"][fam_name], cfg, rng, rng)
        assert np.all(np.isfinite(y))


# ---------------------------------------------------------------------------
# 2. Universal 43-instrument health, determinism, tail, and tuning contracts
# ---------------------------------------------------------------------------

INSTRUMENT_PROBES = [
    # (model, kind, probe_pitch, compass_sample, controls, just_table)
    ("accordion", "pitched", 60, (36, 60, 84), (), False),
    ("banjo", "pitched", 62, (50, 67, 84), (), False),
    ("fiddle", "pitched", 69, (55, 69, 93), [(0.0, 1, 0)], False),
    ("viola", "pitched", 62, (48, 62, 86), [(0.0, 1, 0)], False),
    ("cello", "pitched", 50, (36, 50, 74), [(0.0, 1, 0)], False),
    ("rababa", "pitched", 62, (55, 62, 79), [(0.0, 1, 0)], False),
    ("flabiol", "pitched", 84, (74, 84, 98), (), True),
    ("xeremia", "pitched", 60, (59, 64, 72), [(0.0, 20, 0), (0.0, 22, 0), (0.0, 23, 0)], True),
    ("trumpet", "pitched", 70, (52, 70, 84), (), False),
    ("french-horn", "pitched", 60, (41, 60, 77), (), False),
    ("trombone", "pitched", 53, (40, 53, 70), (), False),
    ("clarinet", "pitched", 60, (50, 68, 84), (), False),
    ("flute", "pitched", 72, (60, 74, 96), (), False),
    ("nay", "pitched", 62, (55, 62, 81), [(0.0, 1, 0)], False),
    ("mizmar", "pitched", 62, (55, 62, 79), [(0.0, 1, 0)], False),
    ("skinpipe", "pitched", 62, (57, 62, 71), [(0.0, 22, 0), (0.0, 23, 0)], True),
    ("guitar", "pitched", 60, (40, 60, 84), (), False),
    ("electric-guitar", "pitched", 62, (40, 62, 86), (), False),
    ("mandolin", "pitched", 67, (55, 67, 96), (), False),
    ("dobro", "pitched", 62, (43, 62, 86), (), False),
    ("kisir", "pitched", 55, (50, 59, 74), (), False),
    ("oud", "pitched", 55, (36, 55, 74), (), False),
    ("qanun", "pitched", 60, (48, 60, 84), (), False),
    ("electric-bass", "pitched", 43, (28, 43, 67), (), False),
    ("piano", "pitched", 60, (24, 60, 108), (), False),
    ("organ", "pitched", 60, (36, 60, 96), (), False),
    ("pipe-organ", "pitched", 60, (36, 60, 96), (), False),
    ("electric-piano", "pitched", 55, (28, 55, 100), (), False),
    ("bass", "pitched", 43, (28, 43, 67), (), False),
    ("tr808-bass", "pitched", 36, (24, 36, 60), (), False),
    ("glockenspiel", "pitched", 84, (72, 84, 112), (), False),
    ("celesta", "pitched", 72, (60, 72, 108), (), False),
    ("tambori", "perc", 36, (), (), False),
    ("castanyoles", "perc", 60, (), (), False),
    ("ximbomba", "perc", 48, (), (), False),
    ("drums", "perc", 36, (), (), False),
    ("tr808", "perc", 36, (), (), False),
    ("tr909", "perc", 36, (), (), False),
    ("linn", "perc", 36, (), (), False),
    ("tambourine", "perc", 60, (), (), False),
    ("shaker", "perc", 60, (), (), False),
    ("handclaps", "perc", 60, (), (), False),
    ("hand-percussion", "perc", 60, (), (), False),
]


def test_contract_table_covers_all_registered_models():
    covered = {row[0] for row in INSTRUMENT_PROBES}
    expected = set(RENDERERS) - {"chimera"}
    assert expected <= covered, f"Models missing from contract table: {sorted(expected - covered)}"


@pytest.mark.parametrize(
    "model,kind,probe,compass,controls,just_table",
    INSTRUMENT_PROBES,
    ids=[row[0] for row in INSTRUMENT_PROBES],
)
def test_instrument_health_determinism_tail_and_tuning(model, kind, probe, compass, controls, just_table):
    dur = 0.55 if kind == "pitched" else 0.15
    if model == "ximbomba":
        dur = 0.5
    notes = [Note(probe, 0.05, dur, 90)]
    a = _render_inproc(model, notes, controls=controls)
    b = _render_inproc(model, notes, controls=controls)
    # 1. Exact determinism, finiteness, headroom, audibility, silent tail
    np.testing.assert_array_equal(a, b)
    assert np.all(np.isfinite(a))
    peak = float(np.max(np.abs(a)))
    assert 1e-4 < peak < 1.0, f"{model}: peak={peak}"
    tail_rms = float(np.sqrt(np.mean(a[-int(0.05 * SR):] ** 2)))
    assert tail_rms < 1e-3, f"{model}: tail_rms={tail_rms}"
    assert float(np.max(np.abs(np.mean(a, axis=0)))) < 0.005, f"{model}: full-render DC offset"

    # 2. Compass intonation check for pitched instruments (low, mid, high within +-15c)
    if kind == "pitched":
        just = read_preset(preset_path(model)).get("tuning_cents") if just_table else None
        for p in compass:
            n_dur = 0.85 if model in ("trumpet", "french-horn", "trombone", "clarinet", "flute", "nay", "mizmar", "flabiol", "xeremia", "skinpipe", "tr808-bass") else 0.6
            vel = 72 if model in ("trumpet", "french-horn", "trombone", "clarinet", "flute") else 80
            audio = _render_inproc(model, [Note(p, 0.05, n_dur, vel)], controls=controls)
            assert np.all(np.isfinite(audio))
            assert float(np.max(np.abs(audio))) < 1.0
            mono = audio.mean(axis=1)
            t0 = 0.28 if n_dur > 0.7 else 0.08
            t1 = 0.80 if n_dur > 0.7 else 0.45
            seg = mono[int(t0 * SR):min(len(mono), int(t1 * SR))]
            if float(np.sqrt(np.mean(seg ** 2))) < 0.05 * float(np.max(np.abs(mono))):
                seg = mono[int(0.075 * SR):min(len(mono), int(0.28 * SR))]
            target = _midi_hz(p) * (2.0 ** (just[p % 12] / 1200.0) if just else 1.0)
            cents = _measure_cents(seg, target)
            assert abs(cents) < 15.0, f"{model} MIDI {p}: {cents:+.1f}c"
