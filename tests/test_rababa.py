"""Tests for the Egyptian/Nubian rababa model, Cairo fiddle/kamanja preset, maqam tuning, and API."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import wave

import mido
import numpy as np
import pytest
from scipy.signal import lfilter

from soundbench import Note, render as api_render
from soundbench.api import RENDERERS, presets
from soundbench.scripts.fiddle_check import estimate_pitch
from soundbench.scripts.instrumentation import MODELS, resolve_instruments
from soundbench.scripts.model_dispatch import render_model_stems
from soundbench.scripts.models import fiddle, rababa
from soundbench.scripts.models.rababa import (
    _modal_bank,
    assign_string,
    body_filter,
    load_config,
    render,
    skin_membrane_modes,
)
from soundbench.scripts.paths import preset_path
from soundbench.scripts.render_fiddle import schedule as fiddle_schedule
from soundbench.scripts.render_rababa import schedule as rababa_schedule

SR = 48000


def _rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(y, dtype=np.float64) ** 2)))


def _hann_dc_ratio(y: np.ndarray) -> float:
    w = np.hanning(len(y))
    dc = abs(float(np.sum(w * y) / np.sum(w)))
    return dc / max(_rms(y), 1e-12)


def _cents_error(y: np.ndarray, expected_midi: float) -> float:
    target = 440.0 * 2.0 ** ((expected_midi - 69.0) / 12.0)
    return float(1200.0 * math.log2(estimate_pitch(y, target) / target))


def _make_midi(events: list[tuple[int, mido.Message | mido.MetaMessage]], name: str = "rababa") -> mido.MidiFile:
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack([
        mido.MetaMessage("track_name", name=name, time=0),
        mido.MetaMessage("set_tempo", tempo=500_000, time=0),
    ])
    last = 0
    for tick, msg in events:
        track.append(msg.copy(time=max(0, tick - last)))
        last = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    midi.tracks.append(track)
    return midi


# ---------------------------------------------------------------------------
# Presets, tunings, and skin-resonator bowed physics
# ---------------------------------------------------------------------------

def test_presets_and_regional_tunings():
    assert presets("rababa")[0] == "default"
    assert "kamanja" in presets("fiddle")

    cfg = load_config()
    assert cfg["strings"]["open_midi"] == [62, 55]
    assert load_config(tuning="D3A3")["strings"]["open_midi"] == [57, 50]
    assert load_config(tuning="A3D4")["strings"]["open_midi"] == [62, 57]
    assert load_config(tuning="D4G4")["strings"]["open_midi"] == [67, 62]
    assert load_config(tuning="D4A4")["strings"]["open_midi"] == [69, 62]
    assert load_config(tuning="C4G3")["strings"]["open_midi"] == [60, 55]
    assert load_config(tuning=[64, 57])["strings"]["open_midi"] == [64, 57]
    assert assign_string(55, cfg) == 1
    assert assign_string(62, cfg) == 0

    kam = fiddle.load_config(preset_path("fiddle", "kamanja"))
    assert kam["strings"]["open_midi"] == [74, 67, 62, 55]
    assert fiddle.load_config(preset_path("fiddle", "kamanja"), tuning="GDAE")["strings"]["open_midi"] == [76, 69, 62, 55]

    with pytest.raises(ValueError):
        load_config(tuning="unknown-tuning")


def test_skin_membrane_modes_and_modal_bank_exactness():
    cfg = load_config()
    mem = cfg["body"]["membrane"]
    freqs, t60s, amps = skin_membrane_modes(mem)
    assert len(freqs) >= 12
    assert np.all(np.diff(freqs) >= 0.0)
    assert freqs[0] == pytest.approx(mem["fundamental_hz"], rel=1e-4)
    assert np.all(t60s >= 0.004)
    assert t60s[-1] < t60s[0]
    assert np.all(amps > 0.0)

    # Zero gain disables membrane modes cleanly.
    zf, zt, za = skin_membrane_modes(dict(mem, gain=0.0))
    assert len(zf) == len(zt) == len(za) == 0

    # Fast Numba _modal_bank matches reference scipy.signal.lfilter to machine precision.
    rng = np.random.default_rng(42)
    sig = rng.standard_normal((2, 2048))
    b0 = np.array([0.04, -0.025, 0.015], dtype=np.float64)
    r = np.array([0.992, 0.985, 0.97], dtype=np.float64)
    ang = np.array([0.08, 0.21, 0.45], dtype=np.float64)
    a1 = -2.0 * r * np.cos(ang)
    a2 = r * r
    ref = sig.copy()
    for m in range(len(b0)):
        ref += lfilter([b0[m]], [1.0, a1[m], a2[m]], sig, axis=-1)
    got, _ = _modal_bank(sig, b0, a1, a2, np.zeros((2, len(b0), 2), dtype=np.float64))
    np.testing.assert_allclose(got, ref, atol=1e-13)


def test_skin_membrane_ribbon_and_rosin_noise_physics():
    cfg = load_config()
    imp = np.zeros((1, 4096), dtype=np.float64)
    imp[0, 0] = 1.0
    ir_with = body_filter(imp, cfg)[0]
    cfg_no_mem = copy.deepcopy(cfg)
    cfg_no_mem["body"]["membrane"]["gain"] = 0.0
    ir_without = body_filter(imp, cfg_no_mem)[0]
    assert np.linalg.norm(ir_with - ir_without) / max(np.linalg.norm(ir_with), 1e-12) > 0.05

    # Bow-ribbon smoother reduces high-frequency energy above 3 kHz.
    row = [dict(time=0.0, off=0.7, pitch=67.0, velocity=92, vibrato=0.0)]
    c_raw_rib = copy.deepcopy(cfg)
    c_raw_rib["bow"]["ribbon_hz"] = 0.0
    c_raw_rib["bow"]["rosin_noise_gain"] = 0.0
    c_dark_rib = copy.deepcopy(c_raw_rib)
    c_dark_rib["bow"]["ribbon_hz"] = 1400.0
    y_raw = render(row, 0.9, config=c_raw_rib, channels=1)[0, 12000:30000]
    y_dark = render(row, 0.9, config=c_dark_rib, channels=1)[0, 12000:30000]
    f = np.fft.rfftfreq(len(y_raw), 1.0 / SR)
    p_raw = np.abs(np.fft.rfft(y_raw * np.hanning(len(y_raw)))) ** 2
    p_dark = np.abs(np.fft.rfft(y_dark * np.hanning(len(y_dark)))) ** 2
    hf_raw = p_raw[f > 3000.0].sum() / max(p_raw.sum(), 1e-30)
    hf_dark = p_dark[f > 3000.0].sum() / max(p_dark.sum(), 1e-30)
    assert hf_dark < hf_raw

    # Rosin friction bed adds audible HF texture cleanly without clipping.
    c_clean = copy.deepcopy(cfg)
    c_clean["bow"]["rosin_noise_gain"] = 0.0
    c_rosin = copy.deepcopy(cfg)
    c_rosin["bow"]["rosin_noise_gain"] = 0.08
    y_clean = render(row, 0.9, config=c_clean, channels=1)[0]
    y_rosin = render(row, 0.9, config=c_rosin, channels=1)[0]
    assert np.isfinite(y_rosin).all() and float(np.max(np.abs(y_rosin))) < 0.98
    assert not np.array_equal(y_clean, y_rosin)


def test_sympathetic_coupling_and_stribeck_regimes():
    cfg = load_config()
    row = [dict(time=0.0, off=0.9, pitch=67.0, velocity=90, string=1)]
    _, d = render(row, 1.1, config=cfg, diagnostics=True)
    assert _rms(d["bridge"][1, 10000:30000]) > 1e-7

    c_uncoupled = copy.deepcopy(cfg)
    c_uncoupled["strings"]["coupling"] = 0.0
    _, d_unc = render(row, 1.1, config=c_uncoupled, diagnostics=True)
    assert float(np.max(np.abs(d_unc["bridge"][1]))) == 0.0

    stick_ratios = []
    for force in (0.004, 0.11, 0.80):
        _, diag = render([dict(time=0.0, off=0.8, pitch=67.0, velocity=90, force=force)], 1.0, config=cfg, diagnostics=True)
        stick_ratios.append(float(np.mean(diag["stick"][0, 12000:30000])))
    assert max(stick_ratios) - min(stick_ratios) > 0.1


# ---------------------------------------------------------------------------
# Full-compass tuning, velocity continuity, and Hann-windowed zero-DC
# ---------------------------------------------------------------------------

def test_rababa_compass_tuning_and_zero_dc():
    cfg = load_config()
    for pitch in (55, 58, 62, 65, 69, 74, 79, 84):
        y = render([dict(time=0.0, off=0.9, pitch=pitch, velocity=90, vibrato=0.0)], 1.2, config=cfg, channels=1)[0]
        assert np.isfinite(y).all() and float(np.max(np.abs(y))) < 0.98
        steady = y[14400:38400]
        assert _rms(steady) > 1e-4
        assert abs(_cents_error(steady, pitch)) < 10.0, f"rababa MIDI {pitch}"
        assert _hann_dc_ratio(steady) < 1e-3, f"rababa DC MIDI {pitch}"


def test_kamanja_compass_tuning_and_zero_dc():
    kam = fiddle.load_config(preset_path("fiddle", "kamanja"))
    for pitch in (55, 60, 62, 67, 69, 74, 79, 86):
        y = fiddle.render([dict(time=0.0, off=0.9, pitch=pitch, velocity=90, vibrato=0.0)], 1.2, config=kam, channels=1)[0]
        assert np.isfinite(y).all() and float(np.max(np.abs(y))) < 0.98
        steady = y[14400:38400]
        assert _rms(steady) > 1e-4
        assert abs(_cents_error(steady, pitch)) < 10.0, f"kamanja MIDI {pitch}"
        assert _hann_dc_ratio(steady) < 1e-3, f"kamanja DC MIDI {pitch}"


def test_velocity_monotonicity_and_release_tail():
    cfg = load_config()
    levels = []
    for vel in (24, 52, 80, 106, 127):
        y = render([dict(time=0.0, off=0.8, pitch=67.0, velocity=vel)], 1.1, config=cfg, channels=1)[0]
        assert np.isfinite(y).all() and float(np.max(np.abs(y))) < 0.98
        levels.append(_rms(y[12000:30000]))
    assert np.all(np.diff(levels) > 0.0)
    jumps_db = np.abs(20.0 * np.log10(np.asarray(levels[1:]) / np.asarray(levels[:-1])))
    assert float(np.max(jumps_db)) < 10.0

    # Release tail decays cleanly; open string rings longer than stopped string after lift.
    y_open = render([dict(time=0.0, off=0.45, pitch=62.0, velocity=90, string=1)], 2.2, config=cfg, channels=1)[0]
    y_stop = render([dict(time=0.0, off=0.45, pitch=64.0, velocity=90, string=1)], 2.2, config=cfg, channels=1)[0]
    assert _rms(y_stop[-9600:]) < 0.005 * _rms(y_stop[10000:18000])
    assert _rms(y_open[28800:38400]) > 3.0 * _rms(y_stop[28800:38400])


# ---------------------------------------------------------------------------
# Microtonal maqam intonation, ±200c pitchwheel persistence & negative bends
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "model, preset_name",
    [("rababa", "default"), ("fiddle", "kamanja")],
)
def test_maqam_bayati_rast_hijaz_and_tuning_cents(model, preset_name):
    key = f"{model}_model"
    # Bayati on D: E4 (64) -> E-half-flat (63.5)
    audio_b, sr = api_render(
        model,
        [Note(64, 0.0, 0.9, 90)],
        preset=preset_name,
        controls=[(0.0, 1, 0)],
        settings={key: {"maqam": "bayati", "tonic": "D"}},
    )
    assert abs(_cents_error(audio_b[int(0.25 * sr):int(0.75 * sr), 0], 63.5)) < 10.0

    # Rast on C: B4 (71) -> B-half-flat (70.5), Bb4 (70) stays 70.0
    for midi_note, exp in ((71, 70.5), (70, 70.0)):
        audio_r, _ = api_render(
            model,
            [Note(midi_note, 0.0, 0.9, 90)],
            preset=preset_name,
            controls=[(0.0, 1, 0)],
            settings={key: {"maqam": "rast", "tonic": "C"}},
        )
        assert abs(_cents_error(audio_r[int(0.25 * sr):int(0.75 * sr), 0], exp)) < 10.0

    # Hijaz on D with nuance="traditional": Eb4 (+15c) & F#4 (-15c) narrow aug-2nd to 270c.
    audio_eb, _ = api_render(
        model,
        [Note(63, 0.0, 0.9, 90)],
        preset=preset_name,
        controls=[(0.0, 1, 0)],
        settings={key: {"maqam": "hijaz", "tonic": "D", "nuance": "traditional"}},
    )
    audio_fs, _ = api_render(
        model,
        [Note(66, 0.0, 0.9, 90)],
        preset=preset_name,
        controls=[(0.0, 1, 0)],
        settings={key: {"maqam": "hijaz", "tonic": "D", "nuance": "traditional"}},
    )
    f_eb = estimate_pitch(audio_eb[int(0.25 * sr):int(0.75 * sr), 0], 440.0 * 2 ** ((63.15 - 69.0) / 12.0))
    f_fs = estimate_pitch(audio_fs[int(0.25 * sr):int(0.75 * sr), 0], 440.0 * 2 ** ((65.85 - 69.0) / 12.0))
    aug2_cents = 1200.0 * math.log2(f_fs / f_eb)
    assert 255.0 < aug2_cents < 285.0

    # Explicit tuning_cents override.
    audio_tc, _ = api_render(
        model,
        [Note(67, 0.0, 0.9, 90)],
        preset=preset_name,
        controls=[(0.0, 1, 0)],
        settings={key: {"tuning_cents": {"G": -35.0}}},
    )
    assert abs(_cents_error(audio_tc[int(0.25 * sr):int(0.75 * sr), 0], 66.65)) < 10.0


@pytest.mark.parametrize(
    "model, preset_name",
    [("rababa", "default"), ("fiddle", "kamanja")],
)
def test_pitchwheel_200c_persistence_strict_end_and_negative_open_bend(model, preset_name):
    midi = _make_midi([
        (0, mido.Message("control_change", channel=0, control=1, value=0)),
        # Persistent -50c (-2048 at +/-200c) across two consecutive notes
        (0, mido.Message("pitchwheel", channel=0, pitch=-2048)),
        (0, mido.Message("note_on", channel=0, note=64, velocity=90)),
        (768, mido.Message("note_off", channel=0, note=64)),         # 0.8s
        (768, mido.Message("note_on", channel=0, note=64, velocity=90)),
        (1536, mido.Message("note_off", channel=0, note=64)),        # 1.6s
        # Reset at note_off (1.6s) applies to note 3, NOT note 2; mid-note bend to +50c at 2.1s
        (1536, mido.Message("pitchwheel", channel=0, pitch=0)),
        (1536, mido.Message("note_on", channel=0, note=65, velocity=90)),
        (2016, mido.Message("pitchwheel", channel=0, pitch=2048)),   # 2.1s
        (2688, mido.Message("note_off", channel=0, note=65)),        # 2.8s
        # Negative -50c and full -200c bends below lowest open string G3 (55)
        (2784, mido.Message("pitchwheel", channel=0, pitch=-2048)),  # 2.9s -> 54.5
        (2784, mido.Message("note_on", channel=0, note=55, velocity=90)),
        (3456, mido.Message("note_off", channel=0, note=55)),        # 3.6s
        (3552, mido.Message("pitchwheel", channel=0, pitch=-8192)),  # 3.7s -> 53.0
        (3552, mido.Message("note_on", channel=0, note=55, velocity=90)),
        (4320, mido.Message("note_off", channel=0, note=55)),        # 4.5s
    ], name=model)

    # Verify strict `< end_s` schedule contract directly: note 2 has no reset bend control.
    if model == "rababa":
        rows, _ = rababa_schedule(midi, {}, [0], load_config(), "rababa")
    else:
        rows, _ = fiddle_schedule(midi, {}, [0], fiddle.load_config(preset_path("fiddle", preset_name)), "fiddle")
    assert rows[0]["bend"] == pytest.approx(-0.5)
    assert rows[1]["bend"] == pytest.approx(-0.5)
    assert not any(ctrl == "bend" for _, ctrl, _ in rows[1]["controls"])
    assert any(ctrl == "bend" and abs(val - 0.5) < 1e-6 for _, ctrl, val in rows[2]["controls"])

    audio, sr = api_render(model, preset=preset_name, midi=midi)
    assert np.isfinite(audio).all() and float(np.max(np.abs(audio))) < 0.98

    # Note 1 & Note 2 both at E-half-flat (63.5)
    for t0, t1 in ((0.25, 0.65), (1.05, 1.45)):
        assert abs(_cents_error(audio[int(t0 * sr):int(t1 * sr), 0], 63.5)) < 12.0

    # Note 3 starts at F4 (65.0) and bends up to F4-half-sharp (65.5)
    assert abs(_cents_error(audio[int(1.75 * sr):int(2.02 * sr), 0], 65.0)) < 12.0
    assert abs(_cents_error(audio[int(2.30 * sr):int(2.70 * sr), 0], 65.5)) < 12.0

    # Lowest open string G3 bent -50c (54.5) and -200c (53.0)
    assert abs(_cents_error(audio[int(3.15 * sr):int(3.52 * sr), 0], 54.5)) < 12.0
    assert abs(_cents_error(audio[int(3.95 * sr):int(4.42 * sr), 0], 53.0)) < 15.0

    # LilyPond repeated quarter-tone notes emit (t, 0) reset followed by (t, -2048) bend
    # at the exact same tick; event order must be preserved so note 2 stays at -50c (63.5).
    midi_rep = _make_midi([
        (0, mido.Message("control_change", channel=0, control=1, value=0)),
        (0, mido.Message("pitchwheel", channel=0, pitch=-2048)),
        (0, mido.Message("note_on", channel=0, note=64, velocity=90)),
        (768, mido.Message("note_off", channel=0, note=64)),
        (768, mido.Message("pitchwheel", channel=0, pitch=0)),
        (768, mido.Message("pitchwheel", channel=0, pitch=-2048)),
        (768, mido.Message("note_on", channel=0, note=64, velocity=90)),
        (1536, mido.Message("note_off", channel=0, note=64)),
    ], name=model)
    audio_rep, _ = api_render(model, preset=preset_name, midi=midi_rep)
    assert abs(_cents_error(audio_rep[int(0.25 * sr):int(0.65 * sr), 0], 63.5)) < 12.0
    assert abs(_cents_error(audio_rep[int(1.05 * sr):int(1.45 * sr), 0], 63.5)) < 12.0


def test_rababa_combined_maqam_and_max_negative_bend_below_open():
    # Combined -50c tuning_cents + -200c pitchwheel on lowest open string (G3 -> 52.5) stays safe.
    midi = _make_midi([
        (0, mido.Message("control_change", channel=0, control=1, value=0)),
        (0, mido.Message("pitchwheel", channel=0, pitch=-8192)),
        (0, mido.Message("note_on", channel=0, note=55, velocity=90)),
        (768, mido.Message("note_off", channel=0, note=55)),
    ])
    audio, sr = api_render(
        "rababa",
        midi=midi,
        settings={"rababa_model": {"tuning_cents": {"G": -50.0}}},
    )
    assert np.isfinite(audio).all() and float(np.max(np.abs(audio))) < 0.98
    assert _rms(audio[int(0.25 * sr):int(0.70 * sr), 0]) > 1e-4


# ---------------------------------------------------------------------------
# Gestures, MIDI CCs, determinism, block invariance, validation & API dispatch
# ---------------------------------------------------------------------------

def test_portamento_slurs_slides_pizz_drone_and_ccs():
    cfg = load_config()
    # Portamento (CC65) glides smoothly between adjacent notes on string 1.
    rows_plain = [
        dict(time=0.0, off=0.45, pitch=62.0, velocity=90, string=1, vibrato=0.0),
        dict(time=0.45, off=0.95, pitch=65.0, velocity=90, string=1, slur=True, vibrato=0.0),
    ]
    rows_porta = [
        dict(time=0.0, off=0.45, pitch=62.0, velocity=90, string=1, vibrato=0.0),
        dict(time=0.45, off=0.95, pitch=65.0, velocity=90, string=1, slur=True, portamento=True, slide_seconds=0.14, vibrato=0.0),
    ]
    y_plain = render(rows_plain, 1.2, config=cfg, channels=1)[0]
    y_porta = render(rows_porta, 1.2, config=cfg, channels=1)[0]
    assert np.isfinite(y_porta).all() and not np.array_equal(y_plain, y_porta)

    # Pizzicato (CC28) rings at pitch and decays.
    y_pizz = render([dict(time=0.0, off=1.0, pitch=62.0, velocity=95, pizz=True)], 1.4, config=cfg, channels=1)[0]
    assert abs(_cents_error(y_pizz[2400:20000], 62.0)) < 12.0
    assert _rms(y_pizz[36000:46000]) < 0.5 * _rms(y_pizz[2400:12000])

    # Dynamics crescendo (CC11) raises level cleanly.
    midi_dyn = _make_midi([
        (0, mido.Message("control_change", channel=0, control=11, value=36)),
        (0, mido.Message("control_change", channel=0, control=65, value=127)),
        (0, mido.Message("note_on", channel=0, note=65, velocity=90)),
        (960, mido.Message("control_change", channel=0, control=11, value=127)),
        (1920, mido.Message("note_off", channel=0, note=65)),
    ])
    y_dyn, sr = api_render("rababa", midi=midi_dyn)
    assert _rms(y_dyn[int(1.35 * sr):int(1.85 * sr), 0]) > 1.5 * _rms(y_dyn[int(0.25 * sr):int(0.75 * sr), 0])

    # Open string + melody double stop stays finite and non-clipping.
    double = [
        dict(time=0.0, off=0.9, pitch=67.0, velocity=110, string=1, grit=0.7),
        dict(time=0.0, off=0.9, pitch=55.0, velocity=95, string=2, grit=0.5),
    ]
    y_dbl = render(double, 1.3, config=cfg, channels=1)[0]
    assert np.isfinite(y_dbl).all() and float(np.max(np.abs(y_dbl))) < 0.98

    # Open string ignores vibrato unless bent.
    base_open = [dict(time=0.0, off=0.8, pitch=62.0, velocity=90, string=1)]
    np.testing.assert_array_equal(
        render([dict(base_open[0], vibrato=20.0)], 1.0, config=cfg),
        render(base_open, 1.0, config=cfg),
    )


def test_determinism_owner_linearity_and_block_invariance():
    cfg = load_config()
    row = [dict(time=0.0, off=0.6, pitch=65.0, velocity=92, vibrato=14.0)]
    np.testing.assert_array_equal(render(row, 0.9, config=cfg), render(row, 0.9, config=cfg))
    other = copy.deepcopy(cfg)
    other["engine"]["seed"] += 1
    assert not np.array_equal(render(row, 0.9, config=other), render(row, 0.9, config=cfg))

    # Empty score is strictly silent; owner stems sum to mono render.
    assert float(np.max(np.abs(render([], 0.2, config=cfg)))) == 0.0
    rows_two = [
        dict(time=0.0, off=0.6, pitch=67.0, velocity=90, string=1, owner=0),
        dict(time=0.0, off=0.6, pitch=55.0, velocity=75, string=2, owner=1),
    ]
    stems = render(rows_two, 0.9, owners=2, config=cfg)
    mono = render([dict(r, owner=0) for r in rows_two], 0.9, owners=1, config=cfg)
    np.testing.assert_allclose(stems.sum(axis=0), mono[0], atol=1e-12)

    # Block-boundary invariance across bends, slurs, rosin bed, ribbon smoother, and skin body.
    rows_blk = [
        dict(time=0.0, off=0.35, pitch=64.0, bend=-0.5, velocity=92, string=1,
             controls=[(0.12, "bend", 0.25), (0.24, "bend", -0.5)]),
        dict(time=0.35, off=0.65, pitch=65.0, velocity=88, string=1, slur=True, portamento=True),
        dict(time=0.10, off=0.65, pitch=55.0, velocity=70, string=2),
    ]
    whole, d_whole = render(rows_blk, 0.85, config=cfg, diagnostics=True, block_seconds=2.0)
    for blk in (0.073, 19.0 / SR):
        split, d_split = render(rows_blk, 0.85, config=cfg, diagnostics=True, block_seconds=blk)
        np.testing.assert_allclose(split, whole, atol=1e-12)
        np.testing.assert_array_equal(d_split["stick"], d_whole["stick"])


def test_validation_performed_overlap_and_api_dispatch():
    cfg = load_config()
    base = dict(time=0.0, off=0.6, pitch=65.0, velocity=90)
    for bad in (
        dict(off=-1.0),
        dict(pitch=30.0),
        dict(velocity=128),
        dict(force=float("nan")),
        dict(position=0.7),
        dict(slide=-5.0),
        dict(string=3),
        dict(unknown_key=1),
    ):
        with pytest.raises(ValueError):
            render([dict(base, **bad)], 0.9, config=cfg)

    # Overlapping notes on same pinned string fail.
    with pytest.raises(ValueError):
        render([dict(base, string=1), dict(base, time=0.2, off=0.7, string=1)], 0.9, config=cfg)

    # Upward slide starting below open string fails.
    with pytest.raises(ValueError):
        render([dict(time=0.0, off=0.6, pitch=62.0, velocity=90, string=1, slide=-1.0)], 0.9, config=cfg)

    # Performed legato overlap trimming and unreleased-note rejection.
    midi = _make_midi([
        (0, mido.Message("control_change", channel=0, control=20, value=1)),
        (0, mido.Message("note_on", channel=0, note=62, velocity=90)),
        (476, mido.Message("note_on", channel=0, note=64, velocity=90)),
        (480, mido.Message("note_off", channel=0, note=62)),
        (960, mido.Message("note_off", channel=0, note=64)),
    ])
    rows, seconds = rababa_schedule(midi, {}, [0], cfg, "rababa")
    assert rows[0]["off"] == pytest.approx(rows[1]["time"])
    assert np.isfinite(render(rows, seconds, config=cfg)).all()

    midi_bad = _make_midi([(0, mido.Message("note_on", channel=0, note=62, velocity=90))])
    with pytest.raises(ValueError, match="unreleased"):
        rababa_schedule(midi_bad, {}, [0], cfg, "rababa")

    # Instrumentation registry & manifest dispatch integration.
    assert "rababa" in MODELS and "rababa" in RENDERERS
    binding = resolve_instruments(midi, {"instruments": {"rababa": {"model": "rababa"}}})[0]
    assert binding.instrument == "rababa" and binding.model == "rababa"

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        midi_path = root / "rababa.mid"
        midi.save(midi_path)
        stems = render_model_stems(midi_path, midi_path, {}, {0: SimpleNamespace(model="rababa")}, root, "probe")
        assert stems["0"]["model"] == "rababa"
        metrics = json.loads((root / "probe.rababa.metrics.json").read_text())
        with wave.open(str(root / "probe.stem.01-rababa.raw.wav")) as wf:
            assert wf.getnchannels() == 2
            assert wf.getnframes() == round(metrics["audio_seconds"] * SR)
