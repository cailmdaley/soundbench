"""Tests for the Arabic trapezoidal triple-course qanun model, renderer, maqam/pitchwheel, and presets."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import mido
import numpy as np
import pytest

from soundbench import Note, render as api_render
from soundbench.api import RENDERERS, presets
from soundbench.scripts.instrumentation import CC64_SUSTAIN, MIX_DEFAULTS, MODELS, resolve_instruments
from soundbench.scripts.models.guitar_release import finish
from soundbench.scripts.models.qanun import (
    MAX_PITCH,
    MIN_PITCH,
    SR,
    glissando,
    load_config,
    mandal_flick,
    note,
    render,
    tremolo,
)
from soundbench.scripts.paths import preset_path
from soundbench.scripts.render_qanun import schedule


def _measure_pitch_cents(
    sig: np.ndarray,
    expected_midi: float,
    start_s: float = 0.04,
    end_s: float = 0.55,
    *,
    harmonic_comb: bool = True,
) -> float:
    """Estimate pitch error in cents via energy-weighted harmonics 1..4 (or single partial)."""
    i0 = min(len(sig) - 1, round(start_s * SR))
    i1 = min(len(sig), round(end_s * SR))
    seg = sig[i0:i1] if i1 - i0 >= 4096 else sig
    nfft = 1 << 18
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / SR)
    target_hz = 440.0 * 2.0 ** ((expected_midi - 69.0) / 12.0)

    def _peak_cents(harm: int) -> tuple[float, float] | None:
        fh = harm * target_hz
        if fh > 0.4 * SR:
            return None
        sel = np.flatnonzero((freqs > fh * 0.96) & (freqs < fh * 1.04))
        if len(sel) < 3:
            return None
        k = sel[int(np.argmax(spec[sel]))]
        amp = float(spec[k])
        if 1 <= k < len(spec) - 1:
            a, b, d = np.log(spec[k - 1 : k + 2] + 1e-30)
            denom = a - 2.0 * b + d
            if abs(denom) > 1e-12:
                k = k + 0.5 * (a - d) / denom
        measured_hz = (k * SR / nfft) / harm
        return float(1200.0 * np.log2(measured_hz / target_hz)), amp

    if not harmonic_comb:
        res = _peak_cents(1)
        assert res is not None, f"no spectral peak near {target_hz:.2f} Hz"
        return res[0]
    estimates = [r for h in (1, 2, 3, 4) if (r := _peak_cents(h)) is not None]
    assert estimates, f"no harmonic peaks near {target_hz:.2f} Hz"
    w = np.array([amp * amp for _, amp in estimates], dtype=float)
    c = np.array([cents for cents, _ in estimates], dtype=float)
    return float(np.sum(w * c) / max(np.sum(w), 1e-30))


def _make_midi(messages: list[tuple[int, mido.Message | mido.MetaMessage]], name: str = "qanun") -> mido.MidiFile:
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("track_name", name=name, time=0))
    track.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))
    last = 0
    for tick, msg in sorted(messages, key=lambda row: row[0]):
        track.append(msg.copy(time=max(0, tick - last)))
        last = tick
    return midi


def test_preset_loads_and_physical_invariants():
    names = presets("qanun")
    assert names[0] == "default"
    cfg = load_config(preset_path("qanun", "default"))
    assert cfg["engine"]["sample_rate"] == SR

    # Symmetric triple-course detuning clamped to realistic 1.5..4.0c with zero net bias.
    det = cfg["strings"]["course_detune_cents"]
    assert len(det) == 3
    assert det[1] == pytest.approx(0.0, abs=1e-6)
    assert det[0] == pytest.approx(-det[2], abs=1e-3)
    assert 1.5 <= det[2] <= 4.0
    w = cfg["strings"]["course_weights"]
    assert len(w) == 3 and all(v > 0 for v in w)
    assert abs(sum(d * wt for d, wt in zip(det, w)) / sum(w)) < 0.25

    # Coupled skin-bridge + trapezoidal soundbox modal banks have finite signed residues.
    for tbl_name in ("skin_bridge", "soundbox"):
        tbl = cfg[tbl_name]
        assert len(tbl["frequency_hz"]) == len(tbl["t60_seconds"]) == len(tbl["weights"]) >= 8
        assert all(np.isfinite(tbl["weights"]))


def test_full_compass_tuning_and_finiteness():
    cfg = load_config()
    for pitch in (43.0, 50.0, 53.0, 60.0, 69.0, 77.0, 84.0, 91.0):
        # Center string alone (0c detune) tracks exact waveguide pitch.
        center = render(note(0.0, 0.7, pitch, 96, 1), 0.75, config=cfg, excite_member=1)[0]
        err_center = _measure_pitch_cents(center, pitch, harmonic_comb=True)
        assert abs(err_center) < 4.5, (pitch, err_center)

        # Full coupled triple-course output across harmonics 1..4 stays on pitch and within headroom.
        full = render(note(0.0, 0.7, pitch, 96, 1), 0.75, config=cfg)[0]
        assert np.isfinite(full).all()
        assert 1e-4 < float(np.max(np.abs(full))) < 0.98
        err_full = _measure_pitch_cents(full, pitch, harmonic_comb=True)
        assert abs(err_full) < 6.0, (pitch, err_full)

    # Out-of-range pitches are rejected cleanly.
    with pytest.raises(ValueError):
        render(note(0.0, 0.3, MIN_PITCH - 2.0, 80, 1), 0.4, config=cfg)
    with pytest.raises(ValueError):
        render(note(0.0, 0.3, MAX_PITCH + 2.0, 80, 1), 0.4, config=cfg)


def test_triple_course_physics_stagger_hand_asymmetry_and_coupling():
    cfg = copy.deepcopy(load_config())
    cfg["engine"]["output_gain"] = 1.0
    cfg["skin_bridge"]["parchment_drive"] = 0.0
    cfg["excitation"]["skin_snap_gain"] = 0.0
    cfg["excitation"]["pick_click_gain"] = 0.0

    delay_samples = round(cfg["excitation"]["course_delay_ms"] * SR / 1000.0)
    assert delay_samples > 0

    for hand in (0, 1):
        stems = render(note(0.01, 0.8, 62.0, 92, 10, hand=hand), 0.9, config=cfg, member_stems=True)
        assert stems.shape == (3, round(0.9 * SR))
        onsets = [int(np.flatnonzero(np.abs(stems[m]) > 1e-12)[0]) for m in range(3)]
        if hand == 0:
            assert onsets[1] - onsets[0] == delay_samples
            assert onsets[2] - onsets[1] == delay_samples
        else:
            assert onsets[1] - onsets[2] == delay_samples
            assert onsets[0] - onsets[1] == delay_samples

        # Outer strings beat symmetrically below and above the center string.
        c0 = _measure_pitch_cents(stems[0], 62.0, harmonic_comb=True)
        c1 = _measure_pitch_cents(stems[1], 62.0, harmonic_comb=True)
        c2 = _measure_pitch_cents(stems[2], 62.0, harmonic_comb=True)
        assert c0 < c1 < c2
        assert (c2 - c0) > 1.5

        # Strings are not scaled copies of one another.
        scale = float(np.dot(stems[0], stems[2]) / max(np.dot(stems[0], stems[0]), 1e-18))
        residual = float(np.linalg.norm(stems[2] - scale * stems[0]) / max(np.linalg.norm(stems[2]), 1e-18))
        assert residual > 0.15

    # Linear sum of member stems equals combined render when parchment_drive = 0.
    rows = note(0.01, 0.6, 62.0, 88, 11)
    stems = render(rows, 0.7, config=cfg, member_stems=True)
    normal = render(rows, 0.7, config=cfg)[0]
    np.testing.assert_allclose(stems.sum(axis=0), normal, rtol=1e-9, atol=1e-11)

    # Right hand vs left hand produces distinct timbre and amplitude.
    full_cfg = load_config()
    y_r = render(note(0.0, 0.4, 62.0, 90, 1, hand=0), 0.45, config=full_cfg)[0]
    y_l = render(note(0.0, 0.4, 62.0, 90, 1, hand=1), 0.45, config=full_cfg)[0]
    assert not np.array_equal(y_r, y_l)

    # Sympathetic bridge coupling transfers energy into unexcited course members only when coupling > 0.
    coupled = render(rows, 0.7, config=cfg, member_stems=True, excite_member=1)
    assert float(np.linalg.norm(coupled[0])) > 1e-8
    assert float(np.linalg.norm(coupled[2])) > 1e-8
    uncoupled_cfg = copy.deepcopy(cfg)
    uncoupled_cfg["skin_bridge"]["coupling"] = 0.0
    uncoupled = render(rows, 0.7, config=uncoupled_cfg, member_stems=True, excite_member=1)
    assert float(np.max(np.abs(uncoupled[0]))) == 0.0
    assert float(np.max(np.abs(uncoupled[2]))) == 0.0


def test_skin_bridge_box_body_velocity_and_zero_dc():
    cfg = load_config()
    rows = note(0.01, 0.6, 60.0, 96, 1)
    y_full = render(rows, 0.65, config=cfg)[0]

    # Zeroing skin_bridge vs soundbox weights measurably alters the radiated waveform.
    no_skin = copy.deepcopy(cfg)
    no_skin["skin_bridge"]["weights"] = [0.0] * len(no_skin["skin_bridge"]["weights"])
    no_box = copy.deepcopy(cfg)
    no_box["soundbox"]["weights"] = [0.0] * len(no_box["soundbox"]["weights"])
    y_no_skin = render(rows, 0.65, config=no_skin)[0]
    y_no_box = render(rows, 0.65, config=no_box)[0]
    assert float(np.linalg.norm(y_full - y_no_skin)) > 0.05 * float(np.linalg.norm(y_full))
    assert float(np.linalg.norm(y_full - y_no_box)) > 0.05 * float(np.linalg.norm(y_full))

    # Hann-windowed DC check avoids rectangular cycle-edge leakage.
    steady = y_full[round(0.06 * SR) : round(0.55 * SR)]
    w = np.hanning(len(steady))
    dc = abs(float(np.sum(w * steady) / np.sum(w)))
    rms = float(np.sqrt(np.mean(steady ** 2)))
    assert dc < 1e-3 * rms

    # Velocity sweep is strictly monotonic in RMS energy and stays bounded.
    energies = []
    for vel in (25, 50, 75, 100, 125):
        y = render(note(0.0, 0.3, 64.0, vel, 1), 0.35, config=cfg)[0]
        assert np.isfinite(y).all()
        assert float(np.max(np.abs(y))) < 0.98
        energies.append(float(np.sqrt(np.mean(y ** 2))))
    assert np.all(np.diff(energies) > 0)


def test_mandal_quarter_tones_and_pitchwheel_persistence():
    cfg = load_config()

    # Standard +/-200c pitchwheel (-2048 = -50c) persists across consecutive notes; reset at note_off stays strict < end_s.
    midi_pw = _make_midi([
        (0, mido.Message("pitchwheel", channel=0, pitch=-2048)),
        (0, mido.Message("note_on", channel=0, note=64, velocity=90)),
        (480, mido.Message("note_off", channel=0, note=64, velocity=0)),
        (520, mido.Message("note_on", channel=0, note=64, velocity=90)),
        (1000, mido.Message("note_off", channel=0, note=64, velocity=0)),
        (1000, mido.Message("pitchwheel", channel=0, pitch=0)),
        (1040, mido.Message("note_on", channel=0, note=64, velocity=90)),
        (1520, mido.Message("note_off", channel=0, note=64, velocity=0)),
    ])
    ev, sec, assign = schedule(midi_pw, {}, [0], cfg)
    assert [a["sounding_pitch"] for a in assign] == pytest.approx([63.5, 63.5, 64.0], abs=1e-4)

    y = render(ev, sec, 1, cfg)[0]
    assert abs(_measure_pitch_cents(y, 63.5, start_s=0.05, end_s=0.45, harmonic_comb=True)) < 5.0
    assert abs(_measure_pitch_cents(y, 63.5, start_s=0.58, end_s=0.98, harmonic_comb=True)) < 5.0
    assert abs(_measure_pitch_cents(y, 64.0, start_s=1.12, end_s=1.52, harmonic_comb=True)) < 5.0

    # Reset at note_off followed immediately by a same-timestamp repeated quarter-tone (LilyPond eqf' -> eqf').
    midi_rep_qt = _make_midi([
        (0, mido.Message("pitchwheel", channel=0, pitch=-2048)),
        (0, mido.Message("note_on", channel=0, note=64, velocity=90)),
        (480, mido.Message("note_off", channel=0, note=64, velocity=0)),
        (480, mido.Message("pitchwheel", channel=0, pitch=0)),
        (480, mido.Message("pitchwheel", channel=0, pitch=-2048)),
        (480, mido.Message("note_on", channel=0, note=64, velocity=90)),
        (960, mido.Message("note_off", channel=0, note=64, velocity=0)),
    ])
    ev_rq, sec_rq, assign_rq = schedule(midi_rep_qt, {}, [0], cfg)
    assert [a["sounding_pitch"] for a in assign_rq] == pytest.approx([63.5, 63.5], abs=1e-4)
    y_rq = render(ev_rq, sec_rq, 1, cfg)[0]
    assert abs(_measure_pitch_cents(y_rq, 63.5, start_s=0.55, end_s=0.95, harmonic_comb=True)) < 5.0

    # Mid-note mandal lever flip via MIDI pitchwheel moves E4 (64.0) -> E-half-flat 4 (63.5) cleanly.
    midi_flick = _make_midi([
        (0, mido.Message("pitchwheel", channel=0, pitch=0)),
        (0, mido.Message("note_on", channel=0, note=64, velocity=92)),
        (288, mido.Message("pitchwheel", channel=0, pitch=-2048)),
        (960, mido.Message("note_off", channel=0, note=64, velocity=0)),
    ])
    ev_f, sec_f, _ = schedule(midi_flick, {}, [0], cfg)
    y_f = render(ev_f, sec_f, 1, cfg)[0]
    assert abs(_measure_pitch_cents(y_f, 64.0, start_s=0.04, end_s=0.26, harmonic_comb=True)) < 6.0
    assert abs(_measure_pitch_cents(y_f, 63.5, start_s=0.38, end_s=0.92, harmonic_comb=True)) < 6.0

    # Direct mandal_flick generator flips E4 -> F4 (+100c) mid-note.
    ev_gen = note(0.0, 0.9, 64.0, 92, 1) + mandal_flick(0.0, [(0.0, 64.0), (0.25, 64.0), (0.258, 65.0)], 1)
    y_gen = render(ev_gen, 0.95, config=cfg)[0]
    assert abs(_measure_pitch_cents(y_gen, 65.0, start_s=0.35, end_s=0.85, harmonic_comb=True)) < 6.0

    # Negative -200c pitchwheel + -50c maqam tuning on lowest G2 (43) stays safely in range.
    midi_low = _make_midi([
        (0, mido.Message("pitchwheel", channel=0, pitch=-8192)),
        (0, mido.Message("note_on", channel=0, note=43, velocity=92)),
        (720, mido.Message("note_off", channel=0, note=43, velocity=0)),
    ])
    ev_l, sec_l, assign_l = schedule(midi_low, {"qanun_model": {"tuning_cents": {"G": -50.0}}}, [0], cfg)
    assert assign_l[0]["sounding_pitch"] == pytest.approx(40.5, abs=1e-4)
    y_l = render(ev_l, sec_l, 1, cfg)[0]
    assert np.isfinite(y_l).all()
    assert abs(_measure_pitch_cents(y_l, 40.5, start_s=0.06, end_s=0.70, harmonic_comb=True)) < 6.0

    # Maqam Bayati (24-TET & traditional), Maqam Rast, and explicit tuning_cents override.
    midi_scale = _make_midi([
        (0, mido.Message("note_on", channel=0, note=62, velocity=88)),
        (360, mido.Message("note_off", channel=0, note=62, velocity=0)),
        (400, mido.Message("note_on", channel=0, note=64, velocity=88)),
        (760, mido.Message("note_off", channel=0, note=64, velocity=0)),
        (800, mido.Message("note_on", channel=0, note=71, velocity=88)),
        (1160, mido.Message("note_off", channel=0, note=71, velocity=0)),
    ])
    ev_b, sec_b, assign_b = schedule(midi_scale, {"qanun_model": {"maqam": "bayati", "tonic": "D"}}, [0], cfg)
    assert [a["sounding_pitch"] for a in assign_b] == pytest.approx([62.0, 63.5, 71.0], abs=1e-4)
    y_b = render(ev_b, sec_b, 1, cfg)[0]
    assert abs(_measure_pitch_cents(y_b, 63.5, start_s=0.46, end_s=0.76, harmonic_comb=True)) < 5.0

    _, _, assign_trad = schedule(
        midi_scale,
        {"qanun_model": {"maqam": "bayati", "tonic": "D", "nuance": "traditional"}},
        [0],
        cfg,
    )
    assert assign_trad[1]["sounding_pitch"] == pytest.approx(63.4, abs=1e-4)

    _, _, assign_r = schedule(midi_scale, {"qanun_model": {"maqam": "rast", "tonic": "C"}}, [0], cfg)
    assert [a["sounding_pitch"] for a in assign_r] == pytest.approx([62.0, 63.5, 70.5], abs=1e-4)

    _, _, assign_ovr = schedule(
        midi_scale,
        {"qanun_model": {"maqam": "rast", "tonic": "C", "tuning_cents": {"E": -35.0}}},
        [0],
        cfg,
    )
    assert assign_ovr[1]["sounding_pitch"] == pytest.approx(63.65, abs=1e-4)


def test_tremolo_glissando_choke_and_midi_ccs():
    cfg = load_config()

    # Unison tremolo alternates hands cleanly and settles after finish().
    rows_tr = tremolo(0.0, 0.6, 67.0, 88, 100, rate=12.0, evenness=1.0, accent=1.12, octave=False)
    attacks = [r for r in rows_tr if r[1] == 0]
    assert len(attacks) >= 6
    assert [int(r[7]) for r in attacks] == [i % 2 for i in range(len(attacks))]
    y_tr = render(finish(rows_tr, 0.8), 1.6, config=cfg)[0]
    assert np.isfinite(y_tr).all() and float(np.max(np.abs(y_tr))) < 0.98
    assert float(np.sqrt(np.mean(y_tr[-4800:] ** 2))) < 5e-4

    # Octave tremolo alternates primary pitch and -12 octave companion.
    rows_oct = tremolo(0.0, 0.5, 72.0, 88, 200, rate=12.0, evenness=1.0, octave=True)
    oct_pitches = [r[4] for r in rows_oct if r[1] == 0]
    assert 72.0 in oct_pitches and 60.0 in oct_pitches
    y_oct = render(finish(rows_oct, 0.7), 1.4, config=cfg)[0]
    assert np.isfinite(y_oct).all() and float(np.max(np.abs(y_oct))) > 1e-3

    # Maqam Rast glissando (up and down) sweeps polyphonically across open courses.
    rast = [60.0, 62.0, 63.5, 65.0, 67.0, 69.0, 70.5, 72.0]
    g_up = glissando(0.02, 0.45, rast, velocity=86, direction="up", token=500)
    g_dn = glissando(0.02, 0.45, rast, velocity=86, direction="down", token=600)
    y_up = render(finish(g_up, 1.2), 1.8, config=cfg)[0]
    y_dn = render(finish(g_dn, 1.2), 1.8, config=cfg)[0]
    assert np.isfinite(y_up).all() and np.isfinite(y_dn).all()
    assert float(np.max(np.abs(y_up))) < 0.98 and float(np.max(np.abs(y_dn))) < 0.98
    assert not np.array_equal(y_up, y_dn)

    # MIDI CC23=127 choked pluck decays much faster than normal pluck; CC71 soft damping reduces tail.
    midi_open = _make_midi([
        (0, mido.Message("note_on", channel=0, note=62, velocity=92)),
        (480, mido.Message("note_off", channel=0, note=62, velocity=0)),
    ])
    midi_choke = _make_midi([
        (0, mido.Message("control_change", channel=0, control=23, value=127)),
        (0, mido.Message("note_on", channel=0, note=62, velocity=92)),
        (480, mido.Message("note_off", channel=0, note=62, velocity=0)),
    ])
    ev_o, sec_o, _ = schedule(midi_open, {}, [0], cfg)
    ev_c, sec_c, _ = schedule(midi_choke, {}, [0], cfg)
    y_o = render(ev_o, sec_o, 1, cfg)[0]
    y_c = render(ev_c, sec_c, 1, cfg)[0]
    tail_o = float(np.sqrt(np.mean(y_o[round(0.12 * SR) : round(0.40 * SR)] ** 2)))
    tail_c = float(np.sqrt(np.mean(y_c[round(0.12 * SR) : round(0.40 * SR)] ** 2)))
    assert tail_c < 0.25 * tail_o

    # MIDI CC23=64 unison tremolo + mid-note mandal pitchwheel step & CC23=96 octave tremolo.
    midi_trem = _make_midi([
        (0, mido.Message("control_change", channel=0, control=23, value=64)),
        (0, mido.Message("note_on", channel=0, note=64, velocity=86)),
        (240, mido.Message("pitchwheel", channel=0, pitch=-2048)),
        (560, mido.Message("note_off", channel=0, note=64, velocity=0)),
        (600, mido.Message("pitchwheel", channel=0, pitch=0)),
        (600, mido.Message("control_change", channel=0, control=23, value=96)),
        (600, mido.Message("note_on", channel=0, note=72, velocity=86)),
        (960, mido.Message("note_off", channel=0, note=72, velocity=0)),
    ])
    ev_tm, sec_tm, assign_tm = schedule(midi_trem, {}, [0], cfg)
    assert assign_tm[0]["kind"] == "tremolo"
    assert assign_tm[1]["kind"] == "octave_tremolo"
    y_tm = render(ev_tm, sec_tm, 1, cfg)[0]
    assert np.isfinite(y_tm).all() and float(np.max(np.abs(y_tm))) > 1e-3

    # CC64 sustain pedal holds a short note until pedal release (both pre-note and mid-note press).
    midi_sus = _make_midi([
        (0, mido.Message("note_on", channel=0, note=60, velocity=90)),
        (60, mido.Message("control_change", channel=0, control=64, value=127)),
        (120, mido.Message("note_off", channel=0, note=60, velocity=0)),
        (960, mido.Message("control_change", channel=0, control=64, value=0)),
    ])
    _, _, assign_sus = schedule(midi_sus, {}, [0], cfg)
    assert assign_sus[0]["off_time_s"] == pytest.approx(1.0, abs=1e-3)


def test_seed_determinism_and_silent_tail():
    cfg = load_config()
    rows = finish(note(0.0, 0.5, 62.0, 96, 7), 0.7)
    a = render(rows, 1.8, config=cfg)
    b = render(rows, 1.8, config=cfg)
    assert np.array_equal(a, b)
    assert np.isfinite(a).all()
    body_rms = float(np.sqrt(np.mean(a[:, : round(0.5 * SR)] ** 2)))
    tail_rms = float(np.sqrt(np.mean(a[:, -4800:] ** 2)))
    assert tail_rms < 5e-4 and tail_rms < 0.005 * body_rms

    varied = copy.deepcopy(cfg)
    varied["excitation"]["position_jitter"] = 0.15
    c1 = render(rows, 1.4, config=varied)
    varied["engine"]["seed"] += 1
    c2 = render(rows, 1.4, config=varied)
    assert not np.array_equal(c1, c2)


def test_api_dispatcher_and_manifest_integration(tmp_path):
    assert "qanun" in RENDERERS
    assert "qanun" in MODELS
    assert "qanun" in CC64_SUSTAIN
    assert MIX_DEFAULTS["qanun"] == (0.0, 0.2)

    midi = _make_midi([
        (0, mido.Message("note_on", channel=0, note=60, velocity=86)),
        (240, mido.Message("note_off", channel=0, note=60, velocity=0)),
        (260, mido.Message("note_on", channel=0, note=64, velocity=86)),
        (500, mido.Message("note_off", channel=0, note=64, velocity=0)),
    ])
    bindings = resolve_instruments(midi, {"instruments": {"qanun": {"model": "qanun"}}})
    assert bindings[0].model == "qanun"
    assert bindings[0].pan == pytest.approx(0.2)

    audio, sr = api_render(
        "qanun",
        [Note(60, 0.0, 0.35, 88), Note(64, 0.38, 0.35, 86)],
        preset="default",
        settings={"qanun_model": {"maqam": "rast", "tonic": "C"}},
    )
    assert sr == SR
    assert audio.ndim == 2 and audio.shape[1] in (1, 2)
    assert np.isfinite(audio).all()
    assert 1e-5 < float(np.max(np.abs(audio))) < 0.99

    # Direct manifest CLI check.
    midi_path = tmp_path / "qanun.mid"
    midi.save(midi_path)
    out_wav = tmp_path / "qanun.wav"
    manifest = tmp_path / "qanun.json"
    manifest.write_text(json.dumps({
        "performed_midi": str(midi_path),
        "score_midi": str(midi_path),
        "settings": {"qanun_model": {"preset": "default", "maqam": "bayati", "tonic": "D", "seed": 42}},
        "jobs": [{"index": 0, "output": str(out_wav)}],
    }))
    proc = subprocess.run(
        [sys.executable, "-m", "soundbench.scripts.render_qanun", str(manifest)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_wav.exists(), proc.stderr
    metrics = json.loads(manifest.with_suffix(".metrics.json").read_text())
    assert metrics["stems"]["0"]["model"] == "qanun"
    assert metrics["stems"]["0"]["preset"] == "default"
    assert len(metrics["stems"]["0"]["parameters_sha256"]) == 64
    assert 0.0 < metrics["peak"] < 1.0
    assert len(metrics["assignment"]) == 2
