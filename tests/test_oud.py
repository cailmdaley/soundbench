"""Tests for the six-course fretless Arabic oud model, renderer, maqam/pitchwheel, and presets."""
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
from soundbench.scripts.instrumentation import CC64_SUSTAIN, MODELS, resolve_instruments
from soundbench.scripts.models import oud
from soundbench.scripts.models.guitar_release import finish
from soundbench.scripts.models.oud import (
    SR,
    assign_course,
    configure,
    katm,
    load_config,
    note,
    rash,
    render,
    slide,
)
from soundbench.scripts.paths import preset_path
from soundbench.scripts.render_oud import schedule

ROOT = Path(__file__).resolve().parents[1] / "soundbench"


def _measure_fundamental_cents(
    sig: np.ndarray,
    expected_midi: float,
    start_s: float = 0.04,
    end_s: float = 0.55,
    *,
    harmonic_comb: bool = False,
) -> float:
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
        assert res is not None, f"no spectral bins around {target_hz:.2f} Hz"
        return res[0]
    estimates = [r for h in (1, 2, 3, 4) if (r := _peak_cents(h)) is not None]
    assert estimates, f"no harmonic peaks around {target_hz:.2f} Hz"
    # Energy-weighted average across harmonics 1..4 avoids single-partial crossing comb dips.
    w = np.array([amp * amp for _, amp in estimates], dtype=float)
    c = np.array([cents for cents, _ in estimates], dtype=float)
    return float(np.sum(w * c) / max(np.sum(w), 1e-30))


def _make_midi(messages: list[tuple[int, mido.Message | mido.MetaMessage]], name: str = "oud") -> mido.MidiFile:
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


def test_presets_load_and_regional_tunings():
    names = presets("oud")
    assert names[0] == "default"
    assert "istanbul" in names
    default_cfg = load_config(preset_path("oud", "default"))
    istanbul_cfg = load_config(preset_path("oud", "istanbul"))
    assert default_cfg["strings"]["open_midi"] == [60, 55, 50, 45, 41, 36]
    assert istanbul_cfg["strings"]["open_midi"] == [62, 57, 52, 47, 42, 37]

    syrian = configure(default_cfg, "syrian")
    assert syrian["strings"]["open_midi"] == [60.0, 55.0, 50.0, 45.0, 43.0, 36.0]
    assert default_cfg["strings"]["open_midi"] == [60, 55, 50, 45, 41, 36]

    iraqi = configure(default_cfg, "iraqi")
    assert iraqi["strings"]["open_midi"] == [65.0, 60.0, 55.0, 50.0, 45.0, 41.0]

    custom = configure(default_cfg, [60, 55, 50, 45, 40, 35])
    assert custom["strings"]["open_midi"] == [60.0, 55.0, 50.0, 45.0, 40.0, 35.0]

    with pytest.raises(ValueError):
        configure(default_cfg, "unknown-tuning")
    with pytest.raises(ValueError):
        configure(default_cfg, [60, 55, 50])


def test_tuning_all_courses_and_registers():
    for preset_name in ("default", "istanbul"):
        cfg = load_config(preset_path("oud", preset_name))
        for course in range(1, 7):
            open_p = cfg["strings"]["open_midi"][course - 1]
            for fret in (0, 7, 15):
                pitch = open_p + fret
                # Check primary lane alone for tight waveguide pitch accuracy (accounting for symmetric paired detune).
                paired = cfg["strings"]["course_paired"][course - 1]
                primary_target = pitch - (0.5 * cfg["strings"]["polarization_cents"][course - 1] / 100.0 if paired else 0.0)
                primary = render(note(0.0, 0.7, pitch, 96, course, 1), 0.75, config=cfg, excite_member=0)[0]
                err_primary = _measure_fundamental_cents(primary, primary_target)
                assert abs(err_primary) < 4.0, (preset_name, course, fret, err_primary)

                # Check full coupled double-course output across harmonics 1..4.
                full = render(note(0.0, 0.7, pitch, 96, course, 1), 0.75, config=cfg)[0]
                assert np.isfinite(full).all()
                assert float(np.max(np.abs(full))) < 0.98
                err_full = _measure_fundamental_cents(full, pitch, harmonic_comb=True)
                assert abs(err_full) < 6.0, (preset_name, course, fret, err_full)


def test_paired_double_courses_crossing_order_and_single_bass():
    cfg = copy.deepcopy(load_config())
    cfg["engine"]["output_gain"] = 1.0
    cfg["excitation"]["tap_gain"] = 0.0
    cfg["excitation"]["snap_gain"] = 0.0
    cfg["excitation"]["slide_noise"] = 0.0

    delay_samples = round(cfg["excitation"]["course_delay_ms"] * SR / 1000.0)
    assert delay_samples > 0

    for direction in ("down", "up"):
        stems = render(note(0.01, 0.8, 60.0, 92, 1, 10, direction=direction), 0.9, config=cfg, member_stems=True)
        assert stems.shape == (2, round(0.9 * SR))
        onset0 = int(np.flatnonzero(np.abs(stems[0]) > 1e-12)[0])
        onset1 = int(np.flatnonzero(np.abs(stems[1]) > 1e-12)[0])
        if direction == "down":
            assert onset1 - onset0 == delay_samples
        else:
            assert onset0 - onset1 == delay_samples

        # Companion string has distinct detuning and is not a scaled copy.
        c0 = _measure_fundamental_cents(stems[0], 60.0)
        c1 = _measure_fundamental_cents(stems[1], 60.0)
        assert c1 - c0 > 0.2
        scale = float(np.dot(stems[0], stems[1]) / max(np.dot(stems[0], stems[0]), 1e-18))
        residual = float(np.linalg.norm(stems[1] - scale * stems[0]) / max(np.linalg.norm(stems[1]), 1e-18))
        assert residual > 0.1

    # Member stems sum identically to normal render when transient extras are zeroed and below guard knee.
    rows = note(0.01, 0.6, 55.0, 88, 2, 11)
    stems = render(rows, 0.7, config=cfg, member_stems=True)
    normal = render(rows, 0.7, config=cfg)[0]
    np.testing.assert_allclose(stems.sum(axis=0), normal, rtol=1e-9, atol=1e-11)

    # Course 6 is a single bass course: no crossing stagger between polarizations.
    bass = render(note(0.01, 0.7, 36.0, 92, 6, 12, direction="down"), 0.8, config=cfg, member_stems=True)
    b0 = int(np.flatnonzero(np.abs(bass[0]) > 1e-12)[0])
    b1 = int(np.flatnonzero(np.abs(bass[1]) > 1e-12)[0])
    assert b0 == b1

    # Sympathetic bridge coupling transfers energy to unexcited lane only when coupling > 0.
    coupled = render(rows, 0.7, config=cfg, member_stems=True, excite_member=0)
    assert float(np.linalg.norm(coupled[1])) > 1e-8
    uncoupled_cfg = copy.deepcopy(cfg)
    uncoupled_cfg["bridge"]["coupling"] = 0.0
    uncoupled = render(rows, 0.7, config=uncoupled_cfg, member_stems=True, excite_member=0)
    assert float(np.max(np.abs(uncoupled[1]))) == 0.0


def test_fretless_stopped_damping_and_velocity_continuity():
    cfg = load_config()
    # Stopping a string on the ebony fingerboard increases damping relative to stopped_rate_add = 0.
    no_stop = copy.deepcopy(cfg)
    no_stop["strings"]["stopped_rate_add"] = 0.0
    ev = note(0.01, 1.0, 52.0, 90, 3, 1, let_ring=True)
    y_stop = render(ev, 0.9, config=cfg)[0]
    y_free = render(ev, 0.9, config=no_stop)[0]
    rms_late_stop = float(np.sqrt(np.mean(y_stop[round(0.45 * SR) : round(0.85 * SR)] ** 2)))
    rms_late_free = float(np.sqrt(np.mean(y_free[round(0.45 * SR) : round(0.85 * SR)] ** 2)))
    assert rms_late_stop < rms_late_free

    # Velocity sweep is strictly monotonic in RMS energy and never clips.
    energies = []
    for vel in (20, 45, 70, 95, 120):
        y = render(note(0.0, 0.25, 55.0, vel, 2, 1), 0.3, config=cfg)[0]
        assert np.isfinite(y).all()
        assert float(np.max(np.abs(y))) < 0.98
        energies.append(float(np.sqrt(np.mean(y ** 2))))
    assert np.all(np.diff(energies) > 0)

    # Downstroke vs upstroke produces distinct attack timbre/amplitude.
    down = render(note(0.0, 0.3, 55.0, 90, 2, 1, direction="down"), 0.35, config=cfg)[0]
    up = render(note(0.0, 0.3, 55.0, 90, 2, 1, direction="up"), 0.35, config=cfg)[0]
    assert not np.array_equal(down, up)


def test_rash_katm_slide_and_cc_ornaments():
    cfg = load_config()

    # Machine-even rash alternates down/up strokes and decays cleanly after finish().
    rows = rash(0.0, 0.6, 55.0, 88, 2, 100, rate=12.0, evenness=1.0, accent=1.12)
    attacks = [r for r in rows if r[1] == 0]
    assert len(attacks) >= 6
    assert [int(r[7]) for r in attacks] == [i % 2 for i in range(len(attacks))]
    y_rash = render(finish(rows, 0.8), 1.6, config=cfg)[0]
    assert np.isfinite(y_rash).all()
    assert float(np.max(np.abs(y_rash))) < 0.98
    body_rms = float(np.sqrt(np.mean(y_rash[: round(0.6 * SR)] ** 2)))
    tail_rms = float(np.sqrt(np.mean(y_rash[-4800:] ** 2)))
    assert tail_rms < 5e-4 and tail_rms < 0.005 * body_rms

    # Katm muted strike decays much faster than an ordinary note.
    y_open = render(note(0.0, 0.5, 55.0, 96, 2, 1), 0.5, config=cfg)[0]
    y_katm = render(katm(0.0, 55.0, 96, 2, 1, choke_ms=22.0), 0.5, config=cfg)[0]
    tail_open = float(np.sqrt(np.mean(y_open[round(0.12 * SR) : round(0.35 * SR)] ** 2)))
    tail_katm = float(np.sqrt(np.mean(y_katm[round(0.12 * SR) : round(0.35 * SR)] ** 2)))
    assert tail_katm < 0.25 * tail_open

    # Fretless slide moves pitch cleanly from D3 (50) up to F3 (53).
    sl = note(0.0, 0.9, 50.0, 95, 3, 1) + slide(0.15, [(0.0, 50.0), (0.25, 53.0)], 3, 1)
    y_sl = render(sl, 0.95, config=cfg)[0]
    err_end = _measure_fundamental_cents(y_sl, 53.0, start_s=0.45, end_s=0.85, harmonic_comb=True)
    assert abs(err_end) < 8.0

    # MIDI CCs: unpinned hammer-on (CC24=1), pull-off (CC24=2), zahfa (CC24=3), rash (CC23=64), katm (CC23=127), CC64 sustain.
    midi = _make_midi([
        (0, mido.Message("note_on", channel=0, note=50, velocity=90)),
        (200, mido.Message("control_change", channel=0, control=24, value=1)),
        (200, mido.Message("note_on", channel=0, note=53, velocity=85)),
        (240, mido.Message("note_off", channel=0, note=50, velocity=0)),
        (440, mido.Message("control_change", channel=0, control=24, value=2)),
        (440, mido.Message("note_on", channel=0, note=50, velocity=80)),
        (480, mido.Message("note_off", channel=0, note=53, velocity=0)),
        (680, mido.Message("note_off", channel=0, note=50, velocity=0)),
        (720, mido.Message("control_change", channel=0, control=24, value=3)),
        (720, mido.Message("note_on", channel=0, note=52, velocity=84)),
        (960, mido.Message("note_off", channel=0, note=52, velocity=0)),
        (1000, mido.Message("control_change", channel=0, control=24, value=0)),
        (1000, mido.Message("control_change", channel=0, control=23, value=64)),
        (1000, mido.Message("note_on", channel=0, note=55, velocity=86)),
        (1480, mido.Message("note_off", channel=0, note=55, velocity=0)),
        (1520, mido.Message("control_change", channel=0, control=23, value=127)),
        (1520, mido.Message("note_on", channel=0, note=57, velocity=90)),
        (1700, mido.Message("note_off", channel=0, note=57, velocity=0)),
    ])
    ev, sec, assign = schedule(midi, {}, [0], cfg)
    kinds = [r[1] for r in ev]
    assert 3 in kinds  # hammer-on
    assert 4 in kinds  # pull-off
    assert 2 in kinds  # zahfa slide-in
    assert 5 in kinds  # katm choke
    assert sum(1 for r in ev if r[1] == 0) >= 6  # includes rash strokes
    y = render(ev, sec, 1, cfg)[0]
    assert np.isfinite(y).all()
    assert float(np.max(np.abs(y))) > 1e-4

    # CC64 sustain holds a short note until pedal release.
    midi_sustain = _make_midi([
        (0, mido.Message("control_change", channel=0, control=64, value=127)),
        (0, mido.Message("note_on", channel=0, note=52, velocity=90)),
        (120, mido.Message("note_off", channel=0, note=52, velocity=0)),
        (960, mido.Message("control_change", channel=0, control=64, value=0)),
    ])
    _, _, assign_sus = schedule(midi_sustain, {}, [0], cfg)
    assert assign_sus[0]["off_time_s"] == pytest.approx(1.0, abs=1e-3)


def test_pitchwheel_persistence_and_maqam_intonation():
    cfg = load_config()

    # Standard +/-200c pitchwheel (-2048 = -50c) persists across consecutive notes on the same channel.
    midi_pw = _make_midi([
        (0, mido.Message("pitchwheel", channel=0, pitch=-2048)),
        (0, mido.Message("note_on", channel=0, note=64, velocity=90)),
        (480, mido.Message("note_off", channel=0, note=64, velocity=0)),
        # Second note with NO new pitchwheel inherits -50c persistently.
        (520, mido.Message("note_on", channel=0, note=64, velocity=90)),
        (1000, mido.Message("note_off", channel=0, note=64, velocity=0)),
        # Reset at t=1.04s restores note 3 to 0c without pulling note 2's release.
        (1000, mido.Message("pitchwheel", channel=0, pitch=0)),
        (1040, mido.Message("note_on", channel=0, note=64, velocity=90)),
        (1520, mido.Message("note_off", channel=0, note=64, velocity=0)),
    ])
    ev, sec, assign = schedule(midi_pw, {}, [0], cfg)
    assert assign[0]["sounding_pitch"] == pytest.approx(63.5, abs=1e-4)
    assert assign[1]["sounding_pitch"] == pytest.approx(63.5, abs=1e-4)
    assert assign[2]["sounding_pitch"] == pytest.approx(64.0, abs=1e-4)

    y = render(ev, sec, 1, cfg)[0]
    assert abs(_measure_fundamental_cents(y, 63.5, start_s=0.05, end_s=0.45, harmonic_comb=True)) < 5.0
    assert abs(_measure_fundamental_cents(y, 63.5, start_s=0.58, end_s=0.98, harmonic_comb=True)) < 5.0
    assert abs(_measure_fundamental_cents(y, 64.0, start_s=1.12, end_s=1.52, harmonic_comb=True)) < 5.0

    # Mid-note pitchwheel +8191 (+200c) bends G3 (55) up to A3 (57).
    midi_bend = _make_midi([
        (0, mido.Message("pitchwheel", channel=0, pitch=0)),
        (0, mido.Message("note_on", channel=0, note=55, velocity=92)),
        (240, mido.Message("pitchwheel", channel=0, pitch=0)),
        (480, mido.Message("pitchwheel", channel=0, pitch=8191)),
        (960, mido.Message("note_off", channel=0, note=55, velocity=0)),
    ])
    ev_b, sec_b, _ = schedule(midi_bend, {}, [0], cfg)
    y_b = render(ev_b, sec_b, 1, cfg)[0]
    assert abs(_measure_fundamental_cents(y_b, 57.0, start_s=0.55, end_s=0.95, harmonic_comb=True)) < 8.0

    # Maqam Bayati on D: E4 -> 63.5 (-50c), D4 -> 62.0, F4 -> 65.0; traditional nuance -> E4 = 63.4 (-60c).
    midi_scale = _make_midi([
        (0, mido.Message("note_on", channel=0, note=62, velocity=88)),
        (480, mido.Message("note_off", channel=0, note=62, velocity=0)),
        (520, mido.Message("note_on", channel=0, note=64, velocity=88)),
        (1000, mido.Message("note_off", channel=0, note=64, velocity=0)),
        (1040, mido.Message("note_on", channel=0, note=65, velocity=88)),
        (1520, mido.Message("note_off", channel=0, note=65, velocity=0)),
    ])
    ev_bay, sec_bay, assign_bay = schedule(midi_scale, {"oud_model": {"maqam": "bayati", "tonic": "D"}}, [0], cfg)
    assert [a["sounding_pitch"] for a in assign_bay] == pytest.approx([62.0, 63.5, 65.0], abs=1e-4)
    y_bay = render(ev_bay, sec_bay, 1, cfg)[0]
    assert abs(_measure_fundamental_cents(y_bay, 63.5, start_s=0.58, end_s=0.98, harmonic_comb=True)) < 5.0

    _, _, assign_trad = schedule(
        midi_scale,
        {"oud_model": {"maqam": "bayati", "tonic": "D", "nuance": "traditional"}},
        [0],
        cfg,
    )
    assert assign_trad[1]["sounding_pitch"] == pytest.approx(63.4, abs=1e-4)

    # Maqam Rast on C: E4 -> 63.5, B3 -> 58.5, Bb3 -> 58.0; tuning_cents overrides cleanly.
    midi_rast = _make_midi([
        (0, mido.Message("note_on", channel=0, note=60, velocity=88)),
        (240, mido.Message("note_off", channel=0, note=60, velocity=0)),
        (280, mido.Message("note_on", channel=0, note=64, velocity=88)),
        (520, mido.Message("note_off", channel=0, note=64, velocity=0)),
        (560, mido.Message("note_on", channel=0, note=59, velocity=88)),
        (800, mido.Message("note_off", channel=0, note=59, velocity=0)),
        (840, mido.Message("note_on", channel=0, note=58, velocity=88)),
        (1080, mido.Message("note_off", channel=0, note=58, velocity=0)),
    ])
    _, _, assign_rast = schedule(midi_rast, {"oud_model": {"maqam": "rast", "tonic": "C"}}, [0], cfg)
    assert [a["sounding_pitch"] for a in assign_rast] == pytest.approx([60.0, 63.5, 58.5, 58.0], abs=1e-4)

    _, _, assign_ovr = schedule(
        midi_rast,
        {"oud_model": {"maqam": "rast", "tonic": "C", "tuning_cents": {"E": -35.0}}},
        [0],
        cfg,
    )
    assert assign_ovr[1]["sounding_pitch"] == pytest.approx(63.65, abs=1e-4)


def test_negative_bend_below_lowest_open_course():
    cfg = load_config()
    # Open bass C2 (36) bent -200c (-8192) -> 34.0 (Bb1), plus combined -250c -> 33.5.
    assert assign_course(34.0, cfg) == 5
    assert assign_course(33.5, cfg) == 5

    midi_low = _make_midi([
        (0, mido.Message("pitchwheel", channel=0, pitch=-8192)),
        (0, mido.Message("note_on", channel=0, note=36, velocity=94)),
        (720, mido.Message("note_off", channel=0, note=36, velocity=0)),
    ])
    ev, sec, assign = schedule(midi_low, {}, [0], cfg)
    assert assign[0]["course"] == 6
    assert assign[0]["sounding_pitch"] == pytest.approx(34.0, abs=1e-4)
    y = render(ev, sec, 1, cfg)[0]
    assert np.isfinite(y).all()
    assert float(np.max(np.abs(y))) > 1e-4
    assert abs(_measure_fundamental_cents(y, 34.0, start_s=0.06, end_s=0.70, harmonic_comb=True)) < 6.0

    # Combined -50c tuning override + -200c pitchwheel = -250c below open C2.
    ev2, sec2, assign2 = schedule(midi_low, {"oud_model": {"tuning_cents": {"C": -50.0}}}, [0], cfg)
    assert assign2[0]["sounding_pitch"] == pytest.approx(33.5, abs=1e-4)
    y2 = render(ev2, sec2, 1, cfg)[0]
    assert np.isfinite(y2).all() and float(np.max(np.abs(y2))) > 1e-4

    # Mid-note negative bend starting on open C2 (36) down to 34.0.
    midi_mid_neg = _make_midi([
        (0, mido.Message("pitchwheel", channel=0, pitch=0)),
        (0, mido.Message("note_on", channel=0, note=36, velocity=92)),
        (240, mido.Message("pitchwheel", channel=0, pitch=-8192)),
        (720, mido.Message("note_off", channel=0, note=36, velocity=0)),
    ])
    ev3, sec3, _ = schedule(midi_mid_neg, {}, [0], cfg)
    y3 = render(ev3, sec3, 1, cfg)[0]
    assert np.isfinite(y3).all() and float(np.max(np.abs(y3))) > 1e-4

    # Far out-of-range pitches are rejected.
    with pytest.raises(ValueError):
        assign_course(24.0, cfg)
    with pytest.raises(ValueError):
        assign_course(96.0, cfg)


def test_seed_determinism_and_silent_tail():
    # Seed determinism & silent tail.
    cfg = load_config()
    rows = finish(note(0.0, 0.5, 50.0, 96, 3, 7), 0.7)
    a = render(rows, 1.6, config=cfg)
    b = render(rows, 1.6, config=cfg)
    assert np.array_equal(a, b)
    assert np.isfinite(a).all()
    body_rms = float(np.sqrt(np.mean(a[:, : round(0.5 * SR)] ** 2)))
    tail_rms = float(np.sqrt(np.mean(a[:, -4800:] ** 2)))
    assert tail_rms < 5e-4 and tail_rms < 0.005 * body_rms

    varied = copy.deepcopy(cfg)
    varied["excitation"]["jitter"] = 0.15
    c1 = render(rows, 1.4, config=varied)
    varied["engine"]["seed"] += 1
    c2 = render(rows, 1.4, config=varied)
    assert not np.array_equal(c1, c2)


def test_api_dispatcher_and_manifest_integration(tmp_path):
    assert "oud" in RENDERERS
    assert "oud" in MODELS
    assert "oud" in CC64_SUSTAIN

    midi = _make_midi([
        (0, mido.Message("note_on", channel=0, note=50, velocity=86)),
        (240, mido.Message("note_off", channel=0, note=50, velocity=0)),
        (260, mido.Message("note_on", channel=0, note=52, velocity=86)),
        (500, mido.Message("note_off", channel=0, note=52, velocity=0)),
    ])
    bindings = resolve_instruments(midi, {"instruments": {"oud": {"model": "oud"}}})
    assert bindings[0].model == "oud"

    for preset_name in ("default", "istanbul"):
        audio, sr = api_render(
            "oud",
            [Note(50, 0.0, 0.35, 88), Note(52, 0.38, 0.35, 86)],
            preset=preset_name,
            settings={"oud_model": {"maqam": "bayati", "tonic": "D", "auto_alternate": True}},
        )
        assert sr == SR
        assert audio.ndim == 2 and audio.shape[1] in (1, 2)
        assert np.isfinite(audio).all()
        assert 1e-5 < float(np.max(np.abs(audio))) < 0.99

    # Direct manifest CLI check.
    midi_path = tmp_path / "oud.mid"
    midi.save(midi_path)
    out_wav = tmp_path / "oud.wav"
    manifest = tmp_path / "oud.json"
    manifest.write_text(json.dumps({
        "performed_midi": str(midi_path),
        "score_midi": str(midi_path),
        "settings": {"oud_model": {"preset": "default", "maqam": "rast", "tonic": "C"}},
        "jobs": [{"index": 0, "output": str(out_wav)}],
    }))
    proc = subprocess.run(
        [sys.executable, "-m", "soundbench.scripts.render_oud", str(manifest)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_wav.exists(), proc.stderr
    metrics = json.loads(manifest.with_suffix(".metrics.json").read_text())
    assert metrics["stems"]["0"]["model"] == "oud"
    assert metrics["stems"]["0"]["preset"] == "default"
    assert len(metrics["stems"]["0"]["parameters_sha256"]) == 64
    assert 0.0 < metrics["peak"] < 1.0
    assert len(metrics["assignment"]) == 2
