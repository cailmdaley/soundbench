"""Physical, tuning, quarter-tone, bellows, and routing invariants for `accordion`."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import mido
import numpy as np
import pytest

from soundbench import Note, presets, render as api_render
from soundbench.scripts.instrumentation import MODELS, STEREO_INSTRUMENTS, resolve_instruments
from soundbench.scripts.model_dispatch import RENDERERS
from soundbench.scripts.models import accordion
from soundbench.scripts.models.keys_common import SR
from soundbench.scripts.models.maqam import parse_tuning
from soundbench.scripts.paths import preset_path
from soundbench.scripts.render_accordion import track_events

ROOT = Path(__file__).resolve().parents[1] / "soundbench"


def note(p=60, v=80, t=0.05, off=0.65, ch=0):
    return {"pitch": p, "velocity": v, "time": t, "off": off, "channel": ch}


def measure_peak_hz(audio: np.ndarray, expected_hz: float, a_s: float = 0.16, b_s: float = 0.60) -> float:
    m = audio[int(a_s * SR) : int(b_s * SR)].mean(axis=1)
    nfft = 1 << 19
    spec = np.abs(np.fft.rfft(m * np.hanning(len(m)), nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / SR)
    ids = np.flatnonzero(np.abs(freqs - expected_hz) < expected_hz * 0.045)
    i = ids[int(np.argmax(spec[ids]))]
    a, b, c = np.log(spec[i - 1 : i + 2] + 1e-30)
    delta = 0.5 * (a - c) / (a - 2.0 * b + c)
    return float((i + delta) * SR / nfft)


def centroid_hz(audio: np.ndarray, a_s: float = 0.16, b_s: float = 0.60) -> float:
    m = audio[int(a_s * SR) : int(b_s * SR)].mean(axis=1)
    sp = np.abs(np.fft.rfft(m * np.hanning(len(m)))) ** 2
    fr = np.fft.rfftfreq(len(m), 1.0 / SR)
    mask = (fr >= 50.0) & (fr <= 14000.0)
    return float(np.sum(fr[mask] * sp[mask]) / (np.sum(sp[mask]) + 1e-24))


def overtone_share(audio: np.ndarray, f0: float, a_s: float = 0.16, b_s: float = 0.60) -> float:
    m = audio[int(a_s * SR) : int(b_s * SR)].mean(axis=1)
    sp = np.abs(np.fft.rfft(m * np.hanning(len(m)))) ** 2
    fr = np.fft.rfftfreq(len(m), 1.0 / SR)
    tot = float(np.sum(sp[(fr >= 0.5 * f0) & (fr <= 14000.0)]))
    upper = float(np.sum(sp[(fr >= 1.5 * f0) & (fr <= 14000.0)]))
    return upper / (tot + 1e-24)


def hann_dc_ratio(audio: np.ndarray, a_s: float = 0.16, b_s: float = 0.60) -> float:
    m = audio[int(a_s * SR) : int(b_s * SR)].mean(axis=1)
    w = np.hanning(len(m))
    dc = abs(float(np.sum(w * m) / np.sum(w)))
    rms = float(np.sqrt(np.mean(m * m)) + 1e-12)
    return dc / rms


def clean_dry_cfg():
    cfg = copy.deepcopy(accordion.load_config(preset_path("accordion", "dry")))
    cfg["voice"]["tuning_scatter_cents"] = 0.0
    cfg["voice"]["pitch_droop_cents"] = 0.0
    cfg["voice"]["bellows_depth"] = 0.0
    return cfg


def test_registered_and_presets_load():
    assert "accordion" in MODELS
    assert "accordion" in STEREO_INSTRUMENTS
    assert RENDERERS["accordion"][1] == "accordion"
    names = presets("accordion")
    assert names[0] == "default"
    assert {"default", "dry", "cassotto", "musette"}.issubset(set(names))
    for name in names:
        cfg = accordion.load_config(preset_path("accordion", name))
        y = accordion.render([note(60, 88, 0.05, 0.70)], 0.95, cfg)
        assert y.shape == (round(0.95 * SR), 2)
        assert np.isfinite(y).all()
        assert 1e-4 < float(np.max(np.abs(y))) < 0.98
        assert hann_dc_ratio(y, 0.20, 0.65) < 1e-3, f"DC offset too large on preset {name}"


def test_compass_tuning_accuracy():
    cfg = clean_dry_cfg()
    for p in (36, 48, 60, 69, 76, 84, 96):
        target = 440.0 * (2.0 ** ((p - 69) / 12.0))
        y = accordion.render([note(p, 80, 0.05, 0.75)], 0.95, cfg)
        est = measure_peak_hz(y, target)
        cents = 1200.0 * math.log2(est / target)
        assert abs(cents) < 2.0, (p, cents)


def test_quarter_tone_pitchwheel_persistent_and_continuous():
    cfg = clean_dry_cfg()
    # 1. Persistent pitchwheel sent BEFORE note_on carries across consecutive notes (-2048 = -50c)
    midi = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    midi.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000))
    tr.append(mido.Message("pitchwheel", channel=0, pitch=-2048, time=0))
    tr.append(mido.Message("note_on", channel=0, note=64, velocity=80, time=48))
    tr.append(mido.Message("note_off", channel=0, note=64, velocity=0, time=480))
    tr.append(mido.Message("note_on", channel=0, note=64, velocity=80, time=48))
    tr.append(mido.Message("note_off", channel=0, note=64, velocity=0, time=480))
    # Reset landing exactly at note_off should NOT pull the releasing note off pitch
    tr.append(mido.Message("pitchwheel", channel=0, pitch=0, time=0))

    notes, controls, bends = track_events(midi, 0, range_cents=200.0)
    y = accordion.render(notes, 1.5, cfg, [e[:3] for e in controls], bends=bends)
    target_eb_half = 440.0 * (2.0 ** ((64 - 69 - 0.5) / 12.0))
    for a_s, b_s in ((0.18, 0.50), (0.72, 1.05)):
        est = measure_peak_hz(y, target_eb_half, a_s, b_s)
        assert abs(1200.0 * math.log2(est / target_eb_half)) < 2.0

    # 2. +2048 -> +50c half-sharp
    y_sharp = accordion.render([note(65, 80, 0.05, 0.70)], 0.9, cfg, bends={0: [(0.0, 50.0)]})
    target_f_half_sharp = 440.0 * (2.0 ** ((65 - 69 + 0.5) / 12.0))
    est_s = measure_peak_hz(y_sharp, target_f_half_sharp)
    assert abs(1200.0 * math.log2(est_s / target_f_half_sharp)) < 2.0

    # 3. Continuous mid-note bend (0c -> -50c at 0.40s)
    y_bend = accordion.render(
        [note(64, 80, 0.05, 0.85)], 1.0, cfg, bends={0: [(0.0, 0.0), (0.40, -50.0)]}
    )
    f_early = measure_peak_hz(y_bend, 440.0 * 2.0 ** ((64 - 69) / 12.0), 0.14, 0.34)
    f_late = measure_peak_hz(y_bend, target_eb_half, 0.52, 0.80)
    assert abs(1200.0 * math.log2(f_late / f_early) - (-50.0)) < 3.0

    # 4. LilyPond repeated quarter-tone (eqf' -> eqf'): same-timestamp reset (0c) followed by (-50c)
    # Must preserve chronological order so the second note stays at -50c instead of snapping to 0c.
    midi_rep = mido.MidiFile(ticks_per_beat=480)
    tr_rep = mido.MidiTrack()
    midi_rep.tracks.append(tr_rep)
    tr_rep.append(mido.MetaMessage("set_tempo", tempo=500000))
    tr_rep.append(mido.Message("pitchwheel", channel=0, pitch=-2048, time=0))
    tr_rep.append(mido.Message("note_on", channel=0, note=64, velocity=80, time=48))
    tr_rep.append(mido.Message("note_off", channel=0, note=64, velocity=0, time=480))
    tr_rep.append(mido.Message("pitchwheel", channel=0, pitch=0, time=0))
    tr_rep.append(mido.Message("pitchwheel", channel=0, pitch=-2048, time=0))
    tr_rep.append(mido.Message("note_on", channel=0, note=64, velocity=80, time=0))
    tr_rep.append(mido.Message("note_off", channel=0, note=64, velocity=0, time=480))
    tr_rep.append(mido.Message("pitchwheel", channel=0, pitch=0, time=0))

    r_notes, r_ctrls, r_bends = track_events(midi_rep, 0, range_cents=200.0)
    y_rep = accordion.render(r_notes, 1.4, cfg, [e[:3] for e in r_ctrls], bends=r_bends)
    for a_s, b_s in ((0.18, 0.50), (0.68, 1.00)):
        est_r = measure_peak_hz(y_rep, target_eb_half, a_s, b_s)
        assert abs(1200.0 * math.log2(est_r / target_eb_half)) < 2.0

    # Also verify direct flat bends list preserves arrival order at identical timestamps
    y_flat = accordion.render(
        [note(64, 80, 0.05, 0.55), note(64, 80, 0.55, 1.05)],
        1.3,
        cfg,
        bends=[(0.05, -50.0), (0.55, 0.0), (0.55, -50.0), (1.05, 0.0)],
    )
    est_f2 = measure_peak_hz(y_flat, target_eb_half, 0.68, 1.00)
    assert abs(1200.0 * math.log2(est_f2 / target_eb_half)) < 2.0


def test_polyphonic_maqam_and_tuning_cents():
    cfg = clean_dry_cfg()
    # Simultaneous polyphonic Maqam Bayati chord on D: D4 (0c) + E4-half-flat (-50c) + A4 (0c) on ONE channel!
    bayati = parse_tuning({"maqam": "bayati", "tonic": "D"})
    chord = [note(62, 80, 0.05, 0.80), note(64, 80, 0.05, 0.80), note(69, 80, 0.05, 0.80)]
    y = accordion.render(chord, 1.0, cfg, tuning=bayati)
    for p, off_c in ((62, 0.0), (64, -50.0), (69, 0.0)):
        target = 440.0 * (2.0 ** ((p - 69 + off_c / 100.0) / 12.0))
        est = measure_peak_hz(y, target, 0.18, 0.72)
        assert abs(1200.0 * math.log2(est / target)) < 2.5

    # Traditional Egyptian nuance: Maqam Bayati on D lowers E by -60c instead of -50c
    bayati_trad = parse_tuning({"maqam": "bayati", "tonic": "D", "nuance": "traditional"})
    y_trad = accordion.render([note(64, 80, 0.05, 0.75)], 0.95, cfg, tuning=bayati_trad)
    target_trad = 440.0 * (2.0 ** ((64 - 69 - 0.60) / 12.0))
    est_trad = measure_peak_hz(y_trad, target_trad, 0.18, 0.70)
    assert abs(1200.0 * math.log2(est_trad / target_trad)) < 2.5

    # Explicit tuning_cents override through public soundbench.render API
    y_api, sr = api_render(
        "accordion",
        [Note(64, 0.05, 0.65, 80)],
        preset="dry",
        settings={"accordion_model": {"maqam": "rast", "tonic": "C", "tuning_cents": {"E": -60.0}}},
    )
    assert sr == SR
    target_custom = 440.0 * (2.0 ** ((64 - 69 - 0.60) / 12.0))
    est_custom = measure_peak_hz(y_api, target_custom, 0.18, 0.62)
    assert abs(1200.0 * math.log2(est_custom / target_custom)) < 6.0


def test_velocity_continuity_brightness_and_pitch_droop():
    cfg = accordion.load_config(preset_path("accordion", "dry"))
    rms_list = []
    for v in range(10, 128, 6):
        y = accordion.render([note(60, v, 0.05, 0.45)], 0.65, cfg)
        rms_list.append(float(np.sqrt(np.mean(y[int(0.15 * SR) : int(0.45 * SR)] ** 2))))
    diffs = np.diff(rms_list)
    assert np.all(diffs > 0), "velocity loudness must rise monotonically"
    assert rms_list[-1] > rms_list[0] * 2.5

    # Louder is brighter in both spectral centroid and upper-harmonic overtone share
    soft = accordion.render([note(60, 28, 0.05, 0.70)], 0.9, cfg)
    loud = accordion.render([note(60, 118, 0.05, 0.70)], 0.9, cfg)
    f_c4 = 440.0 * (2.0 ** ((60 - 69) / 12.0))
    assert centroid_hz(loud) > centroid_hz(soft)
    assert overtone_share(loud, f_c4) > overtone_share(soft, f_c4)

    # Aerodynamic pitch-pressure droop on a low reed: louder pulls slightly flat
    c_droop = copy.deepcopy(cfg)
    c_droop["voice"]["tuning_scatter_cents"] = 0.0
    c_droop["voice"]["bellows_depth"] = 0.0
    f_c3 = 440.0 * (2.0 ** ((48 - 69) / 12.0))
    y_pp = accordion.render([note(48, 25, 0.05, 0.75)], 0.95, c_droop)
    y_ff = accordion.render([note(48, 122, 0.05, 0.75)], 0.95, c_droop)
    if c_droop["voice"]["pitch_droop_cents"] < -0.5:
        f_pp = measure_peak_hz(y_pp, f_c3, 0.22, 0.70)
        f_ff = measure_peak_hz(y_ff, f_c3, 0.22, 0.70)
        assert f_ff < f_pp, (f_pp, f_ff)


def test_bellows_expression_shake_and_legato():
    cfg = accordion.load_config(preset_path("accordion", "default"))
    # CC11 crescendo rises in level and brightness
    swell = [(t, 11, int(30 + 97 * t / 1.4)) for t in np.arange(0.0, 1.45, 0.05)]
    y_sw = accordion.render([note(62, 90, 0.05, 1.50)], 1.8, cfg, swell)
    early_rms = float(np.sqrt(np.mean(y_sw[int(0.20 * SR) : int(0.45 * SR)] ** 2)))
    late_rms = float(np.sqrt(np.mean(y_sw[int(1.20 * SR) : int(1.45 * SR)] ** 2)))
    assert late_rms > early_rms * 2.0

    # CC2 direct bellows push scales level
    y_lo = accordion.render([note(62, 85, 0.05, 0.65)], 0.85, cfg, [(0.0, 2, 40)])
    y_hi = accordion.render([note(62, 85, 0.05, 0.65)], 0.85, cfg, [(0.0, 2, 122)])
    assert np.std(y_hi[int(0.15 * SR) : int(0.60 * SR)]) > np.std(y_lo[int(0.15 * SR) : int(0.60 * SR)]) * 2.0

    # CC1 bellows shake adds measurable ~6 Hz amplitude modulation
    c_dry = accordion.load_config(preset_path("accordion", "dry"))
    y_plain = accordion.render([note(62, 90, 0.05, 1.40)], 1.6, c_dry).mean(axis=1)
    y_shake = accordion.render([note(62, 90, 0.05, 1.40)], 1.6, c_dry, [(0.0, 1, 115)]).mean(axis=1)
    win = int(0.02 * SR)
    ep = np.sqrt(np.convolve(y_plain ** 2, np.ones(win) / win, "same"))[int(0.25 * SR) : int(1.30 * SR)]
    es = np.sqrt(np.convolve(y_shake ** 2, np.ones(win) / win, "same"))[int(0.25 * SR) : int(1.30 * SR)]
    assert (np.std(es) / np.mean(es)) > 3.0 * (np.std(ep) / np.mean(ep))

    # CC68 legato switch speeds up reed speech onset vs cold staccato attack
    y_stac = accordion.render([note(55, 84, 0.05, 0.55)], 0.75, c_dry).mean(axis=1)
    y_leg = accordion.render([note(55, 84, 0.05, 0.55)], 0.75, c_dry, [(0.0, 68, 127)]).mean(axis=1)
    def early_ratio(m):
        early = float(np.sqrt(np.mean(m[int(0.05 * SR) : int(0.095 * SR)] ** 2)))
        steady = float(np.sqrt(np.mean(m[int(0.25 * SR) : int(0.50 * SR)] ** 2)) + 1e-12)
        return early / steady
    assert early_ratio(y_leg) > early_ratio(y_stac) * 1.10


def test_register_contrast_musette_beating_and_cassotto():
    c_dry = accordion.load_config(preset_path("accordion", "dry"))
    c_cas = accordion.load_config(preset_path("accordion", "cassotto"))
    c_mus = accordion.load_config(preset_path("accordion", "musette"))
    y_dry = accordion.render([note(67, 92, 0.05, 1.15)], 1.35, c_dry)
    y_cas = accordion.render([note(67, 92, 0.05, 1.15)], 1.35, c_cas)
    y_mus = accordion.render([note(67, 92, 0.05, 1.15)], 1.35, c_mus)

    # Cassotto is warmer/darker than open-grille dry
    assert centroid_hz(y_cas, 0.20, 1.05) < centroid_hz(y_dry, 0.20, 1.05) * 0.90

    # Musette 2-reed produces genuine acoustic beat envelope modulation >> dry single reed
    def beat_cv(y):
        m = y[int(0.20 * SR) : int(1.05 * SR)].mean(axis=1)
        win = int(0.015 * SR)
        e = np.sqrt(np.convolve(m * m, np.ones(win) / win, "same"))
        return float(np.std(e) / (np.mean(e) + 1e-12))

    assert beat_cv(y_mus) > beat_cv(y_dry) * 2.5


def test_determinism_release_tail_restrike_and_validation():
    cfg = accordion.load_config(preset_path("accordion", "default"))
    rows = [note(50, 80, 0.05, 0.50), note(57, 85, 0.05, 0.50), note(62, 92, 0.12, 0.55)]
    a = accordion.render(rows, 1.5, cfg)
    b = accordion.render(list(reversed(rows)), 1.5, cfg)
    assert np.array_equal(a, accordion.render(rows, 1.5, cfg))
    np.testing.assert_allclose(a, b, atol=1e-10)
    assert np.max(np.abs(a)) < 0.98
    # Release tail decays cleanly to silence (air gate returns to 0)
    assert np.std(a[-int(0.15 * SR) :]) < np.std(a[int(0.15 * SR) : int(0.45 * SR)]) * 1e-4

    # Seed change changes waveform
    cfg2 = copy.deepcopy(cfg)
    cfg2["engine"]["seed"] += 1
    assert not np.array_equal(a, accordion.render(rows, 1.5, cfg2))

    # Empty note list -> exact zeros
    assert np.all(accordion.render([], 0.5, cfg) == 0.0)

    # Same-key re-strike cuts prior pallet cleanly (does not double peak)
    single = accordion.render([note(62, 100, 0.05, 0.90)], 1.2, cfg)
    restruck = accordion.render([note(62, 100, 0.05, 0.50), note(62, 100, 0.35, 0.90)], 1.2, cfg)
    assert float(np.max(np.abs(restruck))) < 1.15 * float(np.max(np.abs(single)))

    # Validation errors
    for bad in (note(10), note(120), note(60, v=0), note(60, t=0.5, off=0.3), note(60, off=None)):
        with pytest.raises((ValueError, TypeError)):
            accordion.render([bad], 1.0, cfg)


def test_manifest_renderer_and_unknown_option():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        midi = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack()
        midi.tracks.append(tr)
        tr.extend([
            mido.MetaMessage("track_name", name="akordiyon"),
            mido.Message("pitchwheel", channel=0, pitch=-2048, time=0),
            mido.Message("note_on", channel=0, note=64, velocity=86, time=0),
            mido.Message("note_off", channel=0, note=64, velocity=0, time=480),
        ])
        midi_path = td / "notes.mid"
        midi.save(midi_path)

        binding = resolve_instruments(midi, {"instruments": {"akordiyon": {"model": "accordion"}}})[0]
        assert binding.model == "accordion"

        manifest = td / "test.accordion.json"
        manifest.write_text(json.dumps({
            "performed_midi": str(midi_path),
            "settings": {"accordion_model": {"preset": "default", "maqam": "bayati", "tonic": "D"}},
            "jobs": [{"index": 0, "output": str(td / "accordion.wav")}],
        }))
        proc = subprocess.run(
            [sys.executable, "-m", "soundbench.scripts.render_accordion", str(manifest)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        metrics = json.loads(manifest.with_suffix(".metrics.json").read_text())
        assert metrics["stems"]["0"]["model"] == "accordion"
        assert 0.0 < metrics["peak"] < 1.0

        # Unknown option rejected
        bad_manifest = td / "bad.accordion.json"
        bad_manifest.write_text(json.dumps({
            "performed_midi": str(midi_path),
            "settings": {"accordion_model": {"nonexistent_knob": 1}},
            "jobs": [{"index": 0, "output": str(td / "bad.wav")}],
        }))
        bad_proc = subprocess.run(
            [sys.executable, "-m", "soundbench.scripts.render_accordion", str(bad_manifest)],
            capture_output=True,
            text=True,
        )
        assert bad_proc.returncode != 0
