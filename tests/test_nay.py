"""Egyptian oblique-rim nay and folk kawala: physics, maqam intonation, half-hole shading, and API."""
from __future__ import annotations

import copy
import math

import mido
import numpy as np
import pytest
import tomli_w

from soundbench import Note, notes_to_midi, render as api_render
from soundbench.api import presets
from soundbench.scripts.instrumentation import resolve_instruments
from soundbench.scripts.models import maqam, nay
from soundbench.scripts.models.chamber_fit.features import note_features
from soundbench.scripts.models.nay_fit import measure_acoustic_note
from soundbench.scripts.paths import preset_path

SR = 48000
PRESETS = ("default", "kawala")


def config(preset: str = "default") -> dict:
    return nay.load_config(preset_path("nay", preset))


def note(pitch: int, velocity: int = 78, start: float = 0.05, length: float = 0.7) -> dict:
    return dict(time=start, off=start + length, pitch=pitch, velocity=velocity)


def play(rows, c, seconds=None, controls=(), bends=(), tuning=None):
    seconds = seconds or (max(r["off"] for r in rows) + c["tail_seconds"])
    return nay.render(rows, seconds, c, controls=controls, bends=bends, tuning=tuning)


def db(x: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12))


def centroid(x: np.ndarray) -> float:
    s = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    return float(np.sum(f * s) / max(np.sum(s), 1e-20))


def _make_midi(events: list[tuple[int, mido.Message]]) -> mido.MidiFile:
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack([
        mido.MetaMessage("track_name", name="nay"),
        mido.MetaMessage("set_tempo", tempo=500_000, time=0),
    ])
    last = 0
    for tick, msg in sorted(events, key=lambda item: item[0]):
        track.append(msg.copy(time=tick - last))
        last = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    midi.tracks.append(track)
    return midi


def _pitch_err_cents(audio: np.ndarray, t0: float, t1: float, target_pitch: float) -> float:
    target_hz = 440.0 * (2.0 ** ((target_pitch - 69.0) / 12.0))
    seg = audio[round(t0 * SR):round(t1 * SR)]
    meas = measure_acoustic_note(seg, seg, target_hz, SR)
    assert meas is not None, f"failed to measure pitch near MIDI {target_pitch} ({target_hz:.1f} Hz)"
    return 1200.0 * math.log2(meas["f0"] / target_hz)


@pytest.mark.parametrize("preset", PRESETS)
def test_every_note_speaks_in_tune_at_every_dynamic(preset):
    c = config(preset)
    low, high = c["compass"]
    bad = []
    for pitch in range(low, high + 1):
        for velocity in (32, 72, 112):
            audio = play([note(pitch, velocity, length=0.95)], c, seconds=1.2)
            feat = note_features(audio, SR, 440.0 * (2.0 ** ((pitch - 69.0) / 12.0)))
            if feat is None or abs(feat["cents"]) > 20.0 or float(np.max(np.abs(audio))) >= 1.0:
                bad.append((pitch, velocity, feat and round(feat["cents"], 1)))
    assert not bad, f"nay/{preset} notes off pitch, silent, or clipping: {bad}"


@pytest.mark.parametrize("preset", PRESETS)
def test_three_register_fingering_and_overblowing(preset):
    c = config(preset)
    low, high = c["compass"]
    r2, r3 = c["register_breaks"]
    assert nay.fingering(low, c)[0] == 1
    assert nay.fingering(r2 - 1, c)[0] == 1
    m2, bore2 = nay.fingering(r2, c)
    assert m2 == 2 and bore2 == pytest.approx(r2 - 12.0)
    m3, bore3 = nay.fingering(r3, c)
    assert m3 == 3 and bore3 == pytest.approx(r3 - 12.0 * math.log2(3.0))

    # Overblown 2nd- and 3rd-register notes lock onto the sounding octave/twelfth, not f0/2 or f0/3.
    for pitch in (r2 + 2, min(high, r3 + 1)):
        audio = play([note(pitch, 84, length=0.85)], c, seconds=1.1)
        assert abs(_pitch_err_cents(audio, 0.25, 0.78, float(pitch))) < 20.0


def overtone_share(x: np.ndarray, f0: float) -> float:
    """Fraction of power above 1.5 * f0 (upper-harmonic overtone energy relative to total)."""
    s = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    return float(np.sum(s[f > 1.5 * f0]) / max(np.sum(s), 1e-20))


@pytest.mark.parametrize("preset", PRESETS)
def test_louder_is_brighter(preset):
    c = config(preset)
    c_bore = copy.deepcopy(c)
    c_bore["breath_noise"] = 0.0
    c_bore["edge1_gain"] = 0.0
    c_bore["edge2_gain"] = 0.0
    c_bore["jet_noise"] = min(float(c["jet_noise"]), 0.02)
    low, high = c["compass"]
    for pitch in (low + 5, (low + high) // 2):
        f0 = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
        # Full preset: higher velocity strongly raises acoustic level.
        soft, loud = (play([note(pitch, v, length=0.9)], c, seconds=1.1)[int(0.35 * SR):int(0.85 * SR)] for v in (32, 112))
        assert db(loud) > db(soft) + 4.0
        # Jet-bore oscillator (external breath/edge beds muted): higher velocity drives deeper jet saturation.
        b_soft, b_loud = (play([note(pitch, v, length=0.9)], c_bore, seconds=1.1)[int(0.45 * SR):int(0.85 * SR)] for v in (32, 112))
        assert db(b_loud) > db(b_soft) + 4.0
        assert centroid(b_loud) > centroid(b_soft)
        assert overtone_share(b_loud, f0) > overtone_share(b_soft, f0)


def test_half_hole_shading_darkens_and_adds_breath_without_detuning():
    c = config("default")
    c_steady = copy.deepcopy(c)
    c_steady.pop("gesture", None)
    c_steady["tremor_cents"] = 0.0

    # Automatic quarter-tone shading engages near +/-50c and stays off on whole semitones.
    bayati = maqam.parse_tuning({"maqam": "bayati", "tonic": "D"})
    p_nat = nay.plan([note(64)], 1.0, c_steady)
    p_qt_maq = nay.plan([note(64)], 1.0, c_steady, tuning=bayati)
    p_qt_pw = nay.plan([note(64)], 1.0, c_steady, bends=[dict(time=0.0, cents=-50.0)])
    p_whole_pw = nay.plan([note(64)], 1.0, c_steady, bends=[dict(time=0.0, cents=100.0)])
    mid = slice(round(0.25 * SR), round(0.65 * SR))
    assert float(np.mean(p_nat["shading"][mid])) < 0.02
    assert float(np.mean(p_whole_pw["shading"][mid])) < 0.02
    assert float(np.mean(p_qt_maq["shading"][mid])) > 0.7 * c_steady["half_hole_auto"]
    assert float(np.mean(p_qt_pw["shading"][mid])) > 0.7 * c_steady["half_hole_auto"]

    # Explicit CC20 half-hole shading lowers HNR (veiled, breathier tone) without pulling pitch.
    y_open = play([note(64, 78, length=0.9)], c_steady, seconds=1.15)
    y_half = play([note(64, 78, length=0.9)], c_steady, seconds=1.15, controls=[dict(time=0.0, control=20, value=120)])
    e4_hz = 440.0 * (2.0 ** ((64 - 69) / 12.0))
    win = slice(round(0.25 * SR), round(0.82 * SR))
    m_open = measure_acoustic_note(y_open, y_open[win], e4_hz, SR)
    m_half = measure_acoustic_note(y_half, y_half[win], e4_hz, SR)
    assert m_open is not None and m_half is not None
    assert m_half["hnr_db"] < m_open["hnr_db"] - 1.0
    assert abs(1200.0 * math.log2(m_half["f0"] / e4_hz)) < 15.0


@pytest.mark.parametrize("preset", PRESETS)
def test_maqam_bayati_rast_saba_and_traditional_nuance(preset):
    # Bayati on D: E4 (64) -> E-half-flat (-50c); traditional -> -60c.
    audio_b, sr = api_render(
        "nay", [Note(64, 0.05, 0.85, 80)], preset=preset,
        settings={"nay_model": {"maqam": "bayati", "tonic": "D"}},
    )
    assert sr == SR and abs(_pitch_err_cents(audio_b[:, 0], 0.25, 0.78, 63.5)) < 15.0

    audio_bt, _ = api_render(
        "nay", [Note(64, 0.05, 0.85, 80)], preset=preset,
        settings={"nay_model": {"maqam": "bayati", "tonic": "D", "nuance": "traditional"}},
    )
    assert abs(_pitch_err_cents(audio_bt[:, 0], 0.25, 0.78, 63.4)) < 15.0

    # Rast on C: B4 (71) -> B-half-flat (-50c), while Bb4 (70) stays 0c.
    for midi_note, target in ((71, 70.5), (70, 70.0)):
        audio_r, _ = api_render(
            "nay", [Note(midi_note, 0.05, 0.85, 80)], preset=preset,
            settings={"nay_model": {"maqam": "rast", "tonic": "C"}},
        )
        assert abs(_pitch_err_cents(audio_r[:, 0], 0.25, 0.78, target)) < 15.0

    # Saba on D: E4 -> E-half-flat (-50c), Gb4 (66) stays 66.0 in 24-TET.
    audio_s, _ = api_render(
        "nay", [Note(64, 0.05, 0.85, 80)], preset=preset,
        settings={"nay_model": {"maqam": "saba", "tonic": "D"}},
    )
    assert abs(_pitch_err_cents(audio_s[:, 0], 0.25, 0.78, 63.5)) < 15.0


def test_pitchwheel_200c_persistence_midnote_glide_and_channel_isolation():
    # Two consecutive quarter-tone notes (-2048 = -50c) with persistent wheel,
    # reset to 0 on note 3, mid-note glide to +50c (+2048), then full +200c (+8191) bend.
    midi = _make_midi([
        (0, mido.Message("pitchwheel", channel=0, pitch=-2048)),
        (48, mido.Message("note_on", channel=0, note=64, velocity=80)),      # 0.05s
        (768, mido.Message("note_off", channel=0, note=64)),                  # 0.80s
        # Persistent -50c on second note without re-sending pitchwheel
        (816, mido.Message("note_on", channel=0, note=64, velocity=80)),      # 0.85s
        (1536, mido.Message("note_off", channel=0, note=64)),                 # 1.60s
        # Reset at 1.60s belongs to note 3 (F4), then mid-note bend +50c at 2.15s
        (1536, mido.Message("pitchwheel", channel=0, pitch=0)),
        (1584, mido.Message("note_on", channel=0, note=65, velocity=80)),     # 1.65s
        (2064, mido.Message("pitchwheel", channel=0, pitch=2048)),            # 2.15s
        (2688, mido.Message("note_off", channel=0, note=65)),                 # 2.80s
        # Full-scale +200c bend on G4 (67 -> 69)
        (2736, mido.Message("pitchwheel", channel=0, pitch=8191)),            # 2.85s
        (2784, mido.Message("note_on", channel=0, note=67, velocity=80)),     # 2.90s
        (3552, mido.Message("note_off", channel=0, note=67)),                 # 3.70s
    ])
    audio, sr = api_render("nay", midi=midi)
    assert sr == SR and np.isfinite(audio).all()
    mono = audio[:, 0]
    assert abs(_pitch_err_cents(mono, 0.25, 0.72, 63.5)) < 15.0
    assert abs(_pitch_err_cents(mono, 1.05, 1.52, 63.5)) < 15.0
    assert abs(_pitch_err_cents(mono, 1.80, 2.08, 65.0)) < 15.0
    assert abs(_pitch_err_cents(mono, 2.35, 2.72, 65.5)) < 15.0
    assert abs(_pitch_err_cents(mono, 3.12, 3.60, 69.0)) < 20.0

    # Repeated LilyPond quarter-tone notes (eqf' -> eqf') emit a reset (0) followed by
    # a new negative bend (-2048 = -50c) at the exact same timestamp; event order must be preserved.
    midi_rep = _make_midi([
        (48, mido.Message("pitchwheel", channel=0, pitch=-2048)),
        (48, mido.Message("note_on", channel=0, note=64, velocity=80)),       # 0.05s
        (768, mido.Message("note_off", channel=0, note=64)),                  # 0.80s
        (768, mido.Message("pitchwheel", channel=0, pitch=0)),                # reset
        (768, mido.Message("pitchwheel", channel=0, pitch=-2048)),            # same-tick -50c
        (768, mido.Message("note_on", channel=0, note=64, velocity=80)),      # 0.80s
        (1488, mido.Message("note_off", channel=0, note=64)),                 # 1.55s
    ])
    audio_rep, _ = api_render("nay", midi=midi_rep)
    assert abs(_pitch_err_cents(audio_rep[:, 0], 0.25, 0.72, 63.5)) < 15.0
    assert abs(_pitch_err_cents(audio_rep[:, 0], 1.00, 1.48, 63.5)) < 15.0

    # Channel 0 pitchwheel must not leak onto channel 1 notes.
    c = config("default")
    rows = [
        dict(time=0.05, off=0.65, pitch=64, velocity=80, channel=0),
        dict(time=0.75, off=1.45, pitch=64, velocity=80, channel=1),
    ]
    bends_map = {0: [(0.0, -50.0)]}
    y_ch = nay.render(rows, 1.7, c, bends=bends_map)
    assert abs(_pitch_err_cents(y_ch, 0.22, 0.58, 63.5)) < 15.0
    assert abs(_pitch_err_cents(y_ch, 0.95, 1.38, 64.0)) < 15.0


def test_breath_cc2_expression_cc11_brightness_cc74_and_vibrato_cc1():
    c = config("default")
    p = 66
    rows = [note(p, 74, length=1.9)]

    # CC2 crescendo increases level and brightness.
    swell = [dict(time=float(t), control=2, value=int(45 + (127 - 45) * t / 1.9))
             for t in np.arange(0.0, 1.95, 0.05)]
    a = play(rows, c, seconds=2.3, controls=swell)
    early, late = a[int(0.3 * SR):int(0.6 * SR)], a[int(1.55 * SR):int(1.85 * SR)]
    assert db(late) > db(early) + 3.0
    assert centroid(late) > centroid(early)

    # CC11 scales output linearly and stays causal.
    full = play(rows, c, seconds=2.3)
    quiet = play(rows, c, seconds=2.3, controls=[dict(time=0.0, control=11, value=40)])
    assert db(full[SR:int(1.8 * SR)]) - db(quiet[SR:int(1.8 * SR)]) == pytest.approx(20.0 * np.log10(127.0 / 40.0), abs=0.5)
    later = play(rows, c, seconds=2.3, controls=[dict(time=0.5, control=11, value=40)])
    assert np.allclose(full[:int(0.49 * SR)], later[:int(0.49 * SR)], atol=1e-7)

    # CC74 shifts brightness.
    dark = play([note(62, 85, length=0.8)], c, seconds=1.0, controls=[dict(time=0.0, control=74, value=8)])
    bright = play([note(62, 85, length=0.8)], c, seconds=1.0, controls=[dict(time=0.0, control=74, value=127)])
    assert centroid(bright[int(0.25 * SR):int(0.75 * SR)]) > centroid(dark[int(0.25 * SR):int(0.75 * SR)])

    # CC1 vibrato moves pitch noticeably relative to straight tone.
    c_no_g = copy.deepcopy(c)
    c_no_g.pop("gesture", None)
    c_no_g["tremor_cents"] = 0.0
    plain = play(rows, c_no_g, seconds=2.3)
    vib = play(rows, c_no_g, seconds=2.3, controls=[dict(time=0.0, control=1, value=127)])

    def track(x: np.ndarray) -> np.ndarray:
        hop, win = 480, 4096
        f0 = nay.frequency(p, c_no_g)
        out = []
        for k in range(int(0.45 * SR), int(1.75 * SR), hop):
            s = np.abs(np.fft.rfft(x[k:k + win] * np.hanning(win), 1 << 16))
            fr = np.fft.rfftfreq(1 << 16, 1.0 / SR)
            m = np.abs(fr - f0) < f0 * 0.06
            out.append(fr[m][np.argmax(s[m])])
        return 1200.0 * np.log2(np.asarray(out) / f0)

    assert np.std(track(vib)) > 2.5 * max(np.std(track(plain)), 1.0)


def test_slur_legato_vs_tongued_chiff_and_monophony():
    c = config("default")
    p = 65
    env = lambda a: np.array([db(a[k:k + 240]) for k in range(int(0.45 * SR), int(0.75 * SR), 240)])
    slur_rows = [note(p, length=0.62), note(p + 2, start=0.65)]
    held_rows = [note(p, length=0.58), note(p + 2, start=0.65)]
    tongued_rows = [note(p, length=0.45), note(p + 2, start=0.65)]

    slurred = play(slur_rows, c)
    held = play(held_rows, c, controls=[dict(time=0.0, control=68, value=127)])
    tongued = play(tongued_rows, c)
    assert env(slurred).min() > env(slurred).max() - 15.0
    assert env(held).min() > env(held).max() - 15.0
    assert env(tongued).min() < env(tongued).max() - 20.0

    # Slurred onset reduces rim-sigh chiff to ~30% vs full 100% on tongued onset.
    p_slur = nay.plan(slur_rows, 1.5, c)
    p_tong = nay.plan(tongued_rows, 1.5, c)
    idx2 = round(0.65 * SR)
    assert float(np.max(p_slur["chiff"][idx2:idx2 + 480])) < 0.35
    assert float(np.max(p_tong["chiff"][idx2:idx2 + 480])) > 0.90

    # Last onset owns the instrument; simultaneous notes raise ValueError.
    overlap = play([note(62, length=1.0), note(67, start=0.5, length=0.45)], c, seconds=1.4)
    assert abs(_pitch_err_cents(overlap, 0.65, 0.90, 67.0)) < 20.0
    with pytest.raises(ValueError, match="monophonic"):
        play([note(62), note(67)], c)


@pytest.mark.parametrize("preset", PRESETS)
def test_seed_determinism_release_decay_and_zero_dc(preset):
    c = config(preset)
    p = 64
    a = play([note(p, length=0.55)], c)
    b = play([note(p, length=0.55)], c)
    assert np.array_equal(a, b)
    c2 = copy.deepcopy(c)
    c2["seed"] += 1
    assert not np.array_equal(a, play([note(p, length=0.55)], c2))

    # Release tail decays cleanly to silence and carries negligible DC offset (Hann-windowed to avoid cycle truncation).
    off = round(0.60 * SR)
    assert db(a[off - SR // 10:off]) - db(a[off + int(0.32 * SR):off + int(0.42 * SR)]) > 35.0
    assert float(np.max(np.abs(a[-SR // 10:]))) < 1e-3
    steady = a[int(0.20 * SR):int(0.55 * SR)]
    w = np.hanning(len(steady))
    dc = abs(float(np.sum(w * steady) / np.sum(w)))
    assert dc < 1e-3 * float(np.sqrt(np.mean(steady ** 2)))


def test_kawala_and_default_presets_api_and_dispatcher(tmp_path):
    assert presets("nay") == ["default", "kawala"]

    # Kawala reaches down to C3 (MIDI 48) and differs timbrally from default nay on D4 (62).
    kaw_low, sr = api_render("nay", [Note(48, 0.05, 0.7, 80)], preset="kawala")
    assert sr == SR and np.isfinite(kaw_low).all()
    assert abs(_pitch_err_cents(kaw_low[:, 0], 0.25, 0.65, 48.0)) < 20.0

    nay_d4, _ = api_render("nay", [Note(62, 0.05, 0.65, 80)], preset="default")
    kaw_d4, _ = api_render("nay", [Note(62, 0.05, 0.65, 80)], preset="kawala")
    assert not np.array_equal(nay_d4, kaw_d4)

    # Inherited custom preset file resolves identically.
    own = tmp_path / "my_kawala.toml"
    own.write_text('inherits = "nay/kawala"\n')
    kaw_own, _ = api_render("nay", [Note(62, 0.05, 0.65, 80)], preset=own)
    assert np.array_equal(kaw_d4, kaw_own)

    # Renderer honors output_gain and rejects unknown [nay_model] keys.
    loud, _ = api_render("nay", [Note(62, 0.05, 0.4, 80)], settings={"nay_model": {"output_gain": 0.25}})
    assert np.isfinite(loud).all() and float(np.max(np.abs(loud))) > 0.0
    with pytest.raises(RuntimeError, match="unknown"):
        api_render("nay", [Note(62, 0.05, 0.3, 80)], settings={"nay_model": {"bogus_opt": 1}})

    # Instrumentation table registers nay as a model-only instrument with mix=(0.0, 0.15).
    midi = notes_to_midi([Note(62, 0.0, 0.5, 80)])
    bindings = resolve_instruments(midi, {"instruments": {"1": {"model": "nay"}}})
    b = bindings[0]
    assert b.instrument == "nay" and b.model == "nay" and b.gain_db == 0.0 and b.pan == pytest.approx(0.15)
    with pytest.raises(ValueError, match="physical model"):
        resolve_instruments(midi, {"instruments": {"1": "nay"}})


def test_load_config_validation(tmp_path):
    base = config("default")
    for patch, msg in [
        ({"sample_rate": 44100}, "48 kHz"),
        ({"seed": -1}, "seed"),
        ({"seed": True}, "seed"),
        ({"compass": [50, True]}, "compass"),
        ({"compass": [70, 60]}, "compass"),
        ({"tuning_cents": [0.0, 0.0]}, "tuning_cents"),
        ({"register_breaks": [80, 70]}, "register_breaks"),
        ({"register_pressure": [1.0, 0.0, 1.0]}, "register_pressure"),
        ({"pressure": [1.0, 0.5]}, "pressure"),
        ({"formant1": [500.0, 3.0]}, "formant1"),
        ({"loss_gain": 0.999}, "loss_gain"),
        ({"bore_bleed": 0.8}, "bore_bleed"),
        ({"half_hole_auto": 1.5}, "half_hole"),
        ({"edge1_q": 0.0}, "edge1_q"),
        ({"extra_key": 1}, "extra"),
        ({"gesture": {"unknown_knob": 0.5}}, "unknown nay gesture"),
        ({"gesture": {"attack_curve": 0.1}}, "gesture.attack_curve"),
    ]:
        bad = copy.deepcopy(base)
        bad.update(patch)
        p = tmp_path / "bad.toml"
        p.write_text(tomli_w.dumps(bad))
        with pytest.raises(ValueError, match=msg):
            nay.load_config(p)

    with pytest.raises(ValueError, match="positive"):
        nay.plan([], 0.0, base)
