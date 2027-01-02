"""Egyptian mizmar (conical shawm) and arghul (dual-pipe cylindrical drone): physics, maqam, CCs, and API."""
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
from soundbench.scripts.models import maqam, mizmar
from soundbench.scripts.models.chamber_fit.features import note_features
from soundbench.scripts.models.mizmar_fit import measure_acoustic_note
from soundbench.scripts.paths import preset_path

SR = 48000
PRESETS = ("default", "arghul")


def config(preset: str = "default") -> dict:
    return mizmar.load_config(path=preset_path("mizmar", preset))


def note(pitch: int, velocity: int = 82, start: float = 0.05, length: float = 0.7) -> dict:
    return dict(time=start, off=start + length, pitch=pitch, velocity=velocity)


def play(rows, c, seconds=None, controls=(), bends=(), tuning=None, details=False):
    seconds = seconds or (max(r["off"] for r in rows) + c["tail_seconds"])
    return mizmar.render(rows, seconds, c, controls=controls, bends=bends, tuning=tuning, details=details)


def db(x: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12))


def centroid(x: np.ndarray) -> float:
    s = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    return float(np.sum(f * s) / max(np.sum(s), 1e-20))


def _make_midi(events: list[tuple[int, mido.Message]]) -> mido.MidiFile:
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack([
        mido.MetaMessage("track_name", name="mizmar"),
        mido.MetaMessage("set_tempo", tempo=500_000, time=0),
    ])
    last = 0
    for tick, msg in sorted(events, key=lambda item: item[0]):
        track.append(msg.copy(time=tick - last))
        last = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    midi.tracks.append(track)
    return midi


def _pitch_err_cents(audio: np.ndarray, t0: float, t1: float, target_pitch: float, *, is_cyl: bool = False) -> float:
    target_hz = 440.0 * (2.0 ** ((target_pitch - 69.0) / 12.0))
    seg = audio[round(t0 * SR):round(t1 * SR)]
    meas = measure_acoustic_note(seg, seg, target_hz, SR, is_cylindrical=is_cyl)
    assert meas is not None, f"failed to measure pitch near MIDI {target_pitch} ({target_hz:.1f} Hz)"
    return 1200.0 * math.log2(meas["f0"] / target_hz)


@pytest.mark.parametrize("preset", PRESETS)
def test_every_note_speaks_in_tune_at_every_dynamic(preset):
    c = config(preset)
    c_mel = copy.deepcopy(c)
    c_mel["drone_gain"] = 0.0
    low, high = c["compass"]
    bad = []
    for pitch in range(low, high + 1):
        for velocity in (32, 76, 112):
            audio = play([note(pitch, velocity, length=0.80)], c_mel, seconds=1.0)
            feat = note_features(audio, SR, 440.0 * (2.0 ** ((pitch - 69.0) / 12.0)))
            if feat is None or abs(feat["cents"]) > 20.0 or float(np.max(np.abs(audio))) >= 1.0:
                bad.append((pitch, velocity, feat and round(feat["cents"], 1)))
    assert not bad, f"mizmar/{preset} notes off pitch, silent, or clipping: {bad}"


def test_conical_mizmar_vs_cylindrical_arghul_harmonic_physics():
    # Conical double-reed mizmar produces a complete harmonic series (strong even + odd partials);
    # cylindrical single-reed arghul emphasizes odd harmonics (higher odd-to-even ratio).
    c_miz = config("default")
    c_arg = config("arghul")
    c_arg_mel = copy.deepcopy(c_arg)
    c_arg_mel["drone_gain"] = 0.0
    c_arg_mel["reed_asym"] = 0.0  # pure cylindrical bore odd-harmonic physics check

    pitch = 62  # D4
    f0 = 440.0 * (2.0 ** ((pitch - 69.0) / 12.0))
    win = slice(round(0.25 * SR), round(0.72 * SR))

    y_miz = play([note(pitch, 86, length=0.8)], c_miz, seconds=1.0)
    y_arg = play([note(pitch, 86, length=0.8)], c_arg_mel, seconds=1.0)

    m_miz = measure_acoustic_note(y_miz, y_miz[win], f0, SR, is_cylindrical=False)
    m_arg = measure_acoustic_note(y_arg, y_arg[win], f0, SR, is_cylindrical=True)
    assert m_miz is not None and m_arg is not None
    # Cylindrical bore exhibits stronger odd-to-even harmonic dominance than conical bore.
    assert m_arg["odd_even_db"] > m_miz["odd_even_db"] + 3.0
    assert m_arg["odd_even_db"] > 4.0


def test_arghul_continuous_drone_cc20_gate_cc21_pitch_and_coupling():
    c = config("arghul")
    assert c["drone_gain"] > 0.0 and c["bore_type"] == "cylindrical"

    # Two notes separated by a 0.35s rest: melody stops during rest, drone sustains continuously!
    rows = [note(62, 84, start=0.05, length=0.50), note(65, 84, start=0.90, length=0.50)]
    y_full, det = play(rows, c, seconds=1.8, details=True)
    assert np.isfinite(y_full).all() and float(np.max(np.abs(y_full))) < 1.0

    rest_win = slice(round(0.68 * SR), round(0.84 * SR))
    assert db(det["drone"][rest_win]) > db(det["melody"][rest_win]) + 12.0
    # Drone pitch matches configured drone_midi (D3 = 50) within 15 cents.
    assert abs(_pitch_err_cents(det["drone"], 0.25, 0.85, float(c["drone_midi"]), is_cyl=True)) < 15.0

    # CC20 = 0 silences the drone; CC20 = 64 lowers drone level smoothly without killing oscillation.
    _, det_off = play(rows, c, seconds=1.8, controls=[dict(time=0.0, control=20, value=0)], details=True)
    _, det_half = play(rows, c, seconds=1.8, controls=[dict(time=0.0, control=20, value=64)], details=True)
    assert float(np.max(np.abs(det_off["drone"]))) < 1e-4
    drop_db = db(det["drone"][rest_win]) - db(det_half["drone"][rest_win])
    assert 4.0 < drop_db < 8.5

    # CC21 retunes the drone pipe dynamically to G2 (MIDI 43) and C3 (MIDI 48).
    for target_midi in (43, 48):
        _, det_p = play([note(62, 84, start=0.05, length=0.85)], c, seconds=1.1,
                        controls=[dict(time=0.0, control=21, value=target_midi)], details=True)
        assert abs(_pitch_err_cents(det_p["drone"], 0.28, 0.82, float(target_midi), is_cyl=True)) < 15.0

    # Invalid CC21 outside 36..72 raises ValueError.
    with pytest.raises(ValueError, match="CC21"):
        play([note(62)], c, controls=[dict(time=0.0, control=21, value=24)])


@pytest.mark.parametrize("preset", PRESETS)
def test_louder_is_brighter(preset):
    c = copy.deepcopy(config(preset))
    c["drone_gain"] = 0.0
    low, high = c["compass"]
    for pitch in (low + 5, (low + high) // 2):
        soft, loud = (
            play([note(pitch, v, length=0.85)], c, seconds=1.05)[int(0.30 * SR):int(0.78 * SR)]
            for v in (32, 112)
        )
        assert db(loud) > db(soft) + 3.5
        assert centroid(loud) > centroid(soft)


def test_circular_breathing_legato_repeat_cut_and_phrase_break():
    c = config("default")
    assert c["circular_breathing"] is True
    gap_s = float(c["circular_gap_s"])

    # Short gap (<= circular_gap_s) bridges smoothly without breath dropout.
    leg_rows = [note(62, 84, start=0.05, length=0.50), note(65, 84, start=0.55 + 0.5 * gap_s, length=0.50)]
    y_leg = play(leg_rows, c, seconds=1.5)
    t_mid = 0.55 + 0.25 * gap_s
    mid_win = slice(round((t_mid - 0.01) * SR), round((t_mid + 0.01) * SR))
    ref_win = slice(round(0.30 * SR), round(0.45 * SR))
    assert db(y_leg[mid_win]) > db(y_leg[ref_win]) - 12.0

    # Large phrase gap (> circular_gap_s + release_s) drops cleanly to a breath break and re-scoops.
    sep_rows = [note(62, 84, start=0.05, length=0.45), note(65, 84, start=0.85, length=0.45)]
    y_sep = play(sep_rows, c, seconds=1.6)
    break_win = slice(round(0.68 * SR), round(0.80 * SR))
    assert db(y_sep[break_win]) < db(y_sep[ref_win]) - 22.0

    # Repeated note under circular breathing inserts a quick upper folk grace cut (`repeat_cut_ms`).
    rep_rows = [note(64, 84, start=0.05, length=0.45), note(64, 84, start=0.50 + 0.3 * gap_s, length=0.50)]
    lanes = mizmar.plan(rep_rows, 1.3, c)
    i_rep = round((0.50 + 0.3 * gap_s) * SR)
    f_e4 = mizmar.note_frequency(64, c)
    assert float(np.max(lanes["note_hz"][i_rep:i_rep + round(0.03 * SR)])) > f_e4 * 1.05


@pytest.mark.parametrize("preset", PRESETS)
def test_maqam_hijaz_bayati_rast_traditional_and_tonic_drone(preset):
    is_cyl = preset == "arghul"
    # Bayati on D: E4 (64) -> E-half-flat (-50c); traditional -> -60c.
    audio_b, sr = api_render(
        "mizmar", [Note(64, 0.05, 0.80, 84)], preset=preset,
        settings={"mizmar_model": {"maqam": "bayati", "tonic": "D", "drone_gain": 0.0}},
    )
    assert sr == SR and abs(_pitch_err_cents(audio_b[:, 0], 0.25, 0.75, 63.5, is_cyl=is_cyl)) < 15.0

    audio_bt, _ = api_render(
        "mizmar", [Note(64, 0.05, 0.80, 84)], preset=preset,
        settings={"mizmar_model": {"maqam": "bayati", "tonic": "D", "nuance": "traditional", "drone_gain": 0.0}},
    )
    assert abs(_pitch_err_cents(audio_bt[:, 0], 0.25, 0.75, 63.4, is_cyl=is_cyl)) < 15.0

    # Hijaz on D: B4 (71) -> B-half-flat (-50c in 24tet); traditional narrows Eb4 (+15c) and F#4 (-15c).
    audio_h, _ = api_render(
        "mizmar", [Note(71, 0.05, 0.80, 84)], preset=preset,
        settings={"mizmar_model": {"maqam": "hijaz", "tonic": "D", "drone_gain": 0.0}},
    )
    assert abs(_pitch_err_cents(audio_h[:, 0], 0.25, 0.75, 70.5, is_cyl=is_cyl)) < 15.0

    audio_ht, _ = api_render(
        "mizmar", [Note(66, 0.05, 0.80, 84)], preset=preset,
        settings={"mizmar_model": {"maqam": "hijaz", "tonic": "D", "nuance": "traditional", "drone_gain": 0.0}},
    )
    assert abs(_pitch_err_cents(audio_ht[:, 0], 0.25, 0.75, 65.85, is_cyl=is_cyl)) < 15.0

    # Arghul `drone_midi = "tonic"` locks drone to tonic octave (G3 = 55 for tonic = "G").
    if preset == "arghul":
        c_g = copy.deepcopy(config("arghul"))
        c_g["drone_midi"] = "tonic"
        tun_g = maqam.parse_tuning({"maqam": "hijaz", "tonic": "G"})
        _, det = play([note(67, 84, length=0.80)], c_g, seconds=1.1, tuning=tun_g, details=True)
        assert abs(_pitch_err_cents(det["drone"], 0.28, 0.78, 55.0, is_cyl=True)) < 15.0


def test_pitchwheel_200c_persistence_strict_end_midnote_and_channel_isolation():
    midi = _make_midi([
        (0, mido.Message("pitchwheel", channel=0, pitch=-2048)),             # -50c
        (48, mido.Message("note_on", channel=0, note=64, velocity=84)),      # 0.05s
        (768, mido.Message("note_off", channel=0, note=64)),                 # 0.80s
        # Persistent -50c on note 2 without re-sending pitchwheel
        (816, mido.Message("note_on", channel=0, note=64, velocity=84)),     # 0.85s
        (1536, mido.Message("note_off", channel=0, note=64)),                # 1.60s
        # Reset landing right at note 2 off (1.60s) must NOT chirp note 2 release; belongs to note 3
        (1536, mido.Message("pitchwheel", channel=0, pitch=0)),
        (1584, mido.Message("note_on", channel=0, note=65, velocity=84)),    # 1.65s
        (2064, mido.Message("pitchwheel", channel=0, pitch=2048)),           # 2.15s (+50c mid-note)
        (2688, mido.Message("note_off", channel=0, note=65)),                # 2.80s
        # Full-scale +200c bend (+8191) on G4 -> A4
        (2736, mido.Message("pitchwheel", channel=0, pitch=8191)),           # 2.85s
        (2784, mido.Message("note_on", channel=0, note=67, velocity=84)),    # 2.90s
        (3552, mido.Message("note_off", channel=0, note=67)),                # 3.70s
    ])
    audio, sr = api_render("mizmar", midi=midi)
    assert sr == SR and np.isfinite(audio).all()
    mono = audio[:, 0]
    assert abs(_pitch_err_cents(mono, 0.25, 0.72, 63.5)) < 15.0
    assert abs(_pitch_err_cents(mono, 1.05, 1.52, 63.5)) < 15.0
    assert abs(_pitch_err_cents(mono, 1.80, 2.08, 65.0)) < 15.0
    assert abs(_pitch_err_cents(mono, 2.35, 2.72, 65.5)) < 15.0
    assert abs(_pitch_err_cents(mono, 3.12, 3.60, 69.0)) < 20.0

    # Strict `< end_s`: reset landing exactly at note-off does not alter bend_cents during release.
    c = config("default")
    lanes = mizmar.plan([note(64, 84, start=0.05, length=0.70)], 1.1, c,
                        bends={0: [(0.0, -50.0), (0.75, 0.0)]})
    assert float(lanes["bend_cents"][round(0.80 * SR)]) == pytest.approx(-50.0, abs=0.5)

    # Channel 0 pitchwheel must not leak onto channel 1.
    rows = [
        dict(time=0.05, off=0.65, pitch=64, velocity=84, channel=0),
        dict(time=0.80, off=1.45, pitch=64, velocity=84, channel=1),
    ]
    y_ch = mizmar.render(rows, 1.7, c, bends={0: [(0.0, -50.0)]})
    assert abs(_pitch_err_cents(y_ch, 0.22, 0.58, 63.5)) < 15.0
    assert abs(_pitch_err_cents(y_ch, 0.98, 1.38, 64.0)) < 15.0

    # LilyPond repeated quarter-tone (`eqf' -> eqf'`): same-timestamp reset (0) followed by (-2048)
    # must preserve MIDI event order and keep the repeated note at -50c (both MIDI and flat bends).
    midi_rep = _make_midi([
        (0, mido.Message("pitchwheel", channel=0, pitch=-2048)),
        (48, mido.Message("note_on", channel=0, note=64, velocity=84)),
        (768, mido.Message("note_off", channel=0, note=64)),
        (768, mido.Message("pitchwheel", channel=0, pitch=0)),
        (768, mido.Message("pitchwheel", channel=0, pitch=-2048)),
        (768, mido.Message("note_on", channel=0, note=64, velocity=84)),
        (1488, mido.Message("note_off", channel=0, note=64)),
    ])
    y_rep, _ = api_render("mizmar", midi=midi_rep)
    assert abs(_pitch_err_cents(y_rep[:, 0], 0.22, 0.72, 63.5)) < 15.0
    assert abs(_pitch_err_cents(y_rep[:, 0], 1.00, 1.48, 63.5)) < 15.0

    y_flat = mizmar.render(
        [note(64, 84, start=0.05, length=0.70), note(64, 84, start=0.80, length=0.70)],
        1.8, c, bends=[(0.0, -50.0), (0.80, 0.0), (0.80, -50.0)],
    )
    assert abs(_pitch_err_cents(y_flat, 0.22, 0.68, 63.5)) < 15.0
    assert abs(_pitch_err_cents(y_flat, 1.00, 1.42, 63.5)) < 15.0


def test_midi_controls_cc2_cc11_cc74_cc1_and_monophony():
    c = config("default")
    rows = [note(64, 78, length=1.8)]

    # CC2 crescendo raises both level and brightness.
    swell = [dict(time=float(t), control=2, value=int(58 + (127 - 58) * t / 1.8))
             for t in np.arange(0.0, 1.85, 0.05)]
    a = play(rows, c, seconds=2.2, controls=swell)
    early, late = a[int(0.30 * SR):int(0.58 * SR)], a[int(1.45 * SR):int(1.75 * SR)]
    assert db(late) > db(early) + 2.0
    assert centroid(late) > centroid(early)

    # CC11 scales output linearly and stays causal.
    full = play(rows, c, seconds=2.2)
    quiet = play(rows, c, seconds=2.2, controls=[dict(time=0.0, control=11, value=40)])
    assert db(full[SR:int(1.7 * SR)]) - db(quiet[SR:int(1.7 * SR)]) == pytest.approx(20.0 * np.log10(127.0 / 40.0), abs=0.5)
    later = play(rows, c, seconds=2.2, controls=[dict(time=0.5, control=11, value=40)])
    assert np.allclose(full[:int(0.49 * SR)], later[:int(0.49 * SR)], atol=1e-7)

    # CC74 shifts spectral brightness cleanly.
    dark = play([note(62, 84, length=0.8)], c, seconds=1.0, controls=[dict(time=0.0, control=74, value=8)])
    bright = play([note(62, 84, length=0.8)], c, seconds=1.0, controls=[dict(time=0.0, control=74, value=127)])
    assert centroid(bright[int(0.25 * SR):int(0.75 * SR)]) > centroid(dark[int(0.25 * SR):int(0.75 * SR)])

    # CC1 vibrato increases pitch excursion relative to straight tone.
    c_steady = copy.deepcopy(c)
    c_steady["wobble_cents"] = 0.0
    c_steady["tremor_cents"] = 0.0
    c_steady["scoop_cents"] = 0.0
    plain = play(rows, c_steady, seconds=2.2)
    vib = play(rows, c_steady, seconds=2.2, controls=[dict(time=0.0, control=1, value=127)])

    def track(x: np.ndarray) -> np.ndarray:
        hop, win = 480, 4096
        f0 = mizmar.note_frequency(64, c_steady)
        out = []
        for k in range(int(0.35 * SR), int(1.65 * SR), hop):
            s = np.abs(np.fft.rfft(x[k:k + win] * np.hanning(win), 1 << 16))
            fr = np.fft.rfftfreq(1 << 16, 1.0 / SR)
            m = np.abs(fr - f0) < f0 * 0.06
            out.append(fr[m][np.argmax(s[m])])
        return 1200.0 * np.log2(np.asarray(out) / f0)

    assert np.std(track(vib)) > 2.5 * max(np.std(track(plain)), 1.0)

    # Monophony: simultaneous onsets fail; overlapping note takes over.
    overlap = play([note(62, length=1.0), note(67, start=0.45, length=0.50)], c, seconds=1.4)
    assert abs(_pitch_err_cents(overlap, 0.62, 0.88, 67.0)) < 20.0
    with pytest.raises(ValueError, match="monophonic"):
        play([note(62), note(67)], c)


@pytest.mark.parametrize("preset", PRESETS)
def test_seed_determinism_release_decay_and_hann_zero_dc(preset):
    c = config(preset)
    a = play([note(64, length=0.55)], c)
    b = play([note(64, length=0.55)], c)
    assert np.array_equal(a, b)
    c2 = copy.deepcopy(c)
    c2["seed"] += 1
    assert not np.array_equal(a, play([note(64, length=0.55)], c2))

    # Release tail decays cleanly to silence and Hann-windowed steady tone has negligible DC.
    off = round(0.60 * SR)
    assert db(a[off - SR // 10:off]) - db(a[off + int(0.45 * SR):off + int(0.55 * SR)]) > 35.0
    assert float(np.max(np.abs(a[-SR // 10:]))) < 1e-3
    steady = a[int(0.22 * SR):int(0.55 * SR)]
    w = np.hanning(len(steady))
    dc = abs(float(np.sum(w * steady) / np.sum(w)))
    assert dc < 1e-3 * float(np.sqrt(np.mean(steady ** 2)))


def test_presets_api_overrides_and_dispatcher(tmp_path):
    assert presets("mizmar") == ["default", "arghul"]

    miz_d4, sr = api_render("mizmar", [Note(62, 0.05, 0.65, 84)], preset="default")
    arg_d4, _ = api_render("mizmar", [Note(62, 0.05, 0.65, 84)], preset="arghul")
    assert sr == SR and np.isfinite(miz_d4).all() and np.isfinite(arg_d4).all()
    assert not np.array_equal(miz_d4, arg_d4)

    # Inherited custom preset file resolves identically.
    own = tmp_path / "my_arghul.toml"
    own.write_text('inherits = "mizmar/arghul"\n')
    arg_own, _ = api_render("mizmar", [Note(62, 0.05, 0.65, 84)], preset=own)
    assert np.array_equal(arg_d4, arg_own)

    # Renderer honors [mizmar_model] overrides and rejects unknown options.
    scaled, _ = api_render(
        "mizmar", [Note(62, 0.05, 0.45, 84)], preset="arghul",
        settings={"mizmar_model": {"output_gain": 0.2, "drone_midi": "C3", "drone_gain": 0.4}},
    )
    assert np.isfinite(scaled).all() and float(np.max(np.abs(scaled))) > 0.0
    with pytest.raises(RuntimeError, match="unknown"):
        api_render("mizmar", [Note(62, 0.05, 0.3, 84)], settings={"mizmar_model": {"bogus_opt": 1}})

    # Instrumentation table registers mizmar as model-only with mix=(0.0, 0.1).
    midi = notes_to_midi([Note(62, 0.0, 0.5, 84)])
    bindings = resolve_instruments(midi, {"instruments": {"1": {"model": "mizmar"}}})
    b = bindings[0]
    assert b.instrument == "mizmar" and b.model == "mizmar" and b.gain_db == 0.0 and b.pan == pytest.approx(0.1)
    with pytest.raises(ValueError, match="physical model"):
        resolve_instruments(midi, {"instruments": {"1": "mizmar"}})


def test_load_config_validation(tmp_path):
    base = config("default")
    for patch, msg in [
        ({"sample_rate": 44100}, "48 kHz"),
        ({"seed": -1}, "seed"),
        ({"seed": True}, "seed"),
        ({"bore_type": "oval"}, "bore_type"),
        ({"compass": [70, 60]}, "compass"),
        ({"pressure": [1.1, 0.6]}, "pressure"),
        ({"zeta": 1.2}, "zeta"),
        ({"drone_zeta": 0.02}, "drone_zeta"),
        ({"loss_pole": 0.99}, "loss_pole"),
        ({"refl_gain": 0.2}, "refl_gain"),
        ({"bell_hp_order": 3}, "bell_hp_order"),
        ({"formants": []}, "formants"),
        ({"circular_breathing": 1}, "circular_breathing"),
        ({"tuning_cents": [0.0, 0.0]}, "tuning_cents"),
        ({"drone_midi": 90}, "drone_midi"),
        ({"drone_coupling": 0.5}, "drone_coupling"),
        ({"extra_key": 1}, "key mismatch"),
    ]:
        bad = copy.deepcopy(base)
        bad.update(patch)
        p = tmp_path / "bad.toml"
        p.write_text(tomli_w.dumps(bad))
        with pytest.raises(ValueError, match=msg):
            mizmar.load_config(path=p)

    with pytest.raises(ValueError, match="positive"):
        mizmar.plan([], 0.0, base)
