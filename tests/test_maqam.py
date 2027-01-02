"""Tests for maqam/quarter-tone tuning, persistent MIDI pitchwheel helpers, and bowed-string wiring."""
from __future__ import annotations

import math

import mido
import numpy as np
import pytest

from soundbench import Note, render as api_render
from soundbench.scripts.fiddle_check import estimate_pitch
from soundbench.scripts.models import fiddle
from soundbench.scripts.models.maqam import (
    DEFAULT_BEND_RANGE,
    MaqamTuning,
    apply_maqam_to_pitch,
    bend_cents_at,
    list_maqamat,
    maqam_info,
    note_hz,
    note_offset_cents,
    note_pitch,
    parse_tonic,
    parse_tuning,
    pitch_curve_for_note,
    pitchwheel_cents,
    pitchwheel_semitones,
    read_pitchwheels,
    sample_pitch_curve,
)
from soundbench.scripts.perform import TempoMap
from soundbench.scripts.render_fiddle import schedule

EXPECTED_MAQAMAT = (
    "equal",
    "bayati",
    "rast",
    "hijaz",
    "saba",
    "sikah",
    "huzam",
    "nahawand",
    "kurd",
    "ajam",
    "nikriz",
    "hijaz-kar",
    "shawq-afza",
    "nubian-pentatonic",
    "nubian-minor",
)


def test_list_maqamat_and_metadata():
    names = list_maqamat()
    assert names == EXPECTED_MAQAMAT
    for name in names:
        info = maqam_info(name)
        assert info["name"] == name
        assert 0 <= info["default_tonic_pc"] <= 11
        assert len(info["degrees"]) >= 5
        assert info["description"]
    # Case/separator/alias normalization
    assert parse_tuning({"maqam": "Bayati"}).maqam == "bayati"
    assert parse_tuning({"maqam": "hijaz_kar"}).maqam == "hijaz-kar"
    assert parse_tuning({"maqam": "kumba"}).maqam == "nubian-pentatonic"
    assert parse_tuning({"maqam": "12tet"}).maqam == "equal"


def test_parse_tonic_formats():
    assert parse_tonic("C") == 0
    assert parse_tonic("D") == 2
    assert parse_tonic("Eb") == 3
    assert parse_tonic("d#") == 3
    assert parse_tonic("F#") == 6
    assert parse_tonic("G♭") == 6
    assert parse_tonic("Bb") == 10
    assert parse_tonic("B") == 11
    assert parse_tonic(7) == 7
    assert parse_tonic("7") == 7
    for bad in (-1, 12, True, "H", "E4", ""):
        with pytest.raises(ValueError):
            parse_tonic(bad)


def test_core_maqam_24tet_offsets():
    # Bayati on D: D, E-half-flat (-50c), F, G, A, Bb, C
    bayati_d = parse_tuning({"maqam": "bayati", "tonic": "D"})
    assert note_pitch(62, bayati_d) == pytest.approx(62.0)   # D4
    assert note_pitch(64, bayati_d) == pytest.approx(63.5)   # E4 -> E-half-flat
    assert note_pitch(65, bayati_d) == pytest.approx(65.0)   # F4
    assert note_pitch(67, bayati_d) == pytest.approx(67.0)   # G4
    assert note_pitch(69, bayati_d) == pytest.approx(69.0)   # A4
    assert note_pitch(70, bayati_d) == pytest.approx(70.0)   # Bb4
    assert note_pitch(72, bayati_d) == pytest.approx(72.0)   # C5
    assert note_hz(64, bayati_d) == pytest.approx(440.0 * 2 ** ((63.5 - 69.0) / 12.0))

    # Transposed Bayati on G: A -> A-half-flat (-50c)
    bayati_g = parse_tuning({"maqam": "bayati", "tonic": "G"})
    assert note_offset_cents(69, bayati_g) == pytest.approx(-50.0)
    assert note_offset_cents(64, bayati_g) == pytest.approx(0.0)

    # Rast on C: E -> E-half-flat (-50c), B -> B-half-flat (-50c), Bb stays 0c
    rast_c = parse_tuning({"maqam": "rast", "tonic": "C"})
    assert note_pitch(60, rast_c) == pytest.approx(60.0)
    assert note_pitch(64, rast_c) == pytest.approx(63.5)
    assert note_pitch(70, rast_c) == pytest.approx(70.0)     # Bb4 descending
    assert note_pitch(71, rast_c) == pytest.approx(70.5)     # B4 -> B-half-flat

    # Sikah on E matches Rast on C pitch collection (E-half-flat, B-half-flat)
    sikah_e = parse_tuning({"maqam": "sikah", "tonic": "E"})
    assert sikah_e.pc_cents == rast_c.pc_cents

    # Huzam on E: E-half-flat (-50c), B natural (0c for Hijaz on G)
    huzam_e = parse_tuning({"maqam": "huzam", "tonic": "E"})
    assert note_offset_cents(64, huzam_e) == pytest.approx(-50.0)
    assert note_offset_cents(71, huzam_e) == pytest.approx(0.0)

    # Saba on D: E-half-flat (-50c), Gb (66) unaltered in 24-TET
    saba_d = parse_tuning({"maqam": "saba", "tonic": "D"})
    assert note_offset_cents(64, saba_d) == pytest.approx(-50.0)
    assert note_offset_cents(66, saba_d) == pytest.approx(0.0)

    # Hijaz on D: B -> B-half-flat (-50c), Bb unaltered
    hijaz_d = parse_tuning({"maqam": "hijaz", "tonic": "D"})
    assert note_offset_cents(71, hijaz_d) == pytest.approx(-50.0)
    assert note_offset_cents(70, hijaz_d) == pytest.approx(0.0)

    # Nubian pentatonic & minor have 0c 24-TET defaults
    for scale in ("nubian-pentatonic", "nubian-minor", "nahawand", "kurd", "ajam", "nikriz", "hijaz-kar", "shawq-afza"):
        t = parse_tuning({"maqam": scale})
        assert t.is_equal


def test_traditional_nuances():
    bayati = parse_tuning({"maqam": "bayati", "tonic": "D", "nuance": "traditional"})
    assert note_offset_cents(64, bayati) == pytest.approx(-60.0)

    rast = parse_tuning({"maqam": "rast", "tonic": "C", "nuance": "traditional"})
    assert note_offset_cents(64, rast) == pytest.approx(-45.0)
    assert note_offset_cents(71, rast) == pytest.approx(-45.0)

    hijaz = parse_tuning({"maqam": "hijaz", "tonic": "D", "nuance": "traditional"})
    # Augmented 2nd Eb->F# narrowed from 300c to 270c
    assert note_offset_cents(63, hijaz) == pytest.approx(15.0)
    assert note_offset_cents(66, hijaz) == pytest.approx(-15.0)
    assert (note_pitch(66, hijaz) - note_pitch(63, hijaz)) * 100.0 == pytest.approx(270.0)

    saba = parse_tuning({"maqam": "saba", "tonic": "D", "nuance": "traditional"})
    assert note_offset_cents(64, saba) == pytest.approx(-60.0)
    assert note_offset_cents(66, saba) == pytest.approx(-15.0)

    nubian = parse_tuning({"maqam": "nubian-pentatonic", "tonic": "C", "nuance": "traditional"})
    assert note_offset_cents(64, nubian) == pytest.approx(-12.0)
    assert note_offset_cents(67, nubian) == pytest.approx(2.0)


def test_tuning_cents_overrides():
    # Dict with pitch-class names, integer pitch classes, and specific MIDI notes
    t = parse_tuning({
        "maqam": "rast",
        "tonic": "C",
        "tuning_cents": {"E": -40.0, "71": -35.0, "D4": 5.0},
    })
    assert note_offset_cents(64, t) == pytest.approx(-40.0)
    assert note_offset_cents(76, t) == pytest.approx(-40.0)
    assert note_offset_cents(71, t) == pytest.approx(-35.0)   # B4 note override
    assert note_offset_cents(59, t) == pytest.approx(-50.0)   # B3 keeps Rast pitch-class offset
    assert note_offset_cents(62, t) == pytest.approx(5.0)     # D4 note override
    assert note_offset_cents(74, t) == pytest.approx(0.0)     # D5 unaffected

    # 12-element cent list (C..B)
    cents12 = [0, 0, 0, 0, -50, 0, 0, 0, 0, 0, 0, -50]
    t12 = parse_tuning({"tuning_cents": cents12})
    assert note_pitch(64, t12) == pytest.approx(63.5)
    assert note_pitch(71, t12) == pytest.approx(70.5)
    assert note_pitch(60, t12) == pytest.approx(60.0)


def test_pitchwheel_and_apply_maqam_to_pitch():
    assert DEFAULT_BEND_RANGE == 2.0
    # LilyPond \include "arabic.ly" contract: +/-8192 = +/-200c, -2048 = -50c
    assert pitchwheel_cents(-2048) == pytest.approx(-50.0)
    assert pitchwheel_cents(2048) == pytest.approx(50.0)
    assert pitchwheel_semitones(-8192) == pytest.approx(-2.0)

    eq = parse_tuning()
    assert note_pitch(64, eq, pitchwheel=-2048) == pytest.approx(63.5)
    assert note_pitch(64, eq, pitchwheel=2048) == pytest.approx(64.5)

    # Custom bend_range and additive composition with maqam
    bayati = parse_tuning({"maqam": "bayati", "tonic": "D", "bend_range": 4.0})
    assert note_pitch(64, bayati, pitchwheel=-2048) == pytest.approx(62.5)  # -0.5 maqam - 1.0 wheel

    # Scalar and array apply_maqam_to_pitch
    assert apply_maqam_to_pitch(64, parse_tuning({"maqam": "bayati", "tonic": "D"})) == pytest.approx(63.5)
    arr = apply_maqam_to_pitch(np.array([62, 64, 65]), parse_tuning({"maqam": "bayati", "tonic": "D"}))
    np.testing.assert_allclose(arr, [62.0, 63.5, 65.0])
    bent = apply_maqam_to_pitch(64, eq, pitchwheel=np.array([0, -2048, -4096]))
    np.testing.assert_allclose(bent, [64.0, 63.5, 63.0])


def test_persistent_pitchwheel_reader_and_curve_sampling():
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack([
        mido.MetaMessage("set_tempo", tempo=500_000, time=0),
        mido.Message("pitchwheel", channel=0, pitch=-2048, time=0),      # t=0.0: -50c
        mido.Message("note_on", channel=0, note=64, velocity=80, time=0),
        mido.Message("note_off", channel=0, note=64, time=480),          # t=0.5
        # Second consecutive quarter-tone note with NO new pitchwheel: must persist -50c
        mido.Message("note_on", channel=0, note=64, velocity=80, time=0),
        mido.Message("note_off", channel=0, note=64, time=480),          # t=1.0
        # Reset at t=1.0 belongs to note 3 (F4), NOT note 2's release
        mido.Message("pitchwheel", channel=0, pitch=0, time=0),
        mido.Message("note_on", channel=0, note=65, velocity=80, time=0),
        mido.Message("pitchwheel", channel=0, pitch=2048, time=240),     # t=1.25 mid-note +50c
        mido.Message("note_off", channel=0, note=65, time=240),          # t=1.5
    ])
    midi.tracks.append(track)
    tempo = TempoMap(midi)
    bends = read_pitchwheels(track, tempo)
    assert bend_cents_at(bends[0], 0.0) == pytest.approx(-50.0)
    assert bend_cents_at(bends[0], 0.5) == pytest.approx(-50.0)
    assert bend_cents_at(bends[0], 1.0) == pytest.approx(0.0)

    c1 = pitch_curve_for_note(64, 0.0, 0.5, bends[0])
    c2 = pitch_curve_for_note(64, 0.5, 1.0, bends[0])
    c3 = pitch_curve_for_note(65, 1.0, 1.5, bends[0])
    assert c1 == [(0.0, pytest.approx(63.5))]
    assert c2 == [(0.0, pytest.approx(63.5))]
    assert len(c3) == 2 and c3[0] == (0.0, pytest.approx(65.0)) and c3[1] == (0.25, pytest.approx(65.5))

    t_grid = np.array([0.0, 0.1, 0.25, 0.252, 0.3])
    step = sample_pitch_curve(c3, t_grid, smooth_ms=0.0)
    np.testing.assert_allclose(step, [65.0, 65.0, 65.5, 65.5, 65.5])
    smooth = sample_pitch_curve(c3, t_grid, smooth_ms=4.0)
    assert smooth[0] == pytest.approx(65.0)
    assert 65.0 < smooth[3] < 65.5
    assert smooth[4] == pytest.approx(65.5)


def test_validation_rejects_bad_tuning_options():
    for bad in (
        {"maqam": "unknown-scale"},
        {"tonic": "Z"},
        {"nuance": "pythagorean"},
        {"bend_range": 0},
        {"bend_range": 30},
        {"bend_range": float("nan")},
        {"tuning_cents": [0] * 11},
        {"tuning_cents": {"E": float("inf")}},
        {"tuning_cents": {"E": 2000}},
        {"tuning_cents": {"bad_key": -50}},
    ):
        with pytest.raises(ValueError):
            parse_tuning(bad)


def _make_pitchwheel_midi(events):
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack([
        mido.MetaMessage("track_name", name="kamanja"),
        mido.MetaMessage("set_tempo", tempo=500_000, time=0),
    ])
    last = 0
    for tick, msg in events:
        track.append(msg.copy(time=tick - last))
        last = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    midi.tracks.append(track)
    return midi


@pytest.mark.parametrize("model", ["fiddle", "viola"])
def test_bowed_maqam_bayati_and_rast_audio_pitch(model):
    # Bayati on D: E4 (64) must sound at E-half-flat (-50c = 63.5)
    audio, sr = api_render(
        model,
        [Note(64, 0.0, 0.9, 90)],
        controls=[(0.0, 1, 0)],  # vibrato off
        settings={f"{model}_model": {"maqam": "bayati", "tonic": "D"}},
    )
    y = audio[int(0.25 * sr):int(0.75 * sr), 0]
    target = 440.0 * 2 ** ((63.5 - 69.0) / 12.0)
    cents_err = 1200.0 * math.log2(estimate_pitch(y, target) / target)
    assert abs(cents_err) < 10.0

    # Rast on C: B4 (71) -> B-half-flat (70.5), while Bb4 (70) stays 70.0
    for midi_note, expected_pitch in ((71, 70.5), (70, 70.0)):
        audio_r, _ = api_render(
            model,
            [Note(midi_note, 0.0, 0.9, 90)],
            controls=[(0.0, 1, 0)],
            settings={f"{model}_model": {"maqam": "rast", "tonic": "C"}},
        )
        yr = audio_r[int(0.25 * sr):int(0.75 * sr), 0]
        target_r = 440.0 * 2 ** ((expected_pitch - 69.0) / 12.0)
        assert abs(1200.0 * math.log2(estimate_pitch(yr, target_r) / target_r)) < 10.0


@pytest.mark.parametrize("model, low_open", [("fiddle", 55), ("viola", 48)])
def test_bowed_lilypond_pitchwheel_persistence_glide_and_open_string_guard(model, low_open):
    # Two consecutive quarter-tone notes (-2048 = -50c) with persistent wheel,
    # then reset (0) and mid-note bend (+2048 = +50c), plus -50c on lowest open string.
    midi = _make_pitchwheel_midi([
        (0, mido.Message("control_change", channel=0, control=1, value=0)),
        (0, mido.Message("pitchwheel", channel=0, pitch=-2048)),
        (0, mido.Message("note_on", channel=0, note=64, velocity=90)),
        (768, mido.Message("note_off", channel=0, note=64)),      # 0.8s
        # Persistent -50c on second note without re-sending pitchwheel
        (768, mido.Message("note_on", channel=0, note=64, velocity=90)),
        (1536, mido.Message("note_off", channel=0, note=64)),     # 1.6s
        # Reset to 0, then mid-note bend to +50c at 2.1s
        (1536, mido.Message("pitchwheel", channel=0, pitch=0)),
        (1536, mido.Message("note_on", channel=0, note=65, velocity=90)),
        (2016, mido.Message("pitchwheel", channel=0, pitch=2048)),  # 2.1s
        (2688, mido.Message("note_off", channel=0, note=65)),       # 2.8s
        # Negative quarter-tone bend below lowest open string must not crash assign_string
        (2784, mido.Message("pitchwheel", channel=0, pitch=-2048)),
        (2784, mido.Message("note_on", channel=0, note=low_open, velocity=90)),
        (3456, mido.Message("note_off", channel=0, note=low_open)),
    ])
    audio, sr = api_render(model, midi=midi)
    assert np.isfinite(audio).all() and np.max(np.abs(audio)) < 0.98

    # Note 1 & Note 2 both at E-half-flat (63.5)
    t_ehf = 440.0 * 2 ** ((63.5 - 69.0) / 12.0)
    for t0, t1 in ((0.25, 0.65), (1.05, 1.45)):
        seg = audio[int(t0 * sr):int(t1 * sr), 0]
        assert abs(1200.0 * math.log2(estimate_pitch(seg, t_ehf) / t_ehf)) < 12.0

    # Note 3 starts at F4 (65.0), then bends up to F4-half-sharp (65.5)
    t_f = 440.0 * 2 ** ((65.0 - 69.0) / 12.0)
    t_fhs = 440.0 * 2 ** ((65.5 - 69.0) / 12.0)
    seg_early = audio[int(1.75 * sr):int(2.02 * sr), 0]
    seg_late = audio[int(2.30 * sr):int(2.70 * sr), 0]
    assert abs(1200.0 * math.log2(estimate_pitch(seg_early, t_f) / t_f)) < 12.0
    assert abs(1200.0 * math.log2(estimate_pitch(seg_late, t_fhs) / t_fhs)) < 12.0

    # Lowest open string bent -50c sounds cleanly at low_open - 0.5
    t_low = 440.0 * 2 ** (((low_open - 0.5) - 69.0) / 12.0)
    seg_low = audio[int(3.10 * sr):int(3.50 * sr), 0]
    assert abs(1200.0 * math.log2(estimate_pitch(seg_low, t_low) / t_low)) < 15.0


def test_fiddle_bend_is_block_boundary_invariant():
    c = fiddle.load_config()
    rows = [dict(time=0.0, off=0.6, pitch=64.0, bend=-0.5, velocity=90, vibrato=0,
                 controls=[(0.2, "bend", 0.5), (0.4, "bend", -0.25)])]
    whole = fiddle.render(rows, 0.8, config=c, channels=1, block_seconds=2.0)
    split = fiddle.render(rows, 0.8, config=c, channels=1, block_seconds=0.017)
    np.testing.assert_allclose(split, whole, atol=1e-12)


def test_fiddle_schedule_composes_maqam_and_pitchwheel():
    c = fiddle.load_config()
    midi = _make_pitchwheel_midi([
        (0, mido.Message("pitchwheel", channel=0, pitch=2048)),  # +0.5 st
        (0, mido.Message("note_on", channel=0, note=64, velocity=90)),
        (480, mido.Message("note_off", channel=0, note=64)),
    ])
    rows, _ = schedule(midi, {"fiddle_model": {"maqam": "bayati", "tonic": "D"}}, [0], c)
    assert rows[0]["pitch"] == pytest.approx(63.5)
    assert rows[0]["bend"] == pytest.approx(0.5)
