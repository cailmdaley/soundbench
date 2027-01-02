"""Regression tests for MIDI pitchwheel persistence, open-string negative bends, and model options."""
import mido
import numpy as np
import pytest

from soundbench.scripts.models import electric_bass, electric_guitar, folk_strings
from soundbench.scripts import render_electric_bass, render_electric_guitar, render_folk_strings, render_shaken_struck


def _midi_with(msgs, name="part"):
    m = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    m.tracks.append(tr)
    tr.append(mido.MetaMessage("track_name", name=name))
    tr.append(mido.MetaMessage("set_tempo", tempo=500000))
    for msg in msgs:
        tr.append(msg)
    return m


def test_electric_guitar_persistent_pitchwheel_before_and_across_notes():
    cfg = electric_guitar.load_config()
    # -50 cents quarter-tone flat on ±2-semitone wheel -> pitch = -2048
    m = _midi_with([
        mido.Message("pitchwheel", pitch=-2048, time=0),
        mido.Message("note_on", note=62, velocity=90, time=100),
        mido.Message("note_off", note=62, velocity=0, time=380),
        # Second note inherits the held pitchwheel without a repeated message
        mido.Message("note_on", note=64, velocity=85, time=100),
        mido.Message("note_off", note=64, velocity=0, time=380),
        # Reset wheel to 0 before third note
        mido.Message("pitchwheel", pitch=0, time=50),
        mido.Message("note_on", note=62, velocity=90, time=50),
        mido.Message("note_off", note=62, velocity=0, time=380),
    ], name="eg")
    events, _, asg = render_electric_guitar.schedule(m, m, {}, [0], cfg)
    attacks = [ev for ev in events if ev[1] == 0]
    assert len(attacks) == 3
    assert attacks[0][4] == pytest.approx(61.5, abs=1e-4)
    assert attacks[1][4] == pytest.approx(63.5, abs=1e-4)
    assert attacks[2][4] == pytest.approx(62.0, abs=1e-4)
    # Note 2 is E4 (open string 1 = 64) bent -50c -> must move to string 2 (B3 = 59) instead of clamping!
    assert asg[1]["string"] == 2


def test_electric_guitar_negative_bend_on_lowest_open_string_clamps():
    cfg = electric_guitar.load_config()
    m = _midi_with([
        mido.Message("pitchwheel", pitch=-2048, time=0),
        mido.Message("note_on", note=40, velocity=90, time=100),
        mido.Message("note_off", note=40, velocity=0, time=380),
    ], name="eg")
    events, _, _ = render_electric_guitar.schedule(m, m, {}, [0], cfg)
    attacks = [ev for ev in events if ev[1] == 0]
    assert attacks[0][4] == pytest.approx(40.0)


def test_folk_strings_open_string_negative_bend_picks_lower_string_and_never_crashes():
    for inst, open_mid, lowest in (("mandolin", 69, 55), ("dobro", 59, 43)):
        cfg = folk_strings.load_config(inst)
        # bend_range = 2 semitones; pitch = -2048 -> -0.5 semitone
        m = _midi_with([
            mido.Message("pitchwheel", pitch=-2048, time=0),
            mido.Message("note_on", note=open_mid, velocity=85, time=100),
            mido.Message("note_off", note=open_mid, velocity=0, time=380),
            mido.Message("note_on", note=lowest, velocity=85, time=100),
            mido.Message("note_off", note=lowest, velocity=0, time=380),
        ], name=inst)
        settings = {f"{inst}_model": {"bend_range": 2.0}}
        events, _, asg = render_folk_strings.schedule(m, settings, [0], cfg, inst)
        attacks = [ev for ev in events if ev[1] == 0]
        assert len(attacks) == 2
        # Unpinned open_mid - 0.5 chooses a lower string so the exact microtonal pitch plays
        assert attacks[0][4] == pytest.approx(open_mid - 0.5, abs=1e-4)
        assert cfg["strings"]["open_midi"][asg[0]["string"] - 1] < open_mid
        # Lowest open string clamps gracefully instead of raising ValueError
        assert attacks[1][4] == pytest.approx(float(lowest))


def test_folk_strings_boundary_pitchwheel_at_note_off_does_not_gliss():
    for inst, p1, p2 in (("mandolin", 67, 69), ("dobro", 59, 62)):
        cfg = folk_strings.load_config(inst)
        # Sequential notes where the next note's pitchwheel arrives at note 1's exact note_off
        m = _midi_with([
            mido.Message("pitchwheel", pitch=0, time=0),
            mido.Message("note_on", note=p1, velocity=85, time=100),
            mido.Message("note_off", note=p1, velocity=0, time=480),
            mido.Message("pitchwheel", pitch=-2048, time=0),
            mido.Message("note_on", note=p2, velocity=85, time=0),
            mido.Message("note_off", note=p2, velocity=0, time=480),
        ], name=inst)
        settings = {f"{inst}_model": {"bend_range": 2.0}}
        events, _, _ = render_folk_strings.schedule(m, settings, [0], cfg, inst)
        attacks = [ev for ev in events if ev[1] == 0]
        ramps = [ev for ev in events if ev[1] == 2]
        assert len(attacks) == 2
        assert attacks[0][4] == pytest.approx(float(p1))
        assert attacks[1][4] == pytest.approx(p2 - 0.5, abs=1e-4)
        # Note 1 must not receive a spurious glissando toward note 2's pitchwheel
        assert ramps == []


def test_electric_bass_configurable_bend_range_and_open_string_clamp():
    cfg = electric_bass.load_config()
    m = _midi_with([
        mido.Message("pitchwheel", pitch=-2048, time=0),
        mido.Message("note_on", note=33, velocity=90, time=100),
        mido.Message("note_off", note=33, velocity=0, time=380),
        mido.Message("note_on", note=28, velocity=90, time=100),
        mido.Message("pitchwheel", pitch=-4096, time=120),
        mido.Message("note_off", note=28, velocity=0, time=240),
    ], name="eb")
    events, _, asg = render_electric_bass.schedule(m, [0], cfg, bend_range=2.0)
    attacks = [ev for ev in events if ev[1] == 0]
    assert attacks[0][4] == pytest.approx(32.5, abs=1e-4)
    assert asg[0]["string"] == 4  # shifted to E1 string (28) to play A1 - 50c
    assert attacks[1][4] == pytest.approx(28.0)


def test_hand_percussion_underscore_model_key_matches_api():
    cfg_u, _, _ = render_shaken_struck.selected_config(
        "hand-percussion", {"hand_percussion_model": {"seed": 4242, "output_gain": 0.2}}
    )
    assert cfg_u["engine"]["seed"] == 4242
    assert cfg_u["engine"]["output_gain"] == pytest.approx(0.2)
    # Hyphenated key stays accepted for existing sidecars
    cfg_h, _, _ = render_shaken_struck.selected_config(
        "hand-percussion", {"hand-percussion_model": {"seed": 99}}
    )
    assert cfg_h["engine"]["seed"] == 99
    with pytest.raises(ValueError):
        render_shaken_struck.selected_config(
            "hand-percussion", {"hand_percussion_model": {"seed": 1}, "hand-percussion_model": {"seed": 2}}
        )
