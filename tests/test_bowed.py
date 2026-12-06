"""Viola, cello and the drone viola: the bowed model's other instruments."""
import copy

import numpy as np
import pytest

from soundbench import render as api_render, Note
from soundbench.scripts.drone_measure import measure as drone_measure
from soundbench.scripts.fiddle_check import estimate_pitch
from soundbench.scripts.models import fiddle
from soundbench.scripts.paths import preset_path

SR = 48000


def config(instrument, preset=None):
    return fiddle.load_config(preset_path(instrument, preset))


def rms(y):
    return float(np.sqrt(np.mean(y*y)))


@pytest.mark.parametrize('instrument, pitches', [('viola', (48, 55, 62, 69, 76, 84, 93)), ('cello', (36, 43, 50, 57, 64, 72, 81))])
def test_tuning_across_the_compass(instrument, pitches):
    c = config(instrument)
    for pitch in pitches:
        y = fiddle.render([dict(time=0, off=1.2, pitch=pitch, velocity=90, vibrato=0)], 1.6, config=c, channels=1)[0, 14400:52800]
        target = 440*2**((pitch-69)/12)
        assert abs(1200*np.log2(estimate_pitch(y, target)/target)) < 10, pitch
        assert rms(y) > 1e-4


@pytest.mark.parametrize('instrument, pitch', [('viola', 62), ('cello', 50)])
def test_velocity_response_and_limits(instrument, pitch):
    c = config(instrument)
    levels = []
    for velocity in (20, 45, 70, 95, 127):
        y = fiddle.render([dict(time=0, off=1., pitch=pitch, velocity=velocity)], 1.2, config=c, channels=1)[0]
        assert np.isfinite(y).all() and abs(y).max() < .98
        levels.append(rms(y[9600:40000]))
    assert np.all(np.diff(levels) > 0)


def test_seed_repeatability():
    c = config('cello')
    row = [dict(time=0, off=1., pitch=50, velocity=90, vibrato=15)]
    np.testing.assert_array_equal(fiddle.render(row, 1.5, config=c), fiddle.render(row, 1.5, config=c))
    other = copy.deepcopy(c)
    other['engine']['seed'] += 1
    assert not np.array_equal(fiddle.render(row, 1.5, config=other), fiddle.render(row, 1.5, config=c))


@pytest.mark.parametrize('instrument, pitch', [('viola', 64), ('cello', 52)])
def test_release_tail(instrument, pitch):
    c = config(instrument)
    y = fiddle.render([dict(time=0, off=1., pitch=pitch, velocity=90)], 1.+c['engine']['tail_seconds'], config=c, channels=1)[0]
    held = rms(y[24000:44000])
    assert rms(y[-9600:]) < held*.005
    assert np.max(abs(y[48000:49000])) > 1e-6


def test_pizzicato_rings_at_pitch_and_decays():
    c = config('cello')
    y = fiddle.render([dict(time=0, off=1.5, pitch=48, velocity=90, pizz=True)], 2.5, config=c, channels=1)[0]
    target = 440*2**((48-69)/12)
    assert abs(1200*np.log2(estimate_pitch(y[2400:24000], target)/target)) < 10
    early, late = rms(y[2400:12000]), rms(y[52800:62400])
    assert late < early*.5 and late > early*1e-3


@pytest.mark.parametrize('instrument, pitch', [('viola', 60), ('cello', 48)])
def test_dynamics_control_moves_level_and_stays_clean(instrument, pitch):
    c = config(instrument)
    def note(level):
        return fiddle.render([dict(time=0, off=1.5, pitch=pitch, velocity=90, vibrato=0, dynamics=level)], 1.8, config=c, channels=1)[0, 24000:62400]
    soft, loud = note(.3), note(1.)
    assert rms(loud) > 3*rms(soft)
    assert fiddle.fiddle_player.tone_quality(loud, pitch)['harmonic_fraction'] > .85
    # A crescendo through one held note under the controller.
    rows = [dict(time=0, off=3., pitch=pitch, velocity=90, vibrato=0, dynamics=.3, controls=[(t, 'dynamics', .3+.7*t/2.5) for t in np.arange(0, 2.6, .1)])]
    y = fiddle.render(rows, 3.2, config=c, channels=1)[0]
    assert rms(y[110000:130000]) > 2.5*rms(y[20000:40000])


def test_long_notes_turn_the_bow_without_breaking_the_tone():
    c = config('cello')
    _, d = fiddle.render([dict(time=0, off=9., pitch=43, velocity=90, string=3)], 9.5, config=c, diagnostics=True)
    speed = d['speed'][2, :9*SR]
    turns = np.sum(np.diff(np.sign(speed[speed != 0])) != 0)
    assert turns >= 1
    y = d['bridge'][2]
    frames = np.array([rms(y[i:i+2400]) for i in range(12000, 8*SR, 2400)])
    assert frames.min() > .05*np.median(frames)


def test_overlapping_notes_and_owners():
    c = config('viola')
    rows = [dict(time=0, off=1., pitch=62, velocity=90, owner=0, string=2), dict(time=0, off=1., pitch=69, velocity=80, owner=1, string=1)]
    parts = fiddle.render(rows, 1.5, 2, c)
    mono = fiddle.render([dict(r, owner=0) for r in rows], 1.5, 1, c)
    np.testing.assert_allclose(parts.sum(axis=0), mono[0], atol=1e-12)
    with pytest.raises(ValueError):
        fiddle.render([dict(time=0, off=1., pitch=62, velocity=90, string=2), dict(time=.5, off=1., pitch=64, velocity=90, string=2)], 1.5, config=c)


def test_drone_drive_adds_grit():
    c = config('viola', 'drone')
    def drone(drive):
        rows = [dict(time=0, off=6., pitch=62, velocity=90, string=2, drive=drive), dict(time=0, off=6., pitch=69, velocity=90, string=1)]
        y = fiddle.render(rows, 6.5, config=c, channels=1)[0]
        assert np.isfinite(y).all() and abs(y).max() < .98
        return drone_measure(y[SR:5*SR], SR, [293.66, 440.])
    low, high = drone(.2), drone(.9)
    assert high['hnr_1_5k_db'] < low['hnr_1_5k_db']-3
    assert high['centroid_hz'] > low['centroid_hz']


def test_midi_controllers_reach_the_instruments():
    notes = [Note(62, 0, 2., 90)]
    plain, _ = api_render('viola', notes)
    swelled, _ = api_render('viola', notes, controls=[(0, 11, 40), (1., 11, 127)])
    assert rms(swelled[60000:90000]) > 1.5*rms(swelled[20000:40000])
    cello_note = [Note(48, 0, 1., 90)]
    bowed, _ = api_render('cello', cello_note)
    plucked, _ = api_render('cello', cello_note, controls=[(0, 28, 127)])
    assert np.isfinite(plucked).all() and not np.array_equal(bowed[:len(plucked)], plucked[:len(bowed)])


def test_drone_high_drive_grit_keeps_passive_friction():
    c = config('viola', 'drone')
    rows = [dict(time=0, off=4., pitch=62, velocity=90, string=2, drive=1., grit=1.),
            dict(time=0, off=4., pitch=69, velocity=90, string=1, grit=1.)]
    y, d = fiddle.render(rows, 4.5, config=c, channels=1, diagnostics=True)
    assert np.isfinite(y).all() and abs(y).max() < .98
    assert float(d['roughness'].min()) > -.9


def test_long_note_turns_cover_full_duration_and_preserve_slur_direction():
    c = config('viola', 'drone')
    notes, _ = fiddle.plan([dict(time=0, off=400., pitch=62, velocity=90, string=2)], 401., c, 1)
    assert notes[0]['strokes'][-1] > 350.
    # Simultaneous strings with odd or even turn counts share initial bow direction regardless of row order.
    for dur, expected_parity in ((6., 1), (10., 0)):
        pair = [dict(time=0, off=dur, pitch=62, velocity=90, string=2),
                dict(time=0, off=dur, pitch=69, velocity=90, string=1)]
        for ordered in (pair, list(reversed(pair))):
            planned, _ = fiddle.plan(ordered, dur+1., c, 1)
            assert len(planned[0]['strokes']) % 2 == expected_parity
            assert planned[0]['direction'] == planned[1]['direction']
    c_cello = config('cello')
    # One stroke turn inside the first note flips bow direction; a following slur continues in that direction.
    first, _ = fiddle.plan([dict(time=0, off=6., pitch=50, velocity=90, string=2, stroke_seconds=3.5)], 8., c_cello, 1)
    assert len(first[0]['strokes']) == 1
    turn_t = first[0]['strokes'][0]
    rows = [dict(time=0, off=6., pitch=50, velocity=90, string=2, stroke_seconds=3.5),
            dict(time=6., off=7.5, pitch=52, velocity=90, string=2, slur=True, stroke_seconds=0.)]
    _, _, speed, *_ = fiddle.controls(rows, 8., c_cello, 1)
    before, after = float(speed[1, round(5.8*SR)]), float(speed[1, round(6.2*SR)])
    assert before != 0. and np.sign(before) == np.sign(after)
    # Staggered onsets before vs after an executed turn reverse from the bow's actual direction at onset time.
    pre_stag, _ = fiddle.plan([dict(time=0, off=6., pitch=50, velocity=90, string=2, stroke_seconds=3.5),
                               dict(time=max(.5, turn_t-1.), off=6., pitch=57, velocity=90, string=1, stroke_seconds=0.)], 7., c_cello, 1)
    assert pre_stag[1]['direction'] == -pre_stag[0]['direction']
    post_stag, _ = fiddle.plan([dict(time=0, off=6., pitch=50, velocity=90, string=2, stroke_seconds=3.5),
                                dict(time=min(5.5, turn_t+1.5), off=6., pitch=57, velocity=90, string=1, stroke_seconds=0.)], 7., c_cello, 1)
    assert any(abs(t-turn_t) < 1e-6 for t in post_stag[0]['strokes'])
    assert post_stag[1]['direction'] == pre_stag[0]['direction']
    # Successive long slurs add their turns to the shared bow timeline for a following crossing or connected change.
    chain_base = [dict(time=0, off=6., pitch=50, velocity=90, string=2, stroke_seconds=3.5),
                  dict(time=6., off=12., pitch=52, velocity=90, string=2, slur=True, stroke_seconds=3.5)]
    cross_plan, _ = fiddle.plan(chain_base + [dict(time=12., off=14., pitch=57, velocity=90, string=1, slur=True, stroke_seconds=0.)], 15., c_cello, 1)
    end_dir = cross_plan[1]['direction'] * (-1. if len(cross_plan[1]['strokes']) % 2 else 1.)
    assert cross_plan[2]['direction'] == end_dir
    conn_plan, _ = fiddle.plan(chain_base + [dict(time=12., off=14., pitch=57, velocity=90, string=1, slur=False, stroke_seconds=0.)], 15., c_cello, 1)
    conn_end_dir = conn_plan[1]['direction'] * (-1. if len(conn_plan[1]['strokes']) % 2 else 1.)
    assert conn_plan[2]['direction'] == -conn_end_dir
    # Held drone + slurred melody on an adjacent string share one bow timeline throughout the overlap and into a crossing.
    c_viola = config('viola')
    overlap = [dict(time=0, off=18., pitch=69, velocity=90, string=1, stroke_seconds=3.5),
               dict(time=0, off=6., pitch=62, velocity=90, string=2, stroke_seconds=3.5),
               dict(time=6., off=12., pitch=64, velocity=90, string=2, slur=True, stroke_seconds=3.5),
               dict(time=12., off=15., pitch=55, velocity=90, string=3, slur=True, stroke_seconds=3.5)]
    _, _, ov_speed, *_ = fiddle.controls(overlap, 19., c_viola, 1)
    for t_chk in (1.0, 4.5, 8.5, 11.5):
        i = round(t_chk*SR)
        assert ov_speed[0, i] != 0. and np.sign(ov_speed[0, i]) == np.sign(ov_speed[1, i]), t_chk
    i12 = round(12.3*SR)
    assert ov_speed[0, i12] != 0. and np.sign(ov_speed[0, i12]) == np.sign(ov_speed[2, i12])
    # A suppressed end-of-note turn is not counted by a subsequent connected or detached bow change.
    conn2 = [dict(time=0, off=3., pitch=50, velocity=90, string=2, stroke_seconds=3.5),
             dict(time=3., off=4., pitch=52, velocity=90, string=2, stroke_seconds=3.5)]
    p_conn2, _ = fiddle.plan(conn2, 5., c_cello, 1)
    assert p_conn2[0]['strokes'] == [] and p_conn2[1]['direction'] == -p_conn2[0]['direction']
    gap2 = [dict(time=0, off=3., pitch=50, velocity=90, string=2, stroke_seconds=3.5),
            dict(time=5., off=6., pitch=52, velocity=90, string=2, stroke_seconds=3.5)]
    p_gap2, _ = fiddle.plan(gap2, 7., c_cello, 1)
    assert p_gap2[0]['strokes'] == [] and p_gap2[1]['direction'] == -p_gap2[0]['direction']
    # Unequal-duration double stop shares the stroke's turns right through the shorter note's release.
    unequal = [dict(time=0, off=6., pitch=57, velocity=90, string=1, stroke_seconds=3.5),
               dict(time=0, off=3., pitch=50, velocity=90, string=2, stroke_seconds=3.5)]
    _, _, u_speed, *_ = fiddle.controls(unequal, 7., c_cello, 1)
    i29 = round(2.9*SR)
    assert u_speed[0, i29] != 0. and u_speed[1, i29] != 0. and np.sign(u_speed[0, i29]) == np.sign(u_speed[1, i29])
    # A detached melody bow change over a held drone turns the held drone too.
    det = [dict(time=0, off=12., pitch=69, velocity=90, string=1, stroke_seconds=3.0),
           dict(time=0, off=2., pitch=62, velocity=90, string=2, stroke_seconds=3.0),
           dict(time=2., off=5., pitch=64, velocity=90, string=2, stroke_seconds=3.0)]
    _, _, det_speed, *_ = fiddle.controls(det, 13., c_viola, 1)
    for t_chk in (1.0, 2.2, 4.5):
        i = round(t_chk*SR)
        assert det_speed[0, i] != 0. and det_speed[1, i] != 0. and np.sign(det_speed[0, i]) == np.sign(det_speed[1, i]), t_chk
    # A disconnected slur=True after a gap starts its own stroke and never extends the earlier stroke.
    latched = [dict(time=0, off=3., pitch=50, velocity=90, string=2, stroke_seconds=3.5),
               dict(time=10., off=12., pitch=52, velocity=90, string=2, slur=True, stroke_seconds=3.5)]
    p_latched, _ = fiddle.plan(latched, 13., c_cello, 1)
    assert p_latched[0]['strokes'] == [] and not p_latched[1]['slur']
    # stroke_seconds=0 on a slurred continuation holds one uninterrupted stroke; pizzicato cannot start a bow slur.
    hold_slur, _ = fiddle.plan([dict(time=0, off=1., pitch=50, velocity=90, string=2, stroke_seconds=3.5),
                                dict(time=1., off=11., pitch=52, velocity=90, string=2, slur=True, stroke_seconds=0.)], 12., c_cello, 1)
    assert hold_slur[1]['strokes'] == []
    pizz_arco, _ = fiddle.plan([dict(time=0, off=1., pitch=50, velocity=90, string=2, pizz=True),
                                dict(time=1., off=11., pitch=52, velocity=90, string=2, slur=True, stroke_seconds=3.5)], 12., c_cello, 1)
    assert not pizz_arco[1]['slur'] and len(pizz_arco[1]['strokes']) >= 2


@pytest.mark.parametrize('instrument, pitch', [('viola', 48), ('viola', 62), ('cello', 36), ('cello', 50)])
def test_fortissimo_and_c_string_stay_harmonic(instrument, pitch):
    c = config(instrument)
    y = fiddle.render([dict(time=0, off=1.6, pitch=pitch, velocity=90, vibrato=0, dynamics=1.)], 1.9, config=c, channels=1)[0]
    assert np.isfinite(y).all() and abs(y).max() < .98
    q = fiddle.fiddle_player.tone_quality(y[round(.5*SR):round(1.5*SR)], pitch)
    assert q['harmonic_fraction'] > .85 and abs(q['tuning_cents']) < 15, (instrument, pitch, q)


def test_filtered_pluck_is_block_boundary_invariant():
    c = config('viola')
    c['player']['pluck_lowpass_hz'] = 1000.0
    rows = [dict(time=0.004, off=0.4, pitch=62, velocity=90, pizz=True)]
    a = fiddle.render(rows, 0.5, config=c, channels=1, block_seconds=2.0)[0]
    b = fiddle.render(rows, 0.5, config=c, channels=1, block_seconds=0.005)[0]
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_bowed_gesture_validation_and_playback(tmp_path):
    import tomli_w
    base = fiddle.read_preset(preset_path('viola'))
    bad = copy.deepcopy(base)
    bad['gesture'] = {'unknown_key': 1.0}
    p = tmp_path / 'bad.toml'
    p.write_text(tomli_w.dumps(bad))
    with pytest.raises(ValueError, match='unknown bowed gesture keys'):
        fiddle.load_config(p)

    c_plain = config('viola')
    c_gest = copy.deepcopy(c_plain)
    c_gest['gesture'] = {'bite_overshoot': 0.35, 'dynamics_force': 0.4, 'vibrato_cents': 25.0, 'vibrato_delay_s': 0.05}
    rows = [dict(time=0.0, off=1.0, pitch=64, velocity=90, dynamics=0.95)]
    y_p = fiddle.render(rows, 1.2, config=c_plain, channels=1)[0]
    y_g = fiddle.render(rows, 1.2, config=c_gest, channels=1)[0]
    assert np.isfinite(y_g).all() and not np.array_equal(y_p, y_g)
