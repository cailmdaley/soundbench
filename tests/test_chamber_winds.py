"""Trumpet, clarinet and flute: every note speaks, dynamics, gestures and ownership."""
import numpy as np
import pytest
from soundbench.api import presets
from soundbench.scripts.models import chamber_winds as cw
from soundbench.scripts.models.chamber_fit.features import note_features
from soundbench.scripts.paths import preset_path

SR = 48000
PRESETS = [(i, p) for i in cw.INSTRUMENTS for p in presets(i)]


def config(instrument, preset="default"):
    return cw.load_config(instrument, preset_path(instrument, preset))


def note(pitch, velocity=72, start=.05, length=.6):
    return dict(time=start, off=start+length, pitch=pitch, velocity=velocity)


def play(instrument, rows, c, seconds=None, controls=()):
    seconds = seconds or max(r["off"] for r in rows) + c["tail_seconds"]
    return cw.render(rows, seconds, c, instrument, controls)


def db(x):
    return 20*np.log10(np.sqrt(np.mean(x**2)) + 1e-12)


def centroid(x):
    s = np.abs(np.fft.rfft(x*np.hanning(len(x))))**2
    f = np.fft.rfftfreq(len(x), 1/SR)
    return float(np.sum(f*s)/np.sum(s))


@pytest.mark.parametrize("instrument,preset", PRESETS)
def test_every_note_speaks_in_tune_at_every_dynamic(instrument, preset):
    c = config(instrument, preset)
    low, high = c["compass"]
    bad = []
    for pitch in range(low, high+1):
        for velocity in (32, 72, 112):
            a = play(instrument, [note(pitch, velocity, length=1.1)], c, 1.4)
            f = note_features(a, SR, 440*2**((pitch-69)/12))
            if f is None or abs(f["cents"]) > 20 or np.max(np.abs(a)) >= 1:
                bad.append((pitch, velocity, f and round(f["cents"])))
    assert not bad, f"{instrument}/{preset} notes off pitch, silent or clipping: {bad}"


@pytest.mark.parametrize("instrument", cw.INSTRUMENTS)
def test_louder_is_brighter(instrument):
    c = config(instrument)
    low, high = c["compass"]
    for pitch in (low+5, (low+high)//2):
        soft, loud = (play(instrument, [note(pitch, v)], c, .9)[SR//4:SR*6//10] for v in (32, 112))
        assert db(loud) > db(soft) + 4
        # Overblown 2nd-octave flute is nearly pure fundamental even at ff; 1st octave brightens >= 10%.
        ratio = 1.01 if instrument == "flute" and pitch > low + 10 else 1.1
        assert centroid(loud) > centroid(soft) * ratio


@pytest.mark.parametrize("instrument", cw.INSTRUMENTS)
def test_seed_repeats_and_changes(instrument):
    c = config(instrument)
    p = (c["compass"][0]+c["compass"][1])//2
    a, b = (play(instrument, [note(p)], c) for _ in range(2))
    assert np.array_equal(a, b)
    c2 = dict(c, seed=c["seed"]+1)
    assert not np.array_equal(a, play(instrument, [note(p)], c2))


@pytest.mark.parametrize("instrument", cw.INSTRUMENTS)
def test_release_tail_decays_to_silence(instrument):
    c = config(instrument)
    p = (c["compass"][0]+c["compass"][1])//2
    a = play(instrument, [note(p, length=.5)], c)
    off = int(.55*SR)
    assert db(a[off-SR//10:off]) - db(a[off+int(.3*SR):off+int(.4*SR)]) > 40
    assert np.max(np.abs(a[-SR//10:])) < 1e-3


@pytest.mark.parametrize("instrument", cw.INSTRUMENTS)
def test_breath_crescendo_and_expression(instrument):
    c = config(instrument)
    p = (c["compass"][0]+c["compass"][1])//2
    rows = [note(p, 72, length=2)]
    lo = 68 if instrument == "clarinet" else 30
    swell = [(t, 2, int(lo+(127-lo)*t/2)) for t in np.arange(0, 2.05, .05)]
    a = play(instrument, rows, c, 2.5, [dict(time=t, control=k, value=v) for t, k, v in swell])
    early, late = a[int(.3*SR):int(.6*SR)], a[int(1.6*SR):int(1.9*SR)]
    assert db(late) > db(early) + 3
    assert centroid(late) > centroid(early)
    quiet = play(instrument, rows, c, 2.5, [dict(time=0, control=11, value=40)])
    full = play(instrument, rows, c, 2.5)
    assert db(full[SR:2*SR]) - db(quiet[SR:2*SR]) == pytest.approx(20*np.log10(127/40), abs=.5)


@pytest.mark.parametrize("instrument", cw.INSTRUMENTS)
def test_vibrato_moves_pitch(instrument):
    c = config(instrument)
    p = (c["compass"][0]+c["compass"][1])//2
    rows = [note(p, 72, length=2)]
    plain = play(instrument, rows, dict(c, tremor_cents=0.0), 2.5)
    vib = play(instrument, rows, dict(c, tremor_cents=0.0), 2.5, [dict(time=0, control=1, value=127)])
    def track(x):
        hop, win = 480, 4096
        f0 = cw.frequency(p, c)
        out = []
        for k in range(int(.5*SR), int(1.9*SR), hop):
            s = np.abs(np.fft.rfft(x[k:k+win]*np.hanning(win), 1 << 16))
            fr = np.fft.rfftfreq(1 << 16, 1/SR)
            m = np.abs(fr-f0) < f0*.05
            out.append(fr[m][np.argmax(s[m])])
        return 1200*np.log2(np.array(out)/f0)
    assert np.std(track(vib)) > 3*max(np.std(track(plain)), 1)


@pytest.mark.parametrize("instrument", cw.INSTRUMENTS)
def test_slur_keeps_sounding_and_tongue_parts(instrument):
    """An overlapping (or CC68-held) next note is slurred; a gap is tongued."""
    c = config(instrument)
    p = (c["compass"][0]+c["compass"][1])//2
    env = lambda a: np.array([db(a[k:k+240]) for k in range(int(.45*SR), int(.75*SR), 240)])
    slurred = play(instrument, [note(p, length=.62), note(p+2, start=.65)], c)
    held = play(instrument, [note(p, length=.58), note(p+2, start=.6+.05)], c,
                controls=[dict(time=0, control=68, value=127)])
    tongued = play(instrument, [note(p, length=.5), note(p+2, start=.65)], c)
    assert env(slurred).min() > env(slurred).max() - 12
    assert env(held).min() > env(held).max() - 12
    assert env(tongued).min() < env(tongued).max() - 25


@pytest.mark.parametrize("instrument", cw.INSTRUMENTS)
def test_last_onset_owns_the_instrument(instrument):
    c = config(instrument)
    low = c["compass"][0]
    p = low + 10
    a = play(instrument, [note(p, length=1.0), note(p+5, start=.5, length=.3)], c, 1.6)
    seg = a[int(.6*SR):int(.8*SR)]
    f = note_features(seg, SR, cw.frequency(p+5, c))
    assert f is not None and abs(f["cents"]) < 25
    with pytest.raises(ValueError):
        play(instrument, [note(p), note(p+4)], c)


def test_trumpet_slots_onto_the_harmonics():
    """Lips swept across an octave step discretely from partial to partial, never sitting halfway."""
    c = config("trumpet")
    sr, f = SR, cw.frequency(70, c)
    k, _ = cw.fingering("trumpet", 70)
    bore_hz = f / k
    cands = np.linspace(1.5*bore_hz, 8.5*bore_hz, 1600)
    partials, vals = [], []
    for ratio in np.linspace(.6, 1.6, 15):
        c2 = dict(c, lip_ratio=float(ratio))
        a = play("trumpet", [note(70, 90, length=.8)], c2, 1.0)[int(.4*sr):int(.8*sr)]
        if db(a) < -60:
            continue
        s = np.abs(np.fft.rfft(a*np.hanning(len(a)), 1 << 17))
        fr = np.fft.rfftfreq(1 << 17, 1/sr)
        f0 = cands[int(np.argmax(np.interp(cands[:, None]*np.arange(1, 7), fr, s).sum(axis=1)))]
        partial = f0 / bore_hz
        assert abs(partial-round(partial)) < .35, f"lip ratio {ratio:.2f} sounds {f0:.0f} Hz ({partial:.2f}*bore)"
        vals.append(partial)
        partials.append(round(partial))
    assert np.median(np.abs(np.array(vals) - np.round(vals))) < .15
    assert max(np.diff(vals)) > .7
    assert len(set(partials)) >= 4, f"expected discrete jumps across >=4 partials, got {partials}"


def test_clarinet_register_break_and_odd_harmonics():
    c = config("clarinet")
    low = play("clarinet", [note(55, 72)], c, .9)
    f = note_features(low, SR, cw.frequency(55, c))
    h = np.array(f["harmonics"])
    assert h[[0, 2, 4]].mean() > h[[1, 3, 5]].mean() + 10
    assert cw.fingering("clarinet", 68)[0] == 1 and cw.fingering("clarinet", 69)[0] == 3


def test_flute_overblows_its_low_fingerings():
    assert cw.fingering("flute", 62) == (1, 62)
    assert cw.fingering("flute", 74) == (2, 62)


def test_note_features_rejects_noise_silence_and_wrong_octave():
    rng = np.random.default_rng(0)
    for _ in range(10):
        assert note_features(rng.standard_normal(SR) * 0.1, SR, 440.0) is None
    assert note_features(np.zeros(SR), SR, 440.0) is None
    t = np.arange(SR) / SR
    assert note_features(0.2 * np.sin(2*np.pi*220.0*t), SR, 440.0) is None
    assert note_features(0.2 * np.sin(2*np.pi*440.0*t), SR, 440.0) is not None


def test_future_cc11_does_not_alter_earlier_audio():
    c = config("trumpet")
    rows = [note(68, 72, length=1.0)]
    plain = play("trumpet", rows, c, 1.5)
    later = play("trumpet", rows, c, 1.5, [dict(time=0.4, control=11, value=40)])
    assert np.allclose(plain[:int(0.39*SR)], later[:int(0.39*SR)], atol=1e-7)


def test_clarinet_has_no_dc_offset():
    c = config("clarinet")
    a = play("clarinet", [note(60, 100, length=1.2)], c, 1.6)
    seg = a[int(0.4*SR):int(1.1*SR)]
    assert abs(np.mean(seg)) < 1e-3 * np.sqrt(np.mean(seg**2))


def test_midi_pitch_bend_and_unclipped_float_output():
    import mido
    from soundbench import Note, notes_to_midi, render as api_render
    midi = notes_to_midi([Note(68, 0.05, 1.2, 72)])
    # Insert +200 cent full-scale upward pitch wheel at 0.5 s.
    bent = mido.MidiFile(ticks_per_beat=midi.ticks_per_beat)
    track = mido.MidiTrack()
    bent.tracks.append(track)
    events, tick = [], 0
    for msg in midi.tracks[0]:
        tick += msg.time
        events.append((tick, msg))
    events.append((round(0.5 * 960), mido.Message("pitchwheel", pitch=8191)))
    last = 0
    for t_ev, msg in sorted(events, key=lambda x: x[0]):
        track.append(msg.copy(time=t_ev - last)); last = t_ev
    audio, sr = api_render("trumpet", midi=bent, preset="flugelhorn",
                           settings={"trumpet_model": {"output_gain": 2.0}})
    assert sr == SR and np.isfinite(audio).all() and np.max(np.abs(audio)) > 1.0
    early = note_features(audio[:int(0.45*SR), 0], SR, 440*2**((68-69)/12))
    late = note_features(audio[int(0.6*SR):int(1.15*SR), 0], SR, 440*2**((70-69)/12))
    assert early is not None and abs(early["cents"]) < 20
    assert late is not None and abs(late["cents"]) < 25


def test_nonpositive_duration_rejected():
    c = config("trumpet")
    with pytest.raises(ValueError):
        cw.plan([], 0.0, c, "trumpet")


def test_wind_optional_physics_and_gesture_validation(tmp_path):
    import copy, tomli_w
    base = cw.load_config("trumpet")
    for patch, msg in [
        ({"bore_lp_pole": 1.1}, "bore_lp_pole"),
        ({"bell_highpass": "false"}, "bell_highpass"),
        ({"lip_rest": -0.1}, "lip_rest"),
        ({"gesture": {"unknown_key": 0.5}}, "unknown wind gesture keys"),
        ({"gesture": {"attack_curve": -1.0}}, "gesture.attack_curve"),
    ]:
        bad = copy.deepcopy(base)
        bad.update(patch)
        p = tmp_path / "bad.toml"
        p.write_text(tomli_w.dumps(bad))
        with pytest.raises(ValueError, match=msg):
            cw.load_config("trumpet", p)

    c_gest = copy.deepcopy(base)
    c_gest["gesture"] = {"tongue_overshoot": 0.25, "swell_depth": 0.2, "vibrato_cents": 20.0}
    rows = [note(68, 72, length=0.9)]
    y_p = play("trumpet", rows, base, 1.2)
    y_g = play("trumpet", rows, c_gest, 1.2)
    assert np.isfinite(y_g).all() and not np.array_equal(y_p, y_g)
