"""Unit and integration tests for Nubian kisir / tanbura and Egyptian simsimiyya."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import mido
import numpy as np
import pytest

from soundbench import Note, render as api_render
from soundbench.api import RENDERERS, presets
from soundbench.scripts import render_kisir
from soundbench.scripts.instrumentation import (
    CC64_SUSTAIN,
    MIX_DEFAULTS,
    MODELS,
    resolve_instruments,
)
from soundbench.scripts.models import kisir
from soundbench.scripts.models.kisir import (
    SR,
    assign_string,
    chuck,
    load_config,
    membrane_modes,
    note as kisir_note,
    render,
    strum_block,
)
from soundbench.scripts.paths import preset_path


def _measure_hz(y: np.ndarray, target_hz: float, sr: int = SR) -> float:
    start = min(2400, len(y) // 8)
    end = min(len(y), start + 24576)
    seg = y[start:end]
    win = seg * np.hanning(len(seg))
    nfft = 131072
    mag = np.abs(np.fft.rfft(win, nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    mask = (freqs >= target_hz * 0.90) & (freqs <= target_hz * 1.10)
    idx = np.flatnonzero(mask)
    k = int(idx[np.argmax(mag[idx])])
    if 1 <= k < len(mag) - 1:
        a, b, c = (math.log(mag[j] + 1e-30) for j in (k - 1, k, k + 1))
        d = 0.5 * (a - c) / (a - 2.0 * b + c + 1e-30)
        if abs(d) < 1.0:
            return float((k + d) * sr / nfft)
    return float(freqs[k])


def _band_rms(y: np.ndarray, lo_hz: float, hi_hz: float, sr: int = SR) -> float:
    spec = np.fft.rfft(y)
    freqs = np.fft.rfftfreq(len(y), 1.0 / sr)
    mask = (freqs >= lo_hz) & (freqs <= hi_hz)
    return float(np.sqrt(np.mean(np.abs(spec[mask]) ** 2) + 1e-30))


def _make_midi(messages: list[tuple[int, mido.Message]], *, name: str = "kisir") -> mido.MidiFile:
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("track_name", name=name))
    track.append(mido.MetaMessage("set_tempo", tempo=500000))  # 120 BPM (960 ticks/s)
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
    last = 0
    for tick, msg in sorted(messages, key=lambda item: item[0]):
        track.append(msg.copy(time=tick - last))
        last = tick
    return midi


class TestKisirPhysics:
    def test_membrane_modes_and_config_validation(self):
        ratios, weights, t60 = membrane_modes(
            {
                "fundamental_hz": 285.0,
                "bridge_radius": 0.58,
                "max_hz": 5500.0,
                "t60_fundamental": 0.095,
                "damping_exponent": 0.55,
                "weight_tilt": -0.15,
            }
        )
        assert len(ratios) >= 20
        assert ratios[0] == pytest.approx(1.0)
        assert all(ratios[i] <= ratios[i + 1] for i in range(len(ratios) - 1))
        assert all(w >= 0.0 for w in weights) and weights[0] == pytest.approx(1.0)
        assert all(t > 0.0 for t in t60)

        for name in ("default", "simsimiyya"):
            cfg = load_config(preset_path("kisir", name))
            assert cfg["engine"]["sample_rate"] == SR
            assert len(cfg["head"]["ratios"]) == len(cfg["head"]["weights"]) == len(cfg["head"]["t60_seconds"])
            assert cfg["bowl"]["frequency_hz"] > 0

        bad_cfg = load_config()
        bad_cfg["buzz"]["amount"] = 2.0
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as fh:
            import tomli_w
            fh.write(tomli_w.dumps(bad_cfg))
            bad_path = Path(fh.name)
        try:
            with pytest.raises(ValueError, match="buzz"):
                load_config(bad_path)
        finally:
            bad_path.unlink(missing_ok=True)

    @pytest.mark.parametrize("preset_name,expected_strings", [("default", 5), ("simsimiyya", 7)])
    def test_presets_open_strings_tuning_and_velocity(self, preset_name, expected_strings):
        cfg = load_config(preset_path("kisir", preset_name))
        opens = cfg["strings"]["open_midi"]
        assert len(opens) == expected_strings

        for idx, open_midi in enumerate(opens, 1):
            y = render(kisir_note(0.0, 0.7, open_midi, 90, idx, idx), 0.85, 1, cfg)[0]
            assert np.isfinite(y).all()
            assert 1e-4 < float(np.max(np.abs(y))) < 0.99
            target_hz = 440.0 * (2.0 ** ((open_midi - 69.0) / 12.0))
            est_hz = _measure_hz(y, target_hz)
            cents = 1200.0 * math.log2(est_hz / target_hz)
            assert abs(cents) < 12.0, f"{preset_name} string {idx}: {cents:.2f} cents off"

        # Monotonic velocity scaling.
        rms_vals = []
        for vel in (30, 75, 120):
            y = render(kisir_note(0.0, 0.4, opens[0], vel, 1, vel), 0.45, 1, cfg)[0]
            rms_vals.append(float(np.sqrt(np.mean(y ** 2))))
        assert rms_vals[0] < rms_vals[1] < rms_vals[2]

    def test_skin_head_body_and_bridge_buzz_physics(self):
        cfg = load_config()
        ev = kisir_note(0.0, 0.7, 50.0, 110, 1, 10)

        # Skin head + bowl body resonance versus direct string-only pickup.
        y_body = render(ev, 0.8, 1, cfg)[0]
        string_only = copy.deepcopy(cfg)
        string_only["pickups"]["head"] = 0.0
        y_str = render(ev, 0.8, 1, string_only)[0]
        assert not np.array_equal(y_body, y_str)
        assert _band_rms(y_body, 140.0, 1200.0) > _band_rms(y_str, 140.0, 1200.0)

        # Grazing bridge buzz adds measurable shimmer around buzz.frequency_hz without destabilizing tail.
        no_buzz = copy.deepcopy(cfg)
        no_buzz["buzz"]["amount"] = 0.0
        with_buzz = copy.deepcopy(cfg)
        with_buzz["buzz"]["amount"] = 0.30
        y_clean = render(ev, 0.9, 1, no_buzz)[0]
        y_shimmer = render(ev, 0.9, 1, with_buzz)[0]
        assert np.isfinite(y_shimmer).all()
        assert not np.array_equal(y_clean, y_shimmer)
        f_bz = with_buzz["buzz"]["frequency_hz"]
        # Compare normalized shimmer energy around buzz resonance during active sustain.
        s0, s1 = int(0.02 * SR), int(0.45 * SR)
        diff_band = _band_rms(y_shimmer[s0:s1] - y_clean[s0:s1], f_bz * 0.5, min(f_bz * 1.8, 12000.0))
        assert diff_band > 1e-4

    def test_strum_and_block_and_chuck_techniques(self):
        cfg = load_config()
        # Open pluck vs strum-and-block vs all-blocked percussive chuck.
        open_ev = kisir_note(0.0, 0.6, 55.0, 92, 3, 10)
        sb_ev = strum_block(0.0, 0.6, [55.0], cfg, velocity=92, direction="down", strum_ms=16.0, token=20)
        chk_ev = chuck(0.0, cfg, velocity=92, direction="down", strum_ms=14.0, token=40)

        assert sum(r[1] == 0 for r in sb_ev) == 1
        assert sum(r[1] == 6 for r in sb_ev) == len(cfg["strings"]["open_midi"]) - 1
        assert sum(r[1] == 6 for r in chk_ev) == len(cfg["strings"]["open_midi"])
        assert sum(r[1] == 0 for r in chk_ev) == 0

        y_open = render(open_ev, 0.85, 1, cfg)[0]
        y_sb = render(sb_ev, 0.85, 1, cfg)[0]
        y_chk = render(chk_ev, 0.85, 1, cfg)[0]
        for y in (y_open, y_sb, y_chk):
            assert np.isfinite(y).all()
            assert float(np.max(np.abs(y))) > 1e-3

        # Strum-and-block rings G3 while chuck damps rapidly.
        tail_s = int(0.30 * SR)
        tail_e = int(0.60 * SR)
        rms_sb_tail = float(np.sqrt(np.mean(y_sb[tail_s:tail_e] ** 2)))
        rms_chk_tail = float(np.sqrt(np.mean(y_chk[tail_s:tail_e] ** 2)))
        rms_chk_atk = float(np.sqrt(np.mean(y_chk[: int(0.08 * SR)] ** 2)))
        assert rms_sb_tail > rms_chk_tail * 2.5
        assert rms_chk_tail < rms_chk_atk * 0.15

        # Strum-and-block pitch accuracy on the unblocked string (G3 = 196 Hz).
        est_g3 = _measure_hz(y_sb, 196.0)
        assert abs(1200.0 * math.log2(est_g3 / 196.0)) < 12.0

    def test_seed_determinism(self):
        cfg = load_config()
        ev = strum_block(0.0, 0.5, [50.0, 57.0], cfg, velocity=88, token=5)
        a = render(ev, 0.7, 1, cfg)
        b = render(ev, 0.7, 1, cfg)
        assert np.array_equal(a, b)

        cfg2 = copy.deepcopy(cfg)
        cfg2["excitation"]["position_jitter"] = 0.25
        c = render(ev, 0.7, 1, cfg2)
        cfg2["engine"]["seed"] += 1
        d = render(ev, 0.7, 1, cfg2)
        assert not np.array_equal(c, d)


class TestKisirPitchwheelMaqamAndMidi:
    def test_pitchwheel_200c_quarter_tone_and_persistence(self):
        cfg = load_config()
        # Persistent channel-0 pitchwheel (-2048 = -50c) applies to note 1 AND note 2;
        # channel-1 note stays unbent.
        midi = _make_midi(
            [
                (0, mido.Message("pitchwheel", channel=0, pitch=-2048)),
                (0, mido.Message("note_on", channel=0, note=52, velocity=95)),
                (480, mido.Message("note_off", channel=0, note=52, velocity=0)),
                (576, mido.Message("note_on", channel=0, note=52, velocity=95)),
                (1056, mido.Message("note_off", channel=0, note=52, velocity=0)),
                (576, mido.Message("note_on", channel=1, note=57, velocity=90)),
                (1056, mido.Message("note_off", channel=1, note=57, velocity=0)),
            ]
        )
        events, seconds, assignment = render_kisir.schedule(midi, midi, {}, [0], cfg)
        assert len(assignment) == 3
        pitches_by_t = [(round(a["time_s"], 3), a["pitch"]) for a in assignment]
        assert pitches_by_t[0][1] == pytest.approx(51.5, abs=1e-4)
        assert pitches_by_t[1][1] == pytest.approx(51.5, abs=1e-4)
        assert pitches_by_t[2][1] == pytest.approx(57.0, abs=1e-4)

        # Verify actual rendered audio pitch shift: 0 vs -2048 (-50c) vs +4096 (+100c).
        freqs = {}
        for wheel, label in [(0, "zero"), (-2048, "half_flat"), (4096, "plus_100c")]:
            m = _make_midi(
                [
                    (0, mido.Message("pitchwheel", channel=0, pitch=wheel)),
                    (0, mido.Message("note_on", channel=0, note=52, velocity=95)),
                    (720, mido.Message("note_off", channel=0, note=52, velocity=0)),
                ]
            )
            ev, sec, _ = render_kisir.schedule(m, m, {}, [0], cfg)
            y = render(ev, sec, 1, cfg)[0]
            target_p = 52.0 + wheel / 8192.0 * 2.0
            target_hz = 440.0 * (2.0 ** ((target_p - 69.0) / 12.0))
            freqs[label] = _measure_hz(y, target_hz)
            assert abs(1200.0 * math.log2(freqs[label] / target_hz)) < 12.0

        delta_hf = 1200.0 * math.log2(freqs["half_flat"] / freqs["zero"])
        delta_up = 1200.0 * math.log2(freqs["plus_100c"] / freqs["zero"])
        assert delta_hf == pytest.approx(-50.0, abs=4.0)
        assert delta_up == pytest.approx(100.0, abs=4.0)

    def test_negative_bend_guard_on_lowest_string(self):
        cfg = load_config()
        lowest = cfg["strings"]["open_midi"][0]  # D3 = 50

        # Static -200c bend below lowest open string (50 -> 48 = C3).
        midi_low = _make_midi(
            [
                (0, mido.Message("pitchwheel", channel=0, pitch=-8192)),
                (0, mido.Message("note_on", channel=0, note=int(lowest), velocity=95)),
                (720, mido.Message("note_off", channel=0, note=int(lowest), velocity=0)),
            ]
        )
        ev, sec, assignment = render_kisir.schedule(midi_low, midi_low, {}, [0], cfg)
        assert assignment[0]["string"] == 1
        assert assignment[0]["pitch"] == pytest.approx(lowest - 2.0, abs=1e-4)
        y_low = render(ev, sec, 1, cfg)[0]
        assert np.isfinite(y_low).all()
        target_hz = 440.0 * (2.0 ** (((lowest - 2.0) - 69.0) / 12.0))
        assert abs(1200.0 * math.log2(_measure_hz(y_low, target_hz) / target_hz)) < 12.0

        # Mid-note negative bend on lowest string starting open (50 -> 48) and deep bend (bend_range=6 -> 44).
        midi_glide = _make_midi(
            [
                (0, mido.Message("note_on", channel=0, note=int(lowest), velocity=95)),
                (240, mido.Message("pitchwheel", channel=0, pitch=-8192)),
                (720, mido.Message("note_off", channel=0, note=int(lowest), velocity=0)),
            ]
        )
        deep_tuning = render_kisir.maqam_parse_tuning({"bend_range": 6.0})
        ev_g, sec_g, _ = render_kisir.schedule(midi_glide, midi_glide, {}, [0], cfg, tuning=deep_tuning)
        assert any(r[1] == 2 and r[4] == pytest.approx(lowest - 6.0, abs=1e-3) for r in ev_g)
        y_g = render(ev_g, sec_g, 1, cfg)[0]
        assert np.isfinite(y_g).all()
        assert float(np.max(np.abs(y_g))) < 0.99

    def test_maqam_and_nubian_pentatonic_tuning_pure_schedule(self):
        cfg = load_config()
        orig_opens = list(cfg["strings"]["open_midi"])
        midi = _make_midi(
            [
                (0, mido.Message("note_on", channel=0, note=50, velocity=90)),
                (240, mido.Message("note_off", channel=0, note=50, velocity=0)),
                (240, mido.Message("note_on", channel=0, note=52, velocity=90)),
                (480, mido.Message("note_off", channel=0, note=52, velocity=0)),
                (480, mido.Message("note_on", channel=0, note=59, velocity=90)),
                (720, mido.Message("note_off", channel=0, note=59, velocity=0)),
            ]
        )

        # Maqam Bayati on D: E3 lowered by -50c -> 51.5; D3 and B3 unchanged.
        t_bayati = render_kisir.maqam_parse_tuning({"maqam": "bayati", "tonic": "D"})
        _, _, a_bay = render_kisir.schedule(midi, midi, {}, [0], cfg, tuning=t_bayati)
        assert [a["pitch"] for a in a_bay] == pytest.approx([50.0, 51.5, 59.0], abs=1e-4)
        # schedule() must not mutate caller config.
        assert cfg["strings"]["open_midi"] == orig_opens

        # Maqam Rast on C: E3 and B3 lowered by -50c.
        t_rast = render_kisir.maqam_parse_tuning({"maqam": "rast", "tonic": "C"})
        _, _, a_rast = render_kisir.schedule(midi, midi, {}, [0], cfg, tuning=t_rast)
        assert [a["pitch"] for a in a_rast] == pytest.approx([50.0, 51.5, 58.5], abs=1e-4)

        # Nubian pentatonic on D: 24tet (0c) vs traditional (+4c on E, -10c on B).
        t_nub_24 = render_kisir.maqam_parse_tuning({"maqam": "nubian-pentatonic", "tonic": "D", "nuance": "24tet"})
        t_nub_tr = render_kisir.maqam_parse_tuning({"maqam": "nubian-pentatonic", "tonic": "D", "nuance": "traditional"})
        _, _, a_n24 = render_kisir.schedule(midi, midi, {}, [0], cfg, tuning=t_nub_24)
        _, _, a_ntr = render_kisir.schedule(midi, midi, {}, [0], cfg, tuning=t_nub_tr)
        assert [a["pitch"] for a in a_n24] == pytest.approx([50.0, 52.0, 59.0], abs=1e-4)
        assert a_ntr[1]["pitch"] == pytest.approx(52.04, abs=1e-3)
        assert a_ntr[2]["pitch"] == pytest.approx(58.90, abs=1e-3)

    def test_cc23_modes_cc64_sustain_and_custom_tuning(self):
        cfg = load_config()
        # CC23=64 strum-and-block + CC23=127 chuck + CC23=0 pluck.
        midi = _make_midi(
            [
                (0, mido.Message("control_change", channel=0, control=23, value=64)),
                (0, mido.Message("control_change", channel=0, control=20, value=48)),
                (0, mido.Message("note_on", channel=0, note=50, velocity=90)),
                (0, mido.Message("note_on", channel=0, note=57, velocity=90)),
                (240, mido.Message("note_off", channel=0, note=50, velocity=0)),
                (240, mido.Message("note_off", channel=0, note=57, velocity=0)),
                (360, mido.Message("control_change", channel=0, control=23, value=127)),
                (360, mido.Message("note_on", channel=0, note=55, velocity=85)),
                (440, mido.Message("note_off", channel=0, note=55, velocity=0)),
                (520, mido.Message("control_change", channel=0, control=23, value=0)),
                (520, mido.Message("note_on", channel=0, note=59, velocity=88)),
                (760, mido.Message("note_off", channel=0, note=59, velocity=0)),
            ]
        )
        ev, sec, assignment = render_kisir.schedule(midi, midi, {}, [0], cfg)
        kinds = [a["kind"] for a in assignment]
        assert kinds == ["strum_block", "strum_block", "chuck", "pluck"]
        y = render(ev, sec, 1, cfg)[0]
        assert np.isfinite(y).all()

        # CC64 sustain extends short note-off decay.
        m_dry = _make_midi(
            [
                (0, mido.Message("note_on", channel=0, note=55, velocity=90)),
                (96, mido.Message("note_off", channel=0, note=55, velocity=0)),
            ]
        )
        m_sus = _make_midi(
            [
                (0, mido.Message("control_change", channel=0, control=64, value=127)),
                (0, mido.Message("note_on", channel=0, note=55, velocity=90)),
                (96, mido.Message("note_off", channel=0, note=55, velocity=0)),
                (720, mido.Message("control_change", channel=0, control=64, value=0)),
            ]
        )
        ev_d, sec_d, _ = render_kisir.schedule(m_dry, m_dry, {}, [0], cfg)
        ev_s, sec_s, _ = render_kisir.schedule(m_sus, m_sus, {}, [0], cfg)
        y_d = render(ev_d, max(sec_d, sec_s), 1, cfg)[0]
        y_s = render(ev_s, max(sec_d, sec_s), 1, cfg)[0]
        w0, w1 = int(0.35 * SR), int(0.65 * SR)
        assert float(np.sqrt(np.mean(y_s[w0:w1] ** 2))) > float(np.sqrt(np.mean(y_d[w0:w1] ** 2))) * 2.0

        # Custom 6-string tuning override resamples per-string arrays cleanly.
        cfg6 = copy.deepcopy(cfg)
        render_kisir._apply_tuning_override(cfg6, [48, 50, 52, 55, 57, 60])
        assert len(cfg6["strings"]["open_midi"]) == 6
        assert len(cfg6["strings"]["t60"]) == 6
        y6 = render(kisir_note(0.0, 0.3, 48.0, 85, 1, 1), 0.4, 1, cfg6)[0]
        assert np.isfinite(y6).all() and float(np.max(np.abs(y6))) > 1e-4


class TestKisirApiAndDispatch:
    def test_registry_presets_and_api_render(self):
        assert "kisir" in RENDERERS
        assert "kisir" in MODELS
        assert "kisir" in CC64_SUSTAIN
        assert "kisir" in MIX_DEFAULTS
        p_names = presets("kisir")
        assert p_names[0] == "default"
        assert "simsimiyya" in p_names

        midi = _make_midi(
            [
                (0, mido.Message("note_on", note=55, velocity=85)),
                (384, mido.Message("note_off", note=55, velocity=0)),
            ]
        )
        bindings = resolve_instruments(midi, {"instruments": {"kisir": {"model": "kisir"}}})
        assert bindings[0].model == "kisir"

        for name in ("default", "simsimiyya"):
            audio, sr = api_render(
                "kisir",
                [Note(55, 0.0, 0.35, 85), Note(59, 0.25, 0.35, 80)],
                preset=name,
                settings={"kisir_model": {"maqam": "nubian-pentatonic", "tonic": "D", "buzz": 0.12}},
            )
            assert sr == SR
            assert audio.ndim == 2 and audio.shape[1] == 2
            assert np.isfinite(audio).all()
            assert 1e-4 < float(np.max(np.abs(audio))) < 0.99

    def test_manifest_cli_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            midi = _make_midi(
                [
                    (0, mido.Message("control_change", control=23, value=64)),
                    (0, mido.Message("note_on", note=50, velocity=90)),
                    (0, mido.Message("note_on", note=57, velocity=88)),
                    (384, mido.Message("note_off", note=50, velocity=0)),
                    (384, mido.Message("note_off", note=57, velocity=0)),
                ]
            )
            midi.save(root / "score.mid")
            manifest = root / "fixture.kisir.json"
            manifest.write_text(
                json.dumps(
                    {
                        "performed_midi": str(root / "score.mid"),
                        "score_midi": str(root / "score.mid"),
                        "settings": {"kisir_model": {"preset": "default", "maqam": "bayati", "tonic": "D"}},
                        "jobs": [{"index": 0, "output": str(root / "stem.wav")}],
                    }
                )
            )
            with patch.object(sys, "argv", ["render_kisir", str(manifest)]), contextlib.redirect_stdout(io.StringIO()):
                render_kisir.main()
            metrics = json.loads(manifest.with_suffix(".metrics.json").read_text())
            assert metrics["stems"]["0"]["model"] == "kisir"
            assert (root / "stem.wav").exists()
            assert 0.0 < metrics["peak"] < 0.99
