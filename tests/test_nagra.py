#!/usr/bin/env python3
# /// script
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
"""Tape, transport, room-tail and signal-domain regression tests."""
import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.signal import hilbert

ROOT = Path(__file__).resolve().parents[1] / "soundbench"
sys.path.insert(0, str(ROOT / "scripts"))
from soundbench.scripts.models import nagra

SR = nagra.SAMPLE_RATE


def steady():
    cfg = nagra.load_config()
    cfg["wow"]["cents"] = cfg["flutter"]["cents"] = 0
    cfg["transport"].update(start_s=0, stop_s=0, stop_fade_s=0)
    cfg["room"]["tone_dbfs"] = None
    return cfg


class NagraTests(unittest.TestCase):
    def test_mic_movement_endpoints_preserve_distance_and_room_paths(self):
        cfg=steady();sr=8000
        x=.01*np.sin(2*np.pi*220*np.arange(sr)/sr)
        ir=np.array([.2, .1, .05])
        near=2/10**(5/20)
        for gain,distance in [(-18,2*10**(18/20)),(0,2),(5,near)]:
            moving={'far_m':2,'near_m':near,'gain_db':[[0,gain],[1,gain]]}
            a=nagra.mic([x],[moving],cfg,ir,np.random.default_rng(0),sr)
            b=nagra.mic([x],[distance],cfg,ir,np.random.default_rng(0),sr)
            # The moving path reserves the far-position delay and its filter tail.
            np.testing.assert_allclose(a[:len(b)],b,atol=1e-12)

    def test_player_projection_precedes_direct_and_room_fields(self):
        from soundbench.scripts.render_tape import source_gain
        sr=8000;cfg=steady()
        x=np.sin(2*np.pi*220*np.arange(sr)/sr)*.01
        quiet=source_gain(x,[[0,-12],[1,-12]])
        ratio=10**(-12/20)
        np.testing.assert_allclose(quiet,x*ratio,atol=1e-9)
        a=nagra.mic([quiet],[2],cfg,np.array([.2,.1]),np.random.default_rng(0),sr)
        b=nagra.mic([x],[2],cfg,np.array([.2,.1]),np.random.default_rng(0),sr)
        np.testing.assert_allclose(a,b*ratio,atol=1e-9)

    def test_moving_mic_has_one_delay_without_two_path_cancellation(self):
        cfg=steady();cfg['room']['wet_db']=-300;sr=8000
        near=2/10**(5/20)
        delta=round(2/343*sr)-round(near/343*sr)
        x=.01*np.sin(2*np.pi*(sr/(2*delta))*np.arange(sr)/sr)
        gain=20*np.log10((1+10**(5/20))/2)
        moving={'far_m':2,'near_m':near,'gain_db':[[0,gain],[1,gain]]}
        a=nagra.mic([x],[moving],cfg,np.array([1.]),np.random.default_rng(0),sr)
        b=nagra.mic([x],[2],cfg,np.array([1.]),np.random.default_rng(0),sr)
        measured=20*np.log10(np.linalg.norm(a[2000:7000])/np.linalg.norm(b[2000:7000]))
        self.assertAlmostEqual(measured,gain,delta=.15)

    def test_transfer_ratio_mid_delay_and_zero_gaps(self):
        from scipy.signal import correlate
        cfg = nagra.load_config()["transfer"]
        x = np.random.default_rng(7).normal(0, 0.1, 3 * SR)
        x[-SR:] = 0
        y = nagra.transfer_stereo(x, cfg)
        mid, side = y.mean(axis=1), (y[:, 0] - y[:, 1]) / 2
        np.testing.assert_allclose(mid, x, atol=1e-16)
        db = 10 * np.log10(np.dot(side, side) / np.dot(mid, mid))
        self.assertAlmostEqual(db, -4.7, places=10)
        lag = np.argmax(correlate(side, x, mode="full")) - len(x) + 1
        self.assertAlmostEqual(lag / SR * 1000, cfg["delay_ms"], delta=0.2)
        self.assertEqual(np.count_nonzero(y[-SR:]), 0)
        self.assertTrue(np.isfinite(nagra.transfer_stereo(np.zeros(SR), cfg)).all())
        np.testing.assert_array_equal(y, nagra.transfer_stereo(x, cfg))

    def test_room_presets_shape_effective_decay(self):
        ir = np.random.default_rng(5).normal(size=3 * SR) * np.exp(-np.arange(3 * SR) / SR * np.log(1000))
        cfg = nagra.load_config()
        for name, target in (("stage", 1.1), ("basement", 0.5)):
            selected = nagra.preset_config(cfg, name)
            shaped = nagra.shape_room_ir(ir, selected["room"]["rt60_s"])
            energy = np.cumsum((shaped ** 2)[::-1])[::-1]
            db = 10 * np.log10(np.maximum(energy / energy[0], 1e-30))
            mask = (db < -5) & (db > -25)
            measured = -60 / np.polyfit(np.flatnonzero(mask) / SR, db[mask], 1)[0]
            self.assertAlmostEqual(measured, target, delta=0.03)
        self.assertIs(nagra.preset_config(cfg, None), cfg)
        self.assertNotIn("rt60_s", cfg["room"])

    def test_stereo_writer_preserves_channels(self):
        import tempfile
        from scipy.io import wavfile
        from soundbench.scripts.render_tape import write24
        x = np.random.default_rng(2).normal(0, 0.01, SR)
        y = nagra.transfer_stereo(x, nagra.load_config()["transfer"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "transfer.wav"
            write24(path, y)
            _, pcm = wavfile.read(path)
            np.testing.assert_allclose(pcm / (2 ** 31 - 1), y, atol=1e-9)
            write24(path, x)
            _, pcm = wavfile.read(path)
            np.testing.assert_array_equal(pcm[:, 0], pcm[:, 1])

    def test_seed_reproducibility_and_variation(self):
        cfg = nagra.load_config()
        x = 0.1 * np.sin(2 * np.pi * 440 * np.arange(SR) / SR)
        def run(seed):
            return nagra.render([("guitar", x)], {"A": {}}, [], cfg, np.zeros(1), seed)[0].tobytes()
        self.assertEqual(run(1969), run(1969))
        self.assertNotEqual(run(1969), run(1970))

    def test_sparse_recording_uses_active_level_and_silence_is_safe(self):
        tone = 0.1 * np.sin(2 * np.pi * 1000 * np.arange(round(0.4 * SR)) / SR)
        sparse = np.pad(tone, (0, 40 * SR - len(tone)))
        self.assertAlmostEqual(nagra._program_rms(sparse), 0.1 / np.sqrt(2), places=6)
        ending = np.r_[np.zeros(40 * SR), tone[:SR // 5]]
        self.assertAlmostEqual(nagra._program_rms(ending), 0.1 / np.sqrt(2), places=6)
        a = nagra.record(tone, steady())
        b = nagra.record(sparse, steady())[:len(tone)]
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(nagra.record(np.zeros(SR), steady())).all())
        self.assertEqual(np.count_nonzero(nagra.record(np.zeros(SR), steady())), 0)

    def test_changes_keep_performance_boundaries_and_exact_zero_gaps(self):
        cfg = nagra.load_config()  # transport slows, but the next source starts on schedule
        sources = {n: np.arange(8 * SR, dtype=float) / SR for n in "ABC"}
        changes = [dict(at_s=2, roll="B", gap_s=1), dict(at_s=5, roll="C", gap_s=1)]
        with patch.object(nagra, "playback_colour", side_effect=lambda x, *args: x):
            y, segments = nagra.splice(sources, changes, {n: cfg for n in sources}, np.random.default_rng(1))
        self.assertEqual([s["output_start_s"] for s in segments], [0, 3, 6])
        self.assertEqual([s["program_start_s"] for s in segments], [0, 3, 6])
        self.assertEqual(segments[1]["seconds"], 2)
        self.assertEqual(np.count_nonzero(y[2 * SR:3 * SR]), 0)
        self.assertEqual(np.count_nonzero(y[5 * SR:6 * SR]), 0)
        self.assertAlmostEqual(y[3 * SR + 192], 3 + 0.003 * 0.75, delta=0.002)
        with self.assertRaisesRegex(ValueError, "gap consumes"):
            nagra.splice(sources, [dict(at_s=2, roll="B", gap_s=4), dict(at_s=5, roll="C")],
                         {n: cfg for n in sources}, np.random.default_rng(1))

    def test_speed_integration_uses_exclusive_sum(self):
        cfg = steady()
        ratio = np.linspace(0.5, 1.5, SR)
        source = np.arange(3 * SR, dtype=float)
        with (patch.object(nagra, "speed_curve", return_value=(ratio, np.arange(SR) / SR)),
              patch.object(nagra, "playback_colour", side_effect=lambda x, *args: x)):
            y, _ = nagra.splice({"A": source}, [dict(at_s=1, roll="stop")], {"A": cfg}, np.random.default_rng(1))
        np.testing.assert_allclose(y[:SR], np.r_[0, np.cumsum(ratio[:-1])])

    def test_emphasis_and_deemphasis_are_reciprocal(self):
        x = np.random.default_rng(1).normal(size=SR)
        y = nagra.shelf(nagra.shelf(x, 3000, 6), 3000, 6, inverse=True)
        np.testing.assert_allclose(x, y, atol=1e-12)

    def test_room_reflection_after_stem_end_survives(self):
        cfg = steady()
        cfg["mic"]["direct_exponent"] = 0
        x = np.zeros(SR); x[-1] = 1
        ir = np.zeros(round(0.3 * SR)); ir[round(0.2 * SR)] = 1
        y = nagra.mic([x], [1], cfg, ir, np.random.default_rng(1))
        self.assertEqual(len(y), len(x) + len(ir) - 1)
        self.assertGreater(abs(y[SR - 1 + round(0.2 * SR)]), 0.1)

    def test_final_segment_plays_all_source_at_nonunit_speed(self):
        for cents, seconds in ((-1200, 2), (1200, 0.5)):
            cfg = steady(); cfg["speed_cents"] = cents
            source = np.arange(SR, dtype=float)
            with patch.object(nagra, "playback_colour", side_effect=lambda x, *args: x):
                y, _ = nagra.splice({"A": source}, [], {"A": cfg}, np.random.default_rng(1))
            self.assertAlmostEqual(len(y) / SR, seconds, delta=1 / SR)
            self.assertGreaterEqual(y[-1], SR - 2)

    def test_stop_truncates_then_has_exactly_one_point_five_seconds_silence(self):
        cfg = nagra.load_config()
        y, records = nagra.splice({"A": np.ones(5 * SR) * 0.1}, [dict(at_s=2, roll="stop")],
                                  {"A": cfg}, np.random.default_rng(1))
        self.assertEqual(len(y), round(3.5 * SR))
        self.assertEqual(np.count_nonzero(y[2 * SR:]), 0)
        self.assertGreater(np.count_nonzero(y[:2 * SR]), SR)
        self.assertEqual(records[-1], {"roll": "stop", "output_start_s": 2, "seconds": 1.5})
        for changes in ([dict(at_s=1, roll="stop"), dict(at_s=2, roll="A")],
                        [dict(at_s=1, roll="stop"), dict(at_s=2, roll="stop")]):
            with self.assertRaisesRegex(ValueError, "at most once and be last"):
                nagra.splice({"A": np.ones(SR)}, changes, {"A": cfg}, np.random.default_rng(1))

    def test_silent_roll_hiss_matches_configured_rms(self):
        cfg = steady()
        y, _ = nagra.render([("guitar", np.zeros(3 * SR))], {"A": {}}, [], cfg, np.zeros(1), 1)
        db = 20 * np.log10(np.sqrt(np.mean(y[SR:-SR] ** 2)))
        self.assertLess(abs(db - cfg["tape"]["hiss_dbfs"]), 1)

    def test_wow_on_one_kilohertz_tone_matches_cents(self):
        cfg = steady()
        cfg["wow"].update(cents=6, wander=0)
        x = np.sin(2 * np.pi * 1000 * np.arange(12 * SR) / SR)
        with patch.object(nagra, "playback_colour", side_effect=lambda x, *args: x):
            y, _ = nagra.splice({"A": x}, [], {"A": cfg}, np.random.default_rng(1))
        phase = np.unwrap(np.angle(hilbert(y)))
        hz = np.diff(phase) * SR / (2 * np.pi)
        cents = 1200 * np.log2(hz[SR:-SR] / 1000)
        measured = np.std(cents) * np.sqrt(2)
        self.assertGreater(measured, 3)
        self.assertLess(measured, 12)

    def test_mono_presets_render_byte_exact(self):
        import hashlib, platform
        rng = np.random.default_rng(42)
        t = np.arange(SR * 2) / SR
        s1 = 0.2 * np.sin(2 * np.pi * 220 * t) * np.exp(-0.5 * t)
        s2 = 0.15 * np.sin(2 * np.pi * 550 * t) * np.exp(-0.8 * t)
        ir = rng.normal(size=SR) * np.exp(-np.arange(SR) / SR * np.log(1000))
        ir /= np.linalg.norm(ir)
        cfg_base = nagra.load_config()
        darwin_arm64 = {
            None: "ea4a44169e30cb60d659bda71713b0e116de9c387d75e715abb67c803ec3cbd8",
            "stage": "938c21ddfa0259cfb9917dc1efd60ac763dd7500c6638571003e0102a4b88802",
            "basement": "ac78b1788162eb3daaf65e042d8a62cba912de318be228e7adc065adc9139c4a",
        }
        for preset, digest in darwin_arm64.items():
            cfg = nagra.preset_config(cfg_base, preset)
            y, _ = nagra.render(
                [("a", s1), ("b", s2)],
                {"A": {"distances": {"a": 1.2, "b": 2.5}}},
                [], cfg, ir, 1969, SR,
            )
            # Direct mono path identity holds on every platform/BLAS.
            direct_rng = np.random.default_rng(np.random.SeedSequence([1969, 0x7A9E]))
            roll_ir = nagra.shape_room_ir(ir, cfg["room"].get("rt60_s"), SR)
            rec = nagra.record(nagra.mic([s1, s2], [1.2, 2.5], cfg, roll_ir, direct_rng, SR), cfg, SR)
            y_direct, _ = nagra.splice({"A": rec}, [], {"A": cfg}, direct_rng, SR)
            np.testing.assert_array_equal(y, y_direct)
            if sys.platform == "darwin" and platform.machine() == "arm64":
                self.assertEqual(hashlib.sha256(y.tobytes()).hexdigest(), digest)
            if preset == "stage":
                ys = nagra.transfer_stereo(y, cfg["transfer"], SR)
                if sys.platform == "darwin" and platform.machine() == "arm64":
                    self.assertEqual(
                        hashlib.sha256(ys.tobytes()).hexdigest(),
                        "cab046389953de7001c08dce82300a877a62b0f3b11100207aa1c7e8abaebce6",
                    )

    def test_preset_names_lists_mono_and_stereo_presets(self):
        names = nagra.preset_names()
        for expected in ("stage", "basement", "four-track", "closet", "hall"):
            self.assertIn(expected, names)

    def test_stereo_presets_seed_reproducibility_and_width_ordering(self):
        cfg_base = nagra.load_config()
        sr = SR
        t = np.arange(sr) / sr
        s1 = 0.2 * np.sin(2 * np.pi * 330 * t) * np.exp(-0.4 * t)
        s2 = 0.2 * np.sin(2 * np.pi * 660 * t) * np.exp(-0.5 * t)
        stems = [("left_guitar", s1), ("right_piano", s2), ("center_bass", 0.2 * np.sin(2 * np.pi * 110 * t))]
        roll = {"A": {"pans": {"left_guitar": -0.35, "right_piano": 0.35, "center_bass": 0.0}}}
        widths = {}
        for name in ("four-track", "closet", "hall"):
            cfg = nagra.preset_config(cfg_base, name)
            y1, rep = nagra.render(stems, roll, [], cfg, None, 1969, sr)
            y2, _ = nagra.render(stems, roll, [], cfg, None, 1969, sr)
            y3, _ = nagra.render(stems, roll, [], cfg, None, 1970, sr)
            self.assertEqual(y1.ndim, 2)
            self.assertEqual(y1.shape[1], 2)
            self.assertTrue(np.all(np.isfinite(y1)))
            self.assertEqual(rep["channels"], 2)
            np.testing.assert_array_equal(y1, y2)
            self.assertFalse(np.array_equal(y1, y3))
            m = 0.5 * (y1[:, 0] + y1[:, 1])
            s = 0.5 * (y1[:, 0] - y1[:, 1])
            widths[name] = 10 * np.log10((np.dot(s, s) + 1e-30) / (np.dot(m, m) + 1e-30))
        self.assertGreater(widths["closet"], widths["four-track"] + 2.0)
        self.assertGreater(widths["closet"], widths["hall"] + 1.5)

    def test_stereo_low_mono_centers_bass_without_collapsing_mids(self):
        cfg = nagra.preset_config(nagra.load_config(), "closet")
        cfg["room"]["wet_db"] = -300.0
        cfg["room"]["tone_dbfs"] = None
        cfg["tape"]["hiss_dbfs"] = -300.0
        cfg["tape"]["crosstalk_db"] = -200.0
        cfg["wow"]["cents"] = cfg["flutter"]["cents"] = 0.0
        sr = SR
        t = np.arange(sr) / sr
        low = 0.2 * np.sin(2 * np.pi * 65 * t)
        mid = 0.2 * np.sin(2 * np.pi * 800 * t)
        roll = {"A": {"pans": {"bass": -0.5, "guitar": 0.5}}}
        y, _ = nagra.render([("bass", low), ("guitar", mid)], roll, [], cfg, np.zeros((1, 2)), 7, sr)
        m, s = 0.5 * (y[:, 0] + y[:, 1]), 0.5 * (y[:, 0] - y[:, 1])
        # Bandpass 40-100 Hz vs 500-1200 Hz
        lo_sos = nagra.butter_sos(2, [40, 100], "bandpass", sr)
        hi_sos = nagra.butter_sos(2, [500, 1200], "bandpass", sr)
        from scipy.signal import sosfilt
        sm_lo = 10 * np.log10(np.sum(sosfilt(lo_sos, s) ** 2) / (np.sum(sosfilt(lo_sos, m) ** 2) + 1e-30))
        sm_hi = 10 * np.log10(np.sum(sosfilt(hi_sos, s) ** 2) / (np.sum(sosfilt(hi_sos, m) ** 2) + 1e-30))
        self.assertLess(sm_lo, sm_hi - 3.0)

    def test_shape_room_ir_hf_damping_decays_highs_faster_than_mids(self):
        sr = 24_000
        rng = np.random.default_rng(11)
        t = np.arange(sr * 3) / sr
        ir = np.column_stack([rng.normal(size=len(t)), rng.normal(size=len(t))]) * np.exp(-t * np.log(1000) / 1.5)[:, None]
        shaped = nagra.shape_room_ir(ir, rt60_s=1.2, sr=sr, hf_damping_hz=1800, hf_rt60_ratio=0.45)
        from scipy.signal import sosfilt
        lo = sosfilt(nagra.butter_sos(2, [300, 1400], "bandpass", sr), shaped[:, 0])
        hi = sosfilt(nagra.butter_sos(2, [2500, 7000], "bandpass", sr), shaped[:, 0])

        def measure_rt60(sig):
            e = np.cumsum((sig ** 2)[::-1])[::-1]
            db = 10 * np.log10(np.maximum(e / e[0], 1e-30))
            mask = (db <= -5) & (db >= -25)
            return -60 / np.polyfit(np.flatnonzero(mask) / sr, db[mask], 1)[0]

        rt_lo = measure_rt60(lo)
        rt_hi = measure_rt60(hi)
        self.assertAlmostEqual(rt_lo, 1.2, delta=0.12)
        self.assertLess(rt_hi, rt_lo * 0.65)

    def test_plate_and_spring_sends_produce_distinct_finite_tails(self):
        sr = 16_000
        rng = np.random.default_rng(3)
        plate = nagra.reverb_send_ir({"kind": "plate", "rt60_s": 1.0, "width": 0.2}, rng, sr)
        spring = nagra.reverb_send_ir({"kind": "spring", "rt60_s": 1.0, "width": 0.6}, rng, sr)
        none = nagra.reverb_send_ir({"kind": "none"}, rng, sr)
        self.assertEqual(plate.shape[1], 2)
        self.assertEqual(spring.shape[1], 2)
        self.assertEqual(none.shape, (1, 2))
        self.assertEqual(np.count_nonzero(none), 0)
        self.assertTrue(np.all(np.isfinite(plate)) and np.all(np.isfinite(spring)))
        self.assertAlmostEqual(np.sqrt(np.sum(plate ** 2) / 2), 1.0, places=5)
        self.assertAlmostEqual(np.sqrt(np.sum(spring ** 2) / 2), 1.0, places=5)
        with self.assertRaisesRegex(ValueError, "unknown reverb send kind"):
            nagra.reverb_send_ir({"kind": "cathedral"}, rng, sr)

    def test_four_track_compresses_peaks_more_than_hall(self):
        sr = SR
        t = np.arange(sr * 2) / sr
        # Bursty percussive+tonal probe with loud and quiet sections
        env = np.where(t < 1.0, 0.15, 0.65) * (1.0 + 3.0 * np.exp(-((t % 0.25) / 0.015)))
        sig = env * np.sin(2 * np.pi * 440 * t)
        cfg_base = nagra.load_config()
        crests = {}
        for name in ("four-track", "hall"):
            cfg = nagra.preset_config(cfg_base, name)
            y, _ = nagra.render([("probe", sig)], {"A": {}}, [], cfg, np.zeros((1, 2)), 9, sr)
            mono = 0.5 * (y[:, 0] + y[:, 1])
            rms = np.sqrt(np.mean(mono ** 2))
            crests[name] = 20 * np.log10(np.max(np.abs(mono)) / (rms + 1e-20))
        self.assertLess(crests["four-track"], crests["hall"] - 0.8)

    def test_render_tape_stereo_ending_and_transfer_rejection(self):
        import json, tempfile
        from scipy.io import wavfile
        from soundbench.scripts import render_tape
        sr = SR
        t = np.arange(sr * 3) / sr
        tone = np.zeros(sr * 6, dtype=np.float32)
        tone[: len(t)] = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            stem_wav = tmp_p / "stem.wav"
            wavfile.write(stem_wav, sr, (tone * (2 ** 31 - 1)).astype("<i4"))
            out_wav = tmp_p / "out.wav"
            manifest = {
                "stems": [{"name": "guitar", "wav": str(stem_wav), "gain_db": 0.0, "pan": -0.4, "room_send": 0.4, "send": 0.5}],
                "rolls": {"A": {}},
                "changes": [],
                "seed": 123,
                "ir": None,
                "preset": "closet",
                "output": str(out_wav),
                "ending": {"below_median_db": -35, "tail_s": 1.5, "hiss_fade_s": 0.5},
            }
            mpath = tmp_p / "m.json"
            mpath.write_text(json.dumps(manifest))
            render_tape.main([str(mpath)])
            rate, pcm = wavfile.read(out_wav)
            self.assertEqual(rate, sr)
            self.assertEqual(pcm.ndim, 2)
            self.assertEqual(pcm.shape[1], 2)
            self.assertFalse(np.array_equal(pcm[:, 0], pcm[:, 1]))
            # Transfer stereo layer is mono-only
            manifest["transfer"] = True
            mpath.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "mono tape presets"):
                render_tape.main([str(mpath)])

    def test_sunlit_targets_load_and_compare(self):
        from soundbench.scripts import mix_targets
        album = mix_targets.load_targets()
        self.assertIn("bands_2000_4000_db", album)
        for p in ("four-track", "closet", "hall"):
            t = mix_targets.load_targets(preset=p)
            self.assertIn("side_mid_db", t)
            self.assertIn("lra_lu", t)
            self.assertIn("rt60_s", t)
        rows = mix_targets.compare_to_targets(
            {"bands_40_125_db": -6.5, "low_side_mid_db": -12.0}, album
        )
        by_key = {r["metric"]: r for r in rows}
        self.assertTrue(by_key["bands_40_125_db"]["in_band"])
        self.assertTrue(by_key["low_side_mid_db"]["in_band"])

    def test_shape_room_ir_preserves_stereo_correlation_and_flat_lr4_crossover(self):
        sr = 24_000
        rng = np.random.default_rng(17)
        t = np.arange(sr * 2) / sr
        base = rng.normal(size=len(t)) * np.exp(-t * np.log(1000) / 0.5)
        side = rng.normal(size=len(t)) * np.exp(-t * np.log(1000) / 0.5) * 0.3
        ir = np.column_stack((base + side, base - side))
        corr_in = float(np.corrcoef(ir[:, 0], ir[:, 1])[0, 1])
        # Both lengthening (0.5 -> 1.2) and shortening (0.5 -> 0.25) preserve high correlation.
        for target in (1.2, 0.25):
            shaped = nagra.shape_room_ir(ir, rt60_s=target, sr=sr)
            corr_out = float(np.corrcoef(shaped[:, 0], shaped[:, 1])[0, 1])
            self.assertGreater(corr_out, corr_in - 0.05)
        # LR4 crossover sums 0.00 dB flat at fc when ratio=1 (verified directly on impulse).
        fc = 2000.0
        imp = np.zeros(4096); imp[0] = 1.0
        lp2 = nagra.butter_sos(2, fc, "lowpass", sr)
        hp2 = nagra.butter_sos(2, fc, "highpass", sr)
        from scipy.signal import sosfilt
        summed = sosfilt(lp2, sosfilt(lp2, imp)) + sosfilt(hp2, sosfilt(hp2, imp))
        mag_db = 20 * np.log10(np.abs(np.fft.rfft(summed)) + 1e-30)
        self.assertLess(float(np.max(np.abs(mag_db))), 0.05)

    def test_bformat_decoding_respects_fuma_and_ambix_axes(self):
        import tempfile
        from scipy.io import wavfile
        sr = SR
        n = sr // 2
        t = np.arange(n) / sr
        sig = np.exp(-t * 15) * np.sin(2 * np.pi * 500 * t)
        # Pure front (W + X, zero Y) in FuMa must decode to identical L and R.
        fuma_front = np.column_stack((sig, sig, np.zeros(n), np.zeros(n)))
        fuma_side = np.column_stack((sig, np.zeros(n), sig, np.zeros(n)))
        ambix_front = np.column_stack((sig, np.zeros(n), np.zeros(n), sig))
        with tempfile.TemporaryDirectory() as tmp:
            p1, p2, p3 = Path(tmp) / "ff.wav", Path(tmp) / "fs.wav", Path(tmp) / "af.wav"
            for p, arr in ((p1, fuma_front), (p2, fuma_side), (p3, ambix_front)):
                wavfile.write(p, sr, arr.astype(np.float32))
            y_ff = nagra.room_ir_stereo(p1, 0.0, sr, bformat="fuma")
            y_fs = nagra.room_ir_stereo(p2, 0.0, sr, bformat="fuma")
            y_af = nagra.room_ir_stereo(p3, 0.0, sr, bformat="ambix")
            np.testing.assert_allclose(y_ff[:, 0], y_ff[:, 1], atol=1e-6)
            np.testing.assert_allclose(y_af[:, 0], y_af[:, 1], atol=1e-6)
            self.assertGreater(np.linalg.norm(y_fs[:, 0] - y_fs[:, 1]), 0.3)
            # Mono IR file stays 1D so _ensure_stereo_ir decorrelates it to stereo.
            pm = Path(tmp) / "mono.wav"
            wavfile.write(pm, sr, sig.astype(np.float32))
            ir_m = nagra.room_ir_stereo(pm, 0.0, sr)
            self.assertEqual(ir_m.ndim, 1)
            ir_st = nagra._ensure_stereo_ir(ir_m, {"stereo_width": 0.7}, np.random.default_rng(1), sr)
            self.assertGreater(np.linalg.norm(ir_st[:, 0] - ir_st[:, 1]), 0.1)

    def test_bus_compressor_attack_invariant_to_preceding_silence(self):
        sr = SR
        t_cfg = {"comp_ratio": 2.5, "comp_threshold_db": -20.0, "comp_attack_ms": 25.0, "comp_release_ms": 220.0}
        step = np.full((sr // 2, 2), 0.3, dtype=np.float64)
        padded = np.vstack((np.zeros((sr, 2), dtype=np.float64), step))
        y_start = nagra._bus_compress_stereo(step, t_cfg, sr)
        y_after = nagra._bus_compress_stereo(padded, t_cfg, sr)[sr:]
        np.testing.assert_allclose(y_start, y_after, atol=1e-12)

    def test_spring_send_echo_trains_dominate_and_disperse(self):
        sr = SR
        from scipy.signal import group_delay, sosfilt
        disp = nagra._allpass_dispersion_sos(sr, n_sections=24, f_center=1700.0, radius=0.86)
        freqs = np.linspace(300.0, 4000.0, 200)
        gd_tot = np.zeros_like(freqs)
        for sec in disp:
            _, gd = group_delay((sec[:3], sec[3:]), w=freqs, fs=sr)
            gd_tot += gd
        spread_ms = float((np.max(gd_tot) - np.min(gd_tot)) / sr * 1000.0)
        self.assertGreater(spread_ms, 5.0)
        ir = nagra.reverb_send_ir({"kind": "spring", "rt60_s": 1.2, "width": 0.55}, np.random.default_rng(42), sr)
        self.assertTrue(np.all(np.isfinite(ir)))
        self.assertAlmostEqual(np.sqrt(np.sum(ir ** 2) / 2), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
