"""Parity and unit tests for JAX nonlinear oscillator twins and GPU global fitter."""
import json
import math
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from scipy.signal import butter, lfilter, sosfilt
from soundbench.scripts.models import chamber_winds as cw
from soundbench.scripts.models import fiddle, fiddle_player
from soundbench.scripts.models import jax_fit as jo
from soundbench.scripts.models.jax_fit import run_gpu_global_fit, run_gradient_fit
from soundbench.scripts.models.mallorca_winds import reed_formant
from soundbench.scripts.models.note_random import wind_noise

SR = 48000


def _rms_rel_err(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(b ** 2)), 1e-12))


def test_brass_scan_parity_f64_and_f32():
    c = cw.load_config("trumpet")
    rows = [dict(time=0.05, off=0.45, pitch=70, velocity=72)]
    p = cw.plan(rows, 0.5, c, "trumpet")
    n = len(p["breath"])
    bend = 2 ** (p["cents"] / 1200)
    noise = wind_noise(rows, n, SR, c["seed"], 0, 0)
    t_alpha = 1 - math.exp(-2 * math.pi * 500 / SR)
    mouth_noise = lfilter([t_alpha], [1, t_alpha - 1], noise) / math.sqrt(t_alpha / (2 - t_alpha))

    bb, ba = cw.bell(c, SR)
    vib_only = 2 ** ((p["vib_cents"] - p["bend_cents"]) / 1200)
    wheel_bend = 2 ** (p["bend_cents"] / 1200)
    bore_hz = cw.glide(p["bore_hz"], c["valve_s"], SR) * (vib_only ** 0.6) * wheel_bend
    note_hz = cw.glide(p["note_hz"], c["slur_s"] / 3, SR)
    delay = SR / bore_hz - cw.phase_delay(bb, ba, note_hz, SR) - cw.phase_delay([1, -1], [1, -0.9985], note_hz, SR)
    mouth = p["breath"] * (1 + c["noise"] * mouth_noise)
    seed = c["tongue"] * p["tongue"] * np.sin(2 * np.pi * np.cumsum(note_hz) / SR)
    lip_hz = note_hz * c["lip_ratio"] * bend

    cpu = cw._brass(delay, lip_hz, mouth, seed, SR, c["lip_q"], c["zeta"], bb, ba, c["bell_gain"], c["steepening"])

    # Float64 bit-close parity
    j64 = np.asarray(
        jo.brass_scan(
            jnp.asarray(delay, jnp.float64), jnp.asarray(lip_hz, jnp.float64),
            jnp.asarray(mouth, jnp.float64), jnp.asarray(seed, jnp.float64),
            SR, c["lip_q"], c["zeta"], jnp.asarray(bb, jnp.float64), jnp.asarray(ba, jnp.float64),
            c["bell_gain"], c["steepening"],
        )
    )
    assert _rms_rel_err(j64, cpu) < 1e-11

    # Float32 spectral parity (self-sustained oscillator phase can drift slightly in f32,
    # so check harmonic magnitude spectrum over steady state)
    j32 = np.asarray(
        jo.brass_scan(
            jnp.asarray(delay, jnp.float32), jnp.asarray(lip_hz, jnp.float32),
            jnp.asarray(mouth, jnp.float32), jnp.asarray(seed, jnp.float32),
            SR, c["lip_q"], c["zeta"], jnp.asarray(bb, jnp.float32), jnp.asarray(ba, jnp.float32),
            c["bell_gain"], c["steepening"],
        )
    )
    seg_c, seg_j = cpu[SR // 5:int(0.42 * SR)], j32[SR // 5:int(0.42 * SR)]
    sc = 20 * np.log10(np.abs(np.fft.rfft(seg_c * np.hanning(len(seg_c)))) + 1e-9)
    sj = 20 * np.log10(np.abs(np.fft.rfft(seg_j * np.hanning(len(seg_j)))) + 1e-9)
    strong = sc > sc.max() - 40
    assert np.median(np.abs(sc[strong] - sj[strong])) < 0.2


def test_clarinet_and_flute_scan_parity_f64():
    # Clarinet (above register break so register hole is active!)
    c = cw.load_config("clarinet")
    rows = [dict(time=0.05, off=0.35, pitch=74, velocity=72)]
    p = cw.plan(rows, 0.4, c, "clarinet")
    n = len(p["breath"])
    bend = 2 ** (p["cents"] / 1200)
    noise = wind_noise(rows, n, SR, c["seed"], 0, 0)
    t_alpha = 1 - math.exp(-2 * math.pi * 500 / SR)
    mouth_noise = lfilter([t_alpha], [1, t_alpha - 1], noise) / math.sqrt(t_alpha / (2 - t_alpha))
    g = math.exp(-2 * np.pi * c["loss_hz"] / SR)
    lb, la = np.array([c["loss_gain"] * (1 - g), 0.0]), np.array([1.0, -g])
    note_hz = cw.glide(p["note_hz"] * bend, 0.004, SR)
    bore_hz = cw.glide(p["bore_hz"] * bend, 0.004, SR)
    mode = p["mode"]
    one_way = SR / (4 * bore_hz) - cw.phase_delay(lb, la, note_hz, SR) / 2
    upper = np.where(mode > 1, SR / (4 * note_hz), one_way / 2)
    lower = one_way - upper
    hole = np.where(mode > 1, c["register_hz"], 0.0)

    cpu_cl = cw._clarinet(upper, lower, upper, lower, np.zeros(len(lower)), hole, c["register_loss"], p["breath"], c["noise"] * mouth_noise, SR, c["zeta"], lb, la, np.ones(1))
    jax_cl = np.asarray(
        jo.clarinet_scan(
            jnp.asarray(upper, jnp.float64), jnp.asarray(lower, jnp.float64),
            jnp.asarray(hole, jnp.float64), c["register_loss"],
            jnp.asarray(p["breath"], jnp.float64), jnp.asarray(c["noise"] * mouth_noise, jnp.float64),
            SR, c["zeta"], jnp.asarray(lb, jnp.float64), jnp.asarray(la, jnp.float64),
        )
    )
    assert _rms_rel_err(jax_cl, cpu_cl) < 1e-10

    # Flute
    cf = cw.load_config("flute")
    rows_f = [dict(time=0.05, off=0.35, pitch=72, velocity=72)]
    pf = cw.plan(rows_f, 0.4, cf, "flute")
    nf = len(pf["breath"])
    bend_f = 2 ** (pf["cents"] / 1200)
    gf = math.exp(-2 * np.pi * cf["loss_hz"] / SR)
    lbf, laf = np.array([cf["loss_gain"] * (1 - gf), 0.0]), np.array([1.0, -gf])
    nhz = cw.glide(pf["note_hz"] * bend_f, 0.004, SR)
    bhz = cw.glide(pf["bore_hz"] * bend_f, 0.004, SR)
    delay_f = SR / bhz - cw.phase_delay(lbf, laf, nhz, SR) - cw.phase_delay([1, -1], [1, -0.995], nhz, SR)
    speed_f = np.sqrt(pf["breath"] * (1 + pf["cents"] / 300))
    jdel = cf["jet_ratio"] * SR / nhz
    jnoise = cf["jet_noise"] * wind_noise(rows_f, nf, SR, cf["seed"], 0, 1, normal=True)
    jsmooth = 1 - np.exp(-2 * np.pi * cf["jet_lowpass"] * nhz / SR)

    cpu_fl = cw._flute(delay_f, jdel, jsmooth, speed_f, jnoise, SR, cf["jet_gain"], cf["jet_offset"], lbf, laf)
    jax_fl = np.asarray(
        jo.flute_scan(
            jnp.asarray(delay_f, jnp.float64), jnp.asarray(jdel, jnp.float64),
            jnp.asarray(jsmooth, jnp.float64), jnp.asarray(speed_f, jnp.float64),
            jnp.asarray(jnoise, jnp.float64), SR, cf["jet_gain"], cf["jet_offset"],
            jnp.asarray(lbf, jnp.float64), jnp.asarray(laf, jnp.float64),
        )
    )
    assert _rms_rel_err(jax_fl, cpu_fl) < 1e-11


def test_fiddle_four_and_single_scan_parity_f64():
    for preset_name, pitch, hyp in [("cello", 50, True), ("fiddle", 69, False)]:
        c = fiddle.load_config(fiddle.preset_path(preset_name))
        rows = [dict(time=0.0, off=0.25, pitch=pitch, velocity=90, vibrato=0)]
        notes, _ = fiddle.plan(rows, 0.3, c, 1, player=True)
        k = fiddle._Controls(notes, c, noise=True)(0, round(0.3 * SR))
        held = np.repeat(np.stack([k[name] for name in ("pitch", "force", "speed", "beta", "damping", "roughness", "excite")]), 2, axis=2)
        held[4] **= 0.5
        bank, phase, low = fiddle._loss(json.dumps(c["strings"], sort_keys=True))
        imp = np.array(c["strings"]["impedance"])

        cpu_out, cpu_stick, _ = fiddle._kernel(
            held[0], held[1], held[2], held[3], held[4], held[5], held[6],
            bank, phase, low, imp, c["strings"]["dispersion"], c["strings"]["coupling"],
            c["bow"]["mu_static"], c["bow"]["mu_dynamic"], c["bow"]["stribeck_velocity"],
            hyp, float(fiddle.RATE),
        )
        jax_out, jax_stick = jo.fiddle_four_scan(
            jnp.asarray(held[0], jnp.float64), jnp.asarray(held[1], jnp.float64),
            jnp.asarray(held[2], jnp.float64), jnp.asarray(held[3], jnp.float64),
            jnp.asarray(held[4], jnp.float64), jnp.asarray(held[5], jnp.float64),
            jnp.asarray(held[6], jnp.float64),
            jnp.asarray(bank, jnp.float64), jnp.asarray(phase, jnp.float64), low,
            jnp.asarray(imp, jnp.float64), c["strings"]["dispersion"], c["strings"]["coupling"],
            c["bow"]["mu_static"], c["bow"]["mu_dynamic"], c["bow"]["stribeck_velocity"],
            hyperbolic=hyp, rate=float(fiddle.RATE),
        )
        jax_out = np.asarray(jax_out)
        jax_stick = np.asarray(jax_stick, dtype=np.uint8)
        assert _rms_rel_err(jax_out, cpu_out) < 1e-11
        assert np.array_equal(jax_stick, cpu_stick)

        # Single-string parity on the active string (with coupling=0 exact, and with coupling>0 very close)
        s = notes[0]["string"]
        j1_out, j1_stick = jo.fiddle_single_scan(
            jnp.asarray(held[0, s], jnp.float64), jnp.asarray(held[1, s], jnp.float64),
            jnp.asarray(held[2, s], jnp.float64), jnp.asarray(held[3, s], jnp.float64),
            jnp.asarray(held[4, s], jnp.float64), jnp.asarray(held[5, s], jnp.float64),
            jnp.asarray(held[6, s], jnp.float64),
            jnp.asarray(bank, jnp.float64), jnp.asarray(phase, jnp.float64), low,
            float(imp[s]), c["strings"]["dispersion"], c["strings"]["coupling"],
            c["bow"]["mu_static"], c["bow"]["mu_dynamic"], c["bow"]["stribeck_velocity"],
            hyperbolic=hyp, rate=float(fiddle.RATE),
        )
        # Single-string ignores sympathetic energy returning from the 3 unbowed strings, so RMS rel err is ~1e-3
        assert _rms_rel_err(np.asarray(j1_out), cpu_out[s]) < 2e-2


def test_filter_responses_and_helmholtz_metrics_parity():
    rng = np.random.default_rng(42)
    x = rng.standard_normal(4096)
    nfft = 16384
    freqs = jnp.fft.rfftfreq(nfft, 1.0 / SR)
    z = jnp.exp(-2j * jnp.pi * freqs / SR)

    # 1st-order HP
    y_cpu = sosfilt(butter(1, 1000.0, btype="highpass", fs=SR, output="sos"), x)
    y_jax = np.asarray(jo.apply_freq_response(jnp.asarray(x), jo.butter1_hp_response(z, jnp.asarray(1000.0), SR), nfft))
    assert _rms_rel_err(y_jax, y_cpu) < 1e-6

    # 3rd-order LP
    y_cpu3 = sosfilt(butter(3, 4300.0, btype="lowpass", fs=SR, output="sos"), x)
    y_jax3 = np.asarray(jo.apply_freq_response(jnp.asarray(x), jo.butter3_lp_response(z, jnp.asarray(4300.0), SR), nfft))
    assert _rms_rel_err(y_jax3, y_cpu3) < 1e-6

    # Peaking EQ
    y_eq_cpu = lfilter(*reed_formant(1350.0, 9.5, SR, q=1.2), x)
    y_eq_jax = np.asarray(jo.apply_freq_response(jnp.asarray(x), jo.peaking_eq_response(z, jnp.asarray(1350.0), jnp.asarray(9.5), 1.2, SR), nfft))
    assert _rms_rel_err(y_eq_jax, y_eq_cpu) < 1e-6

    # Helmholtz metrics parity on realistic stick-slip pattern with 1- and 2-sample flickers
    t = np.arange(24000)
    period = 240  # 200 Hz at 48 kHz
    stick = (t % period) > 25
    stick[5::period] = True  # 1-sample flicker inside slip
    stick[10::period] = True
    stick[11::period] = True  # 2-sample flicker inside slip
    cpu_h = fiddle_player.helmholtz(stick, np.full(len(stick), 69 - 12 * np.log2(440 / 200)), SR)
    slips_j, stuck_j = jo.helmholtz_metrics_jax(jnp.asarray(stick), jnp.asarray(200.0), SR)
    assert abs(float(slips_j) - cpu_h["slips"]) < 1e-4
    assert abs(float(stuck_j) - cpu_h["stuck"]) < 1e-4


def test_gpu_global_fit_converges_on_nonconvex_benchmark():
    target = np.array([0.3, -0.7, 1.2, 0.5])
    bounds = [(-3.0, 3.0)] * 4

    def eval_batch(X):
        diff = X - target[None, :]
        # Multi-modal shifted Rastrigin + quadratic valley
        return np.sum(diff ** 2 + 0.5 * (1.0 - np.cos(2.0 * np.pi * diff)), axis=1)

    res = run_gpu_global_fit(
        eval_batch, bounds,
        sobol_samples=128, de_popsize=64, de_generations=25,
        cma_popsize=32, cma_generations=25, batch_size=64,
        seed=7, verbose=False,
    )
    assert res.fun < 1e-3
    assert np.allclose(res.x, target, atol=2e-2)


def test_wooden_corpus_slow_mod_and_gradient_fit():
    # Synthetic vibrating partial beating vs static sawtooth
    t = np.arange(SR, dtype=np.float64) / SR
    f0 = 220.0
    static = sum((1.0 / h) * np.sin(2 * np.pi * h * f0 * t) for h in range(1, 9))
    living = sum(
        (1.0 / h) * (1.0 + 0.35 * np.sin(2 * np.pi * (1.8 + 0.7 * h) * t + h)) * np.sin(2 * np.pi * h * f0 * t)
        for h in range(1, 9)
    )
    m_static = jo.partial_beating_metrics(static, f0, SR)
    m_living = jo.partial_beating_metrics(living, f0, SR)
    assert m_living["mean_mod_db"] > m_static["mean_mod_db"] + 1.0

    # Gradient fit converges on wooden-corpus modal parameters
    freqs = jnp.fft.rfftfreq(4096, 1.0 / SR)
    target_params = dict(
        knots_hz=jnp.geomspace(110.0, 12000.0, 8),
        env_db=jnp.zeros(8),
        mode_hz=jnp.array([240.0, 440.0, 1800.0]),
        mode_t60=jnp.array([0.05, 0.04, 0.025]),
        mode_amp=jnp.array([1.2, -0.8, 0.9]),
    )
    H_tgt = jnp.abs(jo.wooden_corpus_response_jax(freqs, target_params, SR))
    init = dict(mode_amp=jnp.zeros(3))

    def loss_fn(p):
        cand = dict(target_params, mode_amp=p["mode_amp"])
        H = jnp.abs(jo.wooden_corpus_response_jax(freqs, cand, SR))
        return jnp.mean((jnp.log(H + 1e-4) - jnp.log(H_tgt + 1e-4)) ** 2)

    g_res = run_gradient_fit(loss_fn, init, steps=120, lr=0.1, log_every=200, label="test_wood")
    assert g_res.fun < 1e-3


def test_read_pow2_float32_precision_at_large_indices():
    buf = jnp.arange(2048, dtype=jnp.float32)
    mask = jnp.int32(2047)
    pos = jnp.int32(20_000_000)
    delay = jnp.float32(123.375)
    got = float(jo.read_pow2(buf, pos, delay, mask))
    # Exact wrapped linear interpolation: idx1 = (pos - 123) & 2047, idx0 = (idx1 - 1) & 2047
    idx1 = (20_000_000 - 123) & 2047
    idx0 = (idx1 - 1) & 2047
    expected = 0.375 * idx0 + 0.625 * idx1
    assert abs(got - expected) < 1e-5
