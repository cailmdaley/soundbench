#!/usr/bin/env python3
"""Measure an audio master and compare it against Sunlit's album or chain targets.

Usage:
    uv run python -m soundbench.scripts.mix_targets path/to/master.wav [--preset hall]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import welch

from soundbench.scripts.paths import ROOMS

TARGETS_PATH = ROOMS / "sunlit-targets.toml"
SR = 48_000
BANDS = [
    ("bands_40_125_db", 40, 125),
    ("bands_125_300_db", 125, 300),
    ("bands_300_2000_db", 300, 2000),
    ("bands_2000_4000_db", 2000, 4000),
    ("bands_4000_8000_db", 4000, 8000),
    ("bands_8000_16000_db", 8000, 16000),
]


def load_targets(path: Path = TARGETS_PATH, preset: str | None = None) -> dict:
    data = tomllib.loads(Path(path).read_text())
    if preset is None:
        return data["album"]
    if preset not in data.get("preset", {}):
        raise ValueError(f"unknown target preset: {preset}")
    return data["preset"][preset]


def _read_stereo_48k(path: Path) -> tuple[np.ndarray, int]:
    try:
        x, sr = sf.read(path, dtype="float64", always_2d=True)
        if sr == SR:
            if x.shape[1] == 1:
                x = np.repeat(x, 2, axis=1)
            return x[:, :2], sr
    except Exception:
        pass
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path),
        "-f", "f64le", "-ar", str(SR), "-ac", "2", "-",
    ])
    return np.frombuffer(raw, dtype=np.float64).reshape(-1, 2), SR


def _ebur128(path: Path) -> dict[str, float | None]:
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"],
        stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True,
    ).stderr
    tail = out[out.rfind("Summary:"):] if "Summary:" in out else out

    def grab(pat: str) -> float | None:
        m = re.search(pat, tail)
        return float(m.group(1)) if m else None

    i = grab(r"I:\s*(-?[\d.]+)\s*LUFS")
    lra = grab(r"LRA:\s*(-?[\d.]+)\s*LU")
    tp = grab(r"Peak:\s*(-?[\d.]+)\s*dBFS")
    plr = round(tp - i, 2) if (i is not None and tp is not None) else None
    return {"integrated_lufs": i, "lra_lu": lra, "true_peak_dbtp": tp, "plr_db": plr}


def _measure_stop_rt60(mono: np.ndarray, sr: int = SR) -> float | None:
    """Estimate median broadband stop decay RT60 from clean >=10 dB musical releases."""
    win, hop = round(0.02 * sr), round(0.005 * sr)
    if len(mono) < win + 160 * hop:
        return None
    cs = np.r_[0.0, np.cumsum(mono ** 2)]
    starts = np.arange(0, len(mono) - win + 1, hop)
    db = 10.0 * np.log10(np.maximum((cs[starts + win] - cs[starts]) / win, 1e-30))
    t = starts / sr
    nz = db[db > -90.0]
    if len(nz) < 20:
        return None
    p95 = float(np.percentile(nz, 95))
    floor_db = float(np.percentile(nz, 3))
    rts = []
    i = 30
    while i < len(db) - 160:
        if db[i] >= p95 - 18.0 and db[i] == np.max(db[i - 30 : i + 10]):
            if db[i] - float(np.min(db[i + 5 : i + 160])) >= 10.0:
                hi, lo = db[i] - 3.0, max(db[i] - 23.0, floor_db + 6.0)
                if hi - lo >= 8.0:
                    st, sd, rmin = [], [], db[i]
                    for k in range(1, min(len(db) - i, 700)):
                        v = db[i + k]
                        if v < rmin:
                            rmin = v
                        elif v > rmin + 3.5:
                            break
                        if v <= lo:
                            st.append(t[i + k] - t[i]); sd.append(v); break
                        if v <= hi:
                            st.append(t[i + k] - t[i]); sd.append(v)
                    if len(st) >= 6 and (sd[0] - sd[-1]) >= 7.5:
                        st_a, sd_a = np.array(st), np.array(sd)
                        slope, intercept = np.polyfit(st_a, sd_a, 1)
                        if slope < -5.0:
                            r2 = 1.0 - float(np.sum((sd_a - (slope * st_a + intercept)) ** 2)) / (
                                float(np.sum((sd_a - np.mean(sd_a)) ** 2)) + 1e-30
                            )
                            rt = -60.0 / slope
                            if r2 >= 0.82 and 0.08 <= rt <= 6.0:
                                rts.append(rt)
                                i += 30
                                continue
        i += 4
    return round(float(np.median(rts)), 3) if rts else None


def measure_master(path: Path) -> dict[str, float | None]:
    x, sr = _read_stereo_48k(path)
    mid = 0.5 * (x[:, 0] + x[:, 1])
    side = 0.5 * (x[:, 0] - x[:, 1])

    f, pxx = welch(mid, fs=sr, nperseg=8192)
    tot = float(np.trapezoid(pxx, f)) + 1e-30
    out: dict[str, float | None] = {}
    for key, lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        e = float(np.trapezoid(pxx[m], f[m]))
        out[key] = round(10 * math.log10(e / tot + 1e-18), 2)

    m_c = (f >= 40) & (f <= 18000)
    out["centroid_hz"] = round(float(np.trapezoid(f[m_c] * pxx[m_c], f[m_c]) /
                                     (np.trapezoid(pxx[m_c], f[m_c]) + 1e-30)), 1)

    _, p_s = welch(side, fs=sr, nperseg=8192)
    out["side_mid_db"] = round(10 * math.log10((float(np.dot(side, side)) + 1e-30) /
                                               (float(np.dot(mid, mid)) + 1e-30)), 2)
    m_lo = (f >= 40) & (f < 125)
    out["low_side_mid_db"] = round(10 * math.log10((float(np.trapezoid(p_s[m_lo], f[m_lo])) + 1e-30) /
                                                   (float(np.trapezoid(pxx[m_lo], f[m_lo])) + 1e-30)), 2)

    # Loud-block amplitude ratio (saturation proxy)
    win = round(0.4 * sr)
    hop = round(0.2 * sr)
    starts = np.arange(0, max(1, len(mid) - win + 1), hop)
    rms = np.array([math.sqrt(float(np.mean(mid[s:s + win] ** 2)) + 1e-30) for s in starts])
    nz = rms[rms > 1e-4]
    if len(nz) >= 4:
        p95_rms = float(np.percentile(nz, 95))
        act = rms >= max(1e-4, p95_rms * 10 ** (-25 / 20))
        q80, q98 = np.percentile(rms[act], [80, 98])
        loud_idx = np.flatnonzero(act & (rms >= q80) & (rms <= q98))[:80]
        loud_sig = np.concatenate([mid[starts[i]:starts[i] + win] for i in loud_idx]) if len(loud_idx) else mid
        abs_l = np.abs(loud_sig)
        out["p999_over_p95"] = round(float(np.percentile(abs_l, 99.9)) / (float(np.percentile(abs_l, 95)) + 1e-30), 3)
    else:
        out["p999_over_p95"] = None

    out["rt60_s"] = _measure_stop_rt60(mid, sr)
    out.update(_ebur128(path))
    return out


def compare_to_targets(measured: dict, targets: dict) -> list[dict]:
    rows = []
    for key, bound in targets.items():
        if key == "low_side_mid_max_db":
            val = measured.get("low_side_mid_db")
            ok = val is not None and val <= bound
            rows.append({"metric": "low_side_mid_db", "value": val, "target": [None, bound], "in_band": ok})
        elif isinstance(bound, list) and len(bound) == 2:
            val = measured.get(key)
            ok = None if val is None else (bound[0] <= val <= bound[1])
            rows.append({"metric": key, "value": val, "target": bound, "in_band": ok})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("audio", type=Path)
    ap.add_argument("--preset", default=None, help="four-track, closet, hall (default: album envelope)")
    ap.add_argument("--targets", type=Path, default=TARGETS_PATH)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    measured = measure_master(args.audio)
    targets = load_targets(args.targets, args.preset)
    rows = compare_to_targets(measured, targets)
    if args.json:
        print(json.dumps({"audio": str(args.audio), "preset": args.preset, "measured": measured, "checks": rows}, indent=2))
        return 0
    scope = args.preset or "album"
    print(f"Mix target report ({scope}) for {args.audio.name}")
    for r in rows:
        lo, hi = r["target"]
        rng_s = f"<= {hi}" if lo is None else f"[{lo}, {hi}]"
        mark = "N/A " if r["in_band"] is None else ("OK  " if r["in_band"] else "OUT ")
        print(f"  {mark} {r['metric']:20s}: {str(r['value']):>8s}  target {rng_s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
