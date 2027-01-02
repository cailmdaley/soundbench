#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["mido>=1.3,<2", "numpy>=1.26", "numba>=0.61", "scipy>=1.11"]
# ///
"""Render one shared physical electric guitar into source-attributed studio stems."""
from __future__ import annotations

import math
from pathlib import Path
import time

import mido
import numpy as np
from scipy.signal import lfilter

from soundbench.scripts.models.amplifier import load_amp_preset
from soundbench.scripts.models.electric_guitar import (
    SR, assign_string, configure, load_config, note, render, strum,
)
from soundbench.scripts.paths import merged, preset_path
from soundbench.scripts.perform import TempoMap
from soundbench.scripts.render_common import (
    check_options,
    config_digest,
    load_manifest,
    validate_gain,
    write_metrics,
    write_pcm32_wav,
)
from soundbench.scripts.render_guitar import schedule_guitar
from soundbench.scripts.render_model import assignment_statistics


def _cc_curve(midi, indices, tempo, control, n_samples, default_val, scale_fn):
    """Build a smoothed per-sample control curve across the guitar's MIDI tracks."""
    pts = []
    for index in indices:
        tick = 0
        for msg in midi.tracks[index]:
            tick += msg.time
            if msg.type == "control_change" and msg.control == control:
                pts.append((tempo.seconds_at(tick), msg.value))
    if not pts:
        return None
    pts.sort(key=lambda x: x[0])
    arr = np.full(n_samples, float(default_val), dtype=np.float64)
    for t_s, val in pts:
        idx = max(0, min(n_samples, round(t_s * SR)))
        if idx < n_samples:
            arr[idx:] = float(scale_fn(val))
    # 15 ms one-pole smoother eliminates zipper steps without smearing intent.
    a = math.exp(-1.0 / max(1.0, 0.015 * SR))
    zi = np.array([arr[0] * a])
    smoothed, _ = lfilter([1.0 - a], [1.0, -a], arr, zi=zi)
    return smoothed


def _effective_amp(config):
    amp_eff = dict(config.get("amp", {}))
    if "preset" in amp_eff:
        amp_eff = merged(load_amp_preset(amp_eff["preset"]), {k: v for k, v in amp_eff.items() if k != "preset"})
    return amp_eff


def _apply_pitchwheel(performed, indices, names, tempo, events, assignment, config):
    max_bend = max(0.0, float(config["strings"]["max_bend_semitones"]))
    if max_bend <= 0.0:
        return
    for owner, index in enumerate(indices):
        tick = 0
        for msg in performed.tracks[index]:
            tick += msg.time
            if msg.type == "pitchwheel":
                t = tempo.seconds_at(tick)
                semi = max_bend * (msg.pitch / 8192.0)
                for rec in assignment:
                    if rec["track"] == names[index] and rec["time_s"] <= t < rec["off_time_s"]:
                        target = rec["pitch"] + semi
                        try:
                            assign_string(target, config, rec["string"])
                        except ValueError:
                            continue
                        events.append([round(t * SR), 2, rec["string"] - 1, owner, target, 0, round(0.012 * SR), 0, 0, 0, rec["token"]])


def schedule(performed, score, settings, indices, config):
    tail = float(config["engine"]["tail_seconds"])
    amp_eff = _effective_amp(config)
    spring_cfg = amp_eff.get("spring", {})
    if spring_cfg.get("mix", 0.0) > 0.0 and not amp_eff.get("bypass", False):
        tail = max(tail, min(6.0, 1.35 * float(spring_cfg.get("decay_s", 2.0))))
    return schedule_guitar(
        performed, score, settings, indices, config,
        prefix="electric_guitar", assign_fn=assign_string, note_fn=note, strum_fn=strum,
        allow_barre=True, extra_hardness={"bright": 2},
        extra_events=lambda p, idx, nm, tm, ev, asg: _apply_pitchwheel(p, idx, nm, tm, ev, asg, config),
        tail_seconds=tail, finish_margin=min(1.0, tail * 0.45),
    )


def main():
    manifest, data = load_manifest(__doc__)
    options = data["settings"].get("electric_guitar_model", {})
    allowed_opts = {
        "preset", "output_gain", "tuning", "capo", "tone", "bright", "drive",
        "tremolo_depth", "tremolo_rate_hz", "spring_mix", "bypass_amp",
    }
    check_options(options, allowed_opts, "electric_guitar_model")
    path = preset_path("electric-guitar", options.get("preset"))
    c = configure(load_config(path), options.get("tuning"), options.get("capo", 0))
    if "output_gain" in options:
        c["engine"]["output_gain"] = validate_gain(options["output_gain"])
    if "tone" in options:
        c["pickup"]["tone"] = float(options["tone"])
    for key in ("bright", "drive"):
        if key in options:
            c["amp"][key] = float(options[key])
    if "bypass_amp" in options:
        c["amp"]["bypass"] = bool(options["bypass_amp"])
    if "tremolo_depth" in options:
        c["amp"].setdefault("tremolo", {})["depth"] = float(options["tremolo_depth"])
    if "tremolo_rate_hz" in options:
        c["amp"].setdefault("tremolo", {})["rate_hz"] = float(options["tremolo_rate_hz"])
    if "spring_mix" in options:
        c["amp"].setdefault("spring", {})["mix"] = float(options["spring_mix"])

    performed, score = mido.MidiFile(data["performed_midi"]), mido.MidiFile(data["score_midi"])
    indices = [job["index"] for job in data["jobs"]]
    tempo = TempoMap(performed)
    amp_eff = _effective_amp(c)
    has_spring_cc = any(
        msg.type == "control_change" and msg.control == 91 and msg.value > 0
        for idx in indices for msg in performed.tracks[idx]
    )
    if has_spring_cc and amp_eff.get("spring", {}).get("mix", 0.0) == 0.0:
        c["amp"].setdefault("spring", {})["mix"] = 0.01  # ensure spring tail window is allocated

    events, seconds, assignment = schedule(performed, score, data["settings"], indices, c)
    n_samples = round(seconds * SR)
    spring_curve = _cc_curve(performed, indices, tempo, 91, n_samples, amp_eff.get("spring", {}).get("mix", 0.0), lambda v: v / 127.0)
    trem_depth = _cc_curve(performed, indices, tempo, 92, n_samples, amp_eff.get("tremolo", {}).get("depth", 0.0), lambda v: v / 127.0)
    trem_rate = _cc_curve(performed, indices, tempo, 94, n_samples, amp_eff.get("tremolo", {}).get("rate_hz", 4.6), lambda v: 0.5 + 9.5 * v / 127.0)
    expr_curve = _cc_curve(performed, indices, tempo, 11, n_samples, 1.0, lambda v: v / 127.0)
    bright_curve = _cc_curve(performed, indices, tempo, 75, n_samples, amp_eff.get("bright", 0.0), lambda v: v / 127.0)
    in_base = float(amp_eff.get("input_gain", 1.0))
    push_scale = _cc_curve(performed, indices, tempo, 1, n_samples, 1.0, lambda v: 0.7 + 2.3 * v / 127.0)
    input_gain_curve = (in_base * push_scale) if push_scale is not None else None
    tone_override = next(
        (msg.value / 127.0 for idx in indices for msg in performed.tracks[idx] if msg.type == "control_change" and msg.control == 74),
        None,
    )

    render([], 0.001, len(indices), c)
    start = time.perf_counter()
    audio = render(
        events, seconds, len(indices), c,
        tone=tone_override, input_gain=input_gain_curve, bright=bright_curve,
        tremolo_depth=trem_depth, tremolo_rate_hz=trem_rate, spring_mix=spring_curve,
    )
    if push_scale is not None:
        audio = audio / np.sqrt(push_scale)[None, :]
    if expr_curve is not None:
        audio = audio * expr_curve[None, :]
    elapsed = time.perf_counter() - start
    digest = config_digest(path, options)
    stems = {}
    for owner, job in enumerate(data["jobs"]):
        write_pcm32_wav(Path(job["output"]), audio[owner])
        stems[str(job["index"])] = dict(engine="model", model="electric-guitar", parameters=str(path),
                                        parameters_sha256=digest, overrides=options)
    metrics = dict(
        stems=stems, audio_seconds=seconds, render_seconds=elapsed,
        realtime_factor=seconds / max(elapsed, 1e-9), assignment=assignment,
        peak=float(np.max(np.abs(audio), initial=0)), assignment_statistics=assignment_statistics(events),
    )
    write_metrics(
        manifest, metrics,
        f"Electric guitar ({path.stem}): {seconds:.2f}s in {elapsed:.3f}s ({seconds / max(elapsed, 1e-9):.1f}x realtime)",
    )


if __name__ == "__main__":
    main()
