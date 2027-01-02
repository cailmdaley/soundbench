#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["mido>=1.3,<2", "numpy>=1.26", "numba>=0.61", "scipy>=1.11"]
# ///
"""Render a physical drum kit manifest, preserving channel-local MIDI CC4."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import time

import mido
import numpy as np

from soundbench.scripts.models.drums import load_config, render
from soundbench.scripts.paths import preset_label, preset_path
from soundbench.scripts.render_common import (
    check_options,
    config_digest,
    extract_track_events,
    load_manifest,
    midi_end_seconds,
    validate_gain,
    write_metrics,
    write_pcm32_wav,
)


def gestures(midi, index):
    rows, ccs = extract_track_events(midi, index, controls=(4,), include_channel=True, error_prefix="drum")
    pedals = defaultdict(list)
    for t, _, value, channel in ccs:
        pedals[channel].append((t, value / 127))
    return rows, dict(pedals)


def selected_config(settings):
    options = settings.get("drums_model", {})
    check_options(options, {"preset", "output_gain", "seed"}, "drums_model")
    path = preset_path("drums", options.get("preset"))
    c = load_config(path)
    if "seed" in options:
        v = options["seed"]
        if type(v) is not int or v < 0:
            raise ValueError("invalid drums_model.seed")
        c["engine"]["seed"] = v
    if "output_gain" in options:
        c["engine"]["output_gain"] = validate_gain(options["output_gain"], max_gain=4, label="drums_model.output_gain")
    return c, path, config_digest(path, options)


def render_channels(rows, seconds, c, pedals):
    # Independent MIDI channels have independent pedals, but share mic geometry.
    channels = sorted({r["channel"] for r in rows})
    y = np.zeros((round(seconds * c["engine"]["sample_rate"]), 2))
    for channel in channels:
        y += render([r for r in rows if r["channel"] == channel], seconds, c, pedals.get(channel, []))
    return y


def main():
    manifest, data = load_manifest(__doc__)
    midi = mido.MidiFile(data["performed_midi"])
    c, path, digest = selected_config(data.get("settings", {}))
    seconds = midi_end_seconds(midi, c["engine"]["tail_seconds"])
    stems, played, peaks = {}, {}, {}
    start = time.perf_counter()
    for job in data["jobs"]:
        rows, pedals = gestures(midi, job["index"])
        audio = render_channels(rows, seconds, c, pedals)
        peak = float(np.max(abs(audio), initial=0))
        write_pcm32_wav(Path(job["output"]), audio, c["engine"]["sample_rate"], label="drum stem")
        index = str(job["index"])
        stems[index] = dict(engine="model", model="drums", parameters=preset_label(path),
                            parameters_sha256=digest, overrides=data.get("settings", {}).get("drums_model", {}))
        played[index] = dict(notes=rows, cc4=pedals)
        peaks[index] = peak
    metrics = dict(stems=stems, gestures=played, peaks=peaks,
                   render_seconds=time.perf_counter() - start, audio_seconds=seconds)
    write_metrics(manifest, metrics, f"Drums: {len(stems)} stem(s), {metrics['render_seconds']:.3f} s, peaks {peaks}")


if __name__ == "__main__":
    main()
