#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["mido>=1.3,<2", "numpy", "numba>=0.61", "scipy"]
# ///
"""Render plain MIDI piano notes/CC64/CC67 into source-attributed stereo stems."""
from pathlib import Path
import time

import mido
import numpy as np

from soundbench.scripts.models.piano import load_config, render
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


def track_events(midi, index):
    return extract_track_events(
        midi, index, controls=(64, 67), include_channel=True,
        strict_release=False, error_prefix="piano MIDI",
    )


def main():
    manifest, data = load_manifest(__doc__)
    options = data.get("settings", {}).get("piano_model", {})
    check_options(options, {"preset", "output_gain"}, "piano_model")
    path = preset_path("piano", options.get("preset"))
    cfg = load_config(path)
    if "output_gain" in options:
        cfg["engine"]["output_gain"] = validate_gain(options["output_gain"], max_gain=4, label="piano output_gain")
    midi = mido.MidiFile(data["performed_midi"])
    seconds = midi_end_seconds(midi, cfg["engine"]["tail_seconds"])
    digest = config_digest(path, options)
    warm = time.perf_counter()
    render([{"time": 0, "off": 0.02, "pitch": 60, "velocity": 64}], 0.1, cfg)
    compile_seconds = time.perf_counter() - warm
    stems, elapsed, peak, count = {}, 0.0, 0.0, 0
    for job in data["jobs"]:
        rows, controls = track_events(midi, job["index"])
        audio = np.zeros((round(seconds * 48000), 2))
        start = time.perf_counter()
        # MIDI channels have independent pedals. Do not let channel 1's pedal
        # release channel 2's notes, even when they occupy the same MIDI track.
        for channel in sorted({r["channel"] for r in rows}):
            audio += render([r for r in rows if r["channel"] == channel], seconds, cfg,
                            [e[:3] for e in controls if e[3] == channel], data.get("workers", 1))
        elapsed += time.perf_counter() - start
        peak = max(peak, float(abs(audio).max(initial=0)))
        write_pcm32_wav(Path(job["output"]), audio, 48000, stereo_only=True, label="piano stem")
        count += len(rows)
        stems[str(job["index"])] = {"engine": "model", "model": "piano",
                                    "parameters": preset_label(path), "parameters_sha256": digest}
    metrics = {"stems": stems, "notes": count, "peak": peak, "audio_seconds": seconds,
               "render_seconds": elapsed, "compile_or_cache_seconds": compile_seconds,
               "realtime_factor": seconds * len(data["jobs"]) / max(elapsed, 1e-9)}
    write_metrics(manifest, metrics,
                  f"Piano model: {count} notes, {seconds:.2f}s audio in {elapsed:.3f}s; peak {peak:.3f}")


if __name__ == "__main__":
    main()
