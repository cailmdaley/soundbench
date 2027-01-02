"""Manifest and MIDI adapter shared by the two Mallorcan wind renderers."""
from __future__ import annotations
from pathlib import Path
import time

import mido
import numpy as np

from soundbench.scripts.models.mallorca_winds import load_config, render
from soundbench.scripts.paths import preset_label, preset_path
from soundbench.scripts.render_common import (
    check_options,
    config_digest,
    extract_track_events,
    load_manifest,
    midi_end_seconds,
    validate_gain,
    write_float32_wav,
    write_metrics,
)


def midi_controls(midi, index):
    """Read only this track; CC64 is intentionally irrelevant to breath instruments."""
    return extract_track_events(midi, index, controls="all", cc_dict=True, error_prefix="wind MIDI")


def selected_config(settings, instrument):
    options = settings.get(f"{instrument}_model", {})
    check_options(options, {"preset", "output_gain"}, f"{instrument}_model")
    path = preset_path(instrument, options.get("preset"))
    config = load_config(instrument, path)
    if "output_gain" in options:
        config["output_gain"] = validate_gain(options["output_gain"], max_gain=2)
    return config, path, config_digest(path, options), options


def write_wav(path, audio, sr):
    write_float32_wav(path, audio, sr, check_clip=True, label="wind")


def main(instrument):
    manifest, data = load_manifest(f"Render physical {instrument} stems")
    config, path, digest, options = selected_config(data.get("settings", {}), instrument)
    midi = mido.MidiFile(data["performed_midi"])
    seconds = midi_end_seconds(midi, config["tail_seconds"])
    stems, assignments, peak = {}, {}, 0.0
    start = time.perf_counter()
    for job in data["jobs"]:
        rows, controls = midi_controls(midi, job["index"])
        audio = render(rows, seconds, config, instrument, controls, track_id=job["index"])
        write_wav(Path(job["output"]), audio, config["sample_rate"])
        peak = max(peak, float(np.max(np.abs(audio), initial=0)))
        stems[str(job["index"])] = dict(engine="model", model=instrument,
            parameters=preset_label(path), parameters_sha256=digest, overrides=options)
        assignments[str(job["index"])] = dict(notes=rows, controls=controls)
    elapsed = time.perf_counter() - start
    metrics = dict(stems=stems, audio_seconds=seconds, render_seconds=elapsed, peak=peak,
                   schedule=assignments, includes_compile_or_cache=True)
    write_metrics(manifest, metrics,
                  f"{instrument}: {len(stems)} stem(s), {seconds:.2f}s, peak {peak:.3f}; render/cache {elapsed:.3f}s")
