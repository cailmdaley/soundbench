#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["mido>=1.3,<2", "numpy", "numba>=0.61", "scipy"]
# ///
"""Render organ, pipe-organ or electric-piano MIDI to stereo stems and attributed metrics."""
from pathlib import Path
import time

import mido
import numpy as np

from soundbench.scripts.models import electric_piano, organ, pipe_organ
from soundbench.scripts.models.keys_common import SR
from soundbench.scripts.paths import preset_label, preset_path
from soundbench.scripts.render_common import (
    check_options,
    config_digest,
    extract_track_events,
    load_manifest,
    manifest_model,
    midi_end_seconds,
    validate_gain,
    write_metrics,
    write_pcm32_wav,
)

ENGINES = {"organ": organ, "electric-piano": electric_piano, "pipe-organ": pipe_organ}
CONTROLS = {
    "organ": {1, 11, 68, 80, 81, 82, 83, *range(12, 21)},
    "electric-piano": {11, 64, 92, 93, 94},
    "pipe-organ": {11},
}


def track_events(midi, index, model):
    return extract_track_events(
        midi, index, controls=CONTROLS[model], include_channel=True,
        strict_release=False, error_prefix="keyboard MIDI",
    )


def main():
    manifest, data = load_manifest(__doc__)
    model = manifest_model(manifest, data, ENGINES)
    engine = ENGINES[model]
    options = data.get("settings", {}).get(model.replace("-", "_") + "_model", {})
    allowed = {"preset", "output_gain"} | ({"registration", "tracks"} if model == "pipe-organ" else set())
    check_options(options, allowed, f"{model}_model")
    path = preset_path(model, options.get("preset"))
    cfg = engine.load_config(path)
    cfg["engine"]["output_gain"] = validate_gain(
        options.get("output_gain", cfg["engine"]["output_gain"]), max_gain=4, label="keyboard output gain"
    )
    registrations = {k.strip().casefold(): v for k, v in options.get("tracks", {}).items()}
    for name in [options.get("registration"), *registrations.values()]:
        if name is not None and name not in cfg.get("registration", {}):
            raise ValueError(f"unknown registration {name!r}")
    midi = mido.MidiFile(data["performed_midi"])
    seconds = midi_end_seconds(midi, cfg["engine"]["tail_seconds"])
    digest = config_digest(path, options)
    stems, peak, count = {}, 0.0, 0
    start = time.perf_counter()
    for job in data["jobs"]:
        notes, controls = track_events(midi, job["index"], model)
        job_cfg = cfg
        if model == "pipe-organ":
            track = midi.tracks[job["index"]].name.strip().casefold()
            job_cfg = {**cfg, "active": registrations.get(track, options.get("registration", cfg["engine"]["registration"]))}
        audio = np.zeros((round(seconds * SR), 2))
        for ch in sorted({x["channel"] for x in notes}):
            audio += engine.render([x for x in notes if x["channel"] == ch], seconds, job_cfg,
                                   [e[:3] for e in controls if e[3] == ch])
        peak = max(peak, float(np.max(abs(audio), initial=0)))
        write_pcm32_wav(Path(job["output"]), audio, SR, stereo_only=True, label="keyboard stem")
        count += len(notes)
        stems[str(job["index"])] = {
            "engine": "model", "model": model,
            **({"registration": job_cfg["active"]} if model == "pipe-organ" else {}),
            "parameters": preset_label(path), "parameters_sha256": digest,
        }
    metrics = {"stems": stems, "notes": count, "peak": peak, "audio_seconds": seconds,
               "render_seconds": time.perf_counter() - start}
    write_metrics(manifest, metrics, f"{model}: {count} notes, {seconds:.2f}s; peak {peak:.3f}")


if __name__ == "__main__":
    main()
