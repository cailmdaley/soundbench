#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["mido>=1.3,<2", "numpy>=1.26", "numba>=0.61", "scipy>=1.11"]
# ///
"""Render a drum-machine manifest (.tr808, .tr808-bass, .tr909 or .linn) to stereo stems."""
from __future__ import annotations
from pathlib import Path
import time

import mido
import numpy as np

from soundbench.scripts.machine_time import TIMING_KEYS
from soundbench.scripts.models.drum_machine import load_config, render, voice_of
from soundbench.scripts.paths import preset_label, preset_path
from soundbench.scripts.perform import BarMap
from soundbench.scripts.render_common import (
    check_options,
    config_digest,
    extract_track_events,
    load_manifest,
    manifest_model,
    midi_end_seconds,
    write_metrics,
    write_pcm32_wav,
)

ENGINE_OPTIONS = frozenset(("seed", "output_gain", "unit", "accent", "velocity", "toms"))


def gestures(midi, index):
    """Note rows with explicit releases; a machine's decay is a knob, so CCs are ignored."""
    rows, _ = extract_track_events(midi, index, error_prefix="drum-machine")
    return rows, {}


def selected_config(settings, machine):
    """The machine preset plus the sidecar's [<machine>_model] table; knobs merge into voices."""
    options = settings.get(f"{machine}_model", {})
    check_options(options, ENGINE_OPTIONS | TIMING_KEYS | {"preset", "knobs", "rides"}, f"{machine}_model")
    # The machine's default is its template; a preset merges over it.
    path = preset_path(machine, options["preset"]) if options.get("preset", "default") != "default" else None
    overrides = {"engine": {k: options[k] for k in ENGINE_OPTIONS if k in options}, "voices": options.get("knobs", {})}
    return load_config(machine, path, overrides), path, config_digest(path, options)


def apply_rides(rows, rides, score_midi, index, voice_of, voices):
    """Knob rides by score bar: [{voice, knob, bars = [first, last], value}], later rides winning.

    Machine onsets keep the score's order, so the n-th performed hit is the n-th score onset.
    """
    if not rides:
        return rows
    tick, onsets = 0, []
    for msg in score_midi.tracks[index]:
        tick += msg.time
        if msg.type == "note_on" and msg.velocity:
            onsets.append((tick, msg.note))
    onsets.sort()
    rows = sorted((dict(r) for r in rows), key=lambda r: (r["time"], r["pitch"]))
    if [n for _, n in onsets] != [r["pitch"] for r in rows]:
        raise ValueError("drum-machine rides need the performed hits to follow the score's order")
    bars = BarMap(score_midi)
    for ride in rides:
        if set(ride) != {"voice", "knob", "bars", "value"} or len(ride["bars"]) != 2 or ride["voice"] not in voices:
            raise ValueError("each ride needs a voice of this machine, knob, bars = [first, last] and value")
    for row, (t, _) in zip(rows, onsets):
        bar = bars.bar_at(t)
        for ride in rides:
            if ride["voice"] == voice_of(row["pitch"]) and ride["bars"][0] <= bar <= ride["bars"][1]:
                row.setdefault("knobs", {})[ride["knob"]] = float(ride["value"])
    return rows


def write_stereo_wav(path, audio, sr=48000):
    write_pcm32_wav(path, audio, sr, stereo_only=True, label="drum-machine")


def main():
    manifest, data = load_manifest(__doc__)
    model = manifest_model(manifest, data, ("tr808-bass", "tr808", "tr909", "linn"))
    machine = model.removesuffix("-bass")
    midi = mido.MidiFile(data["performed_midi"])
    c, path, digest = selected_config(data.get("settings", {}), machine)
    seconds = midi_end_seconds(midi, c["engine"]["tail_seconds"])
    stems, played, peaks = {}, {}, {}
    start = time.perf_counter()
    rides = data.get("settings", {}).get(f"{machine}_model", {}).get("rides", [])
    score = mido.MidiFile(data["score_midi"]) if rides else None
    for job in data["jobs"]:
        rows, _ = gestures(midi, job["index"])
        rows = apply_rides(rows, rides, score, job["index"],
                           lambda p: voice_of(machine, p, c, model == "tr808-bass"), c["voices"])
        audio = render(rows, seconds, machine, c, bass=model == "tr808-bass")
        write_stereo_wav(Path(job["output"]), audio, c["engine"]["sample_rate"])
        index = str(job["index"])
        stems[index] = dict(engine="model", model=model, parameters=preset_label(path or preset_path(machine)),
                            parameters_sha256=digest, overrides=data.get("settings", {}).get(f"{machine}_model", {}))
        played[index] = dict(notes=rows)
        peaks[index] = float(np.max(abs(audio), initial=0))
    metrics = dict(stems=stems, gestures=played, peaks=peaks,
                   render_seconds=time.perf_counter() - start, audio_seconds=seconds)
    write_metrics(manifest, metrics, f"{model}: {len(stems)} stem(s), {metrics['render_seconds']:.2f} s, peaks {peaks}")


if __name__ == "__main__":
    main()
