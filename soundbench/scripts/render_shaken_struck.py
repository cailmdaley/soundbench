#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["mido>=1.3,<2", "numpy>=1.26", "numba>=0.61", "scipy>=1.11"]
# ///
"""Render tambourine, shaker, handclaps, hand-percussion, glockenspiel or celesta jobs from a model manifest."""
from __future__ import annotations
import argparse
from collections import defaultdict, deque
import hashlib
import json
import math
from pathlib import Path
import time

import mido
import numpy as np

from soundbench.scripts.paths import preset_bytes, preset_label, preset_path
from soundbench.scripts.instrumentation import resolve_instruments
from soundbench.scripts.models import bars, hand_percussion, shaken
from soundbench.scripts.perform import TempoMap
from soundbench.scripts.render_model import write_wav

ENGINES = {"tambourine": shaken, "shaker": shaken, "handclaps": shaken, "hand-percussion": hand_percussion, "glockenspiel": bars, "celesta": bars}


def gestures(midi, index):
    """Notes paired FIFO with their releases, and the track's sustain pedal (CC64).

    Each onset, release and pedal change carries its place in the track, so
    events at one instant keep their order."""
    tempo = TempoMap(midi)
    active = defaultdict(deque)
    rows, pedal, tick = [], [], 0
    for seq, msg in enumerate(midi.tracks[index]):
        tick += msg.time
        t = tempo.seconds_at(tick)
        if msg.type == "control_change" and msg.control == 64:
            pedal.append((t, 64, msg.value, seq))
        elif msg.type == "note_on" and msg.velocity:
            row = dict(time=t, off=None, pitch=msg.note, velocity=msg.velocity, on_seq=seq)
            rows.append(row)
            active[msg.channel, msg.note].append(row)
        elif msg.type in ("note_off", "note_on"):
            if not active[msg.channel, msg.note]:
                raise ValueError("note-off has no matching onset")
            active[msg.channel, msg.note].popleft().update(off=t, off_seq=seq)
    if any(active.values()):
        raise ValueError("notes need explicit releases")
    return rows, pedal


def _model_options(model, settings):
    """Look up `[<model>_model]` using underscore convention, falling back to hyphenated key."""
    key = f"{model.replace('-', '_')}_model"
    alt = f"{model}_model"
    if alt != key and key in settings and alt in settings:
        raise ValueError(f"specify {key} only, not both {key} and {alt}")
    return settings[key] if key in settings else settings.get(alt, {})


def selected_config(model, settings):
    options = _model_options(model, settings)
    allowed = {"preset", "output_gain", "seed"} | ({"clappers", "timing_ms"} if model == "handclaps" else set())
    if set(options)-allowed:
        raise ValueError(f"unknown {model}_model option")
    path = preset_path(model, options.get("preset"))
    c = ENGINES[model].load_config(model, path)
    for k, v in options.items():
        if k == "preset":
            continue
        if k in ("seed", "clappers") and (type(v) is not int or v < (1 if k == "clappers" else 0) or k == "clappers" and v > 32):
            raise ValueError(f"invalid {model}_model.{k}")
        if k in ("output_gain", "timing_ms") and (not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 50 or k == "output_gain" and not 0 < v):
            raise ValueError(f"invalid {model}_model.{k}")
        c["claps" if k in ("clappers", "timing_ms") else "engine"][k] = v
    digest = hashlib.sha256(preset_bytes(path)+json.dumps(options, sort_keys=True).encode()).hexdigest()
    return c, path, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    args = p.parse_args()
    data = json.loads(args.manifest.read_text())
    midi = mido.MidiFile(data["performed_midi"])
    settings = data.get("settings", {})
    bindings = resolve_instruments(midi, settings)
    base = TempoMap(midi).seconds_at(max(sum(m.time for m in track) for track in midi.tracks))
    stems, played, peaks = {}, {}, {}
    start = time.perf_counter()
    for job in data["jobs"]:
        model = bindings[job["index"]].model
        c, path, digest = selected_config(model, settings)
        rows, pedal = gestures(midi, job["index"])
        seconds = base+c["engine"]["tail_seconds"]
        if ENGINES[model] is bars:
            audio = bars.render(rows, seconds, c, pedal, track_id=job["index"])
        else:
            audio = ENGINES[model].render(rows, seconds, c, track_id=job["index"])
        peak = float(np.max(np.abs(audio), initial=0))
        if peak >= 1 or not np.all(np.isfinite(audio)):
            raise ValueError(f"{model} stem clips or is nonfinite (peak {peak}); reduce output_gain")
        write_wav(Path(job["output"]), audio, c["engine"]["sample_rate"])
        index = str(job["index"])
        stems[index] = dict(engine="model", model=model, parameters=preset_label(path),
                            parameters_sha256=digest, overrides=_model_options(model, settings))
        played[index], peaks[index] = rows, peak
    metrics = dict(stems=stems, gestures=played, peaks=peaks, render_seconds=time.perf_counter()-start)
    args.manifest.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2)+"\n")
    print(f"Shaken and struck: {len(stems)} stem(s), {metrics['render_seconds']:.3f} s, peaks {peaks}")


if __name__ == "__main__":
    main()
