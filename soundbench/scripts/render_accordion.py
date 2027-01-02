#!/usr/bin/env python3
"""Render Egyptian quarter-tone accordion MIDI to stereo stems and attributed metrics."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path
import time

import mido
import numpy as np
from scipy.io.wavfile import write

from soundbench.scripts.models import accordion
from soundbench.scripts.models.keys_common import SR
from soundbench.scripts.models.maqam import TUNING_OPTION_KEYS, parse_tuning, read_pitchwheels
from soundbench.scripts.paths import preset_bytes, preset_label, preset_path
from soundbench.scripts.perform import TempoMap

CONTROLS = {1, 2, 11, 68, 76}
ALLOWED_OPTIONS = {"preset", "output_gain"} | set(TUNING_OPTION_KEYS)


def track_events(midi: mido.MidiFile, index: int, range_cents: float = 200.0):
    """Extract notes, bellows/expression CCs, and persistent per-channel pitchwheel curves."""
    tempo = TempoMap(midi)
    active = defaultdict(deque)
    notes: list[dict] = []
    controls: list[tuple[float, int, int, int]] = []
    tick = 0
    for msg in midi.tracks[index]:
        tick += msg.time
        t = float(tempo.seconds_at(tick))
        if msg.type == "note_on" and msg.velocity:
            row = {
                "time": t,
                "off": None,
                "pitch": msg.note,
                "velocity": msg.velocity,
                "channel": msg.channel,
            }
            notes.append(row)
            active[msg.channel, msg.note].append(row)
        elif msg.type in ("note_off", "note_on"):
            if active[msg.channel, msg.note]:
                active[msg.channel, msg.note].popleft()["off"] = t
        elif msg.type == "control_change" and msg.control in CONTROLS:
            controls.append((t, msg.control, msg.value, msg.channel))
    if any(active.values()):
        raise ValueError("accordion MIDI has unterminated notes")
    bends = read_pitchwheels(midi.tracks[index], tempo, range_cents=range_cents)
    return notes, controls, bends


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text())

    options = data.get("settings", {}).get("accordion_model", {})
    unknown = set(options) - ALLOWED_OPTIONS
    if unknown:
        raise ValueError(f"unknown accordion_model setting(s): {sorted(unknown)}")

    path = preset_path("accordion", options.get("preset"))
    cfg = accordion.load_config(path)
    gain = float(options.get("output_gain", cfg["engine"]["output_gain"]))
    if not np.isfinite(gain) or not 0.0 < gain <= 4.0:
        raise ValueError("invalid accordion output_gain")
    cfg["engine"]["output_gain"] = gain

    tuning_opts = {k: options[k] for k in TUNING_OPTION_KEYS if k in options}
    tuning = parse_tuning(tuning_opts) if tuning_opts else parse_tuning(None)

    midi = mido.MidiFile(data["performed_midi"])
    tempo = TempoMap(midi)
    seconds = tempo.seconds_at(max(sum(m.time for m in tr) for tr in midi.tracks)) + float(cfg["engine"]["tail_seconds"])
    digest = hashlib.sha256(preset_bytes(path) + json.dumps(options, sort_keys=True).encode()).hexdigest()

    stems = {}
    peak = 0.0
    count = 0
    start = time.perf_counter()
    for job in data["jobs"]:
        notes, controls, bends = track_events(midi, job["index"], range_cents=tuning.bend_range_cents)
        audio = np.zeros((round(seconds * SR), 2), dtype=np.float64)
        for ch in sorted({row["channel"] for row in notes}):
            ch_notes = [row for row in notes if row["channel"] == ch]
            ch_ctrls = [e[:3] for e in controls if e[3] == ch]
            ch_bends = {ch: bends.get(ch, [])}
            audio += accordion.render(ch_notes, seconds, cfg, ch_ctrls, bends=ch_bends, tuning=tuning)
        this_peak = float(np.max(np.abs(audio), initial=0.0))
        peak = max(peak, this_peak)
        if not np.all(np.isfinite(audio)) or this_peak >= 1.0:
            raise ValueError("accordion stem clips or is non-finite; reduce output_gain")
        output = Path(job["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write(output, SR, np.asarray(audio, dtype=np.float32))
        count += len(notes)
        stems[str(job["index"])] = {
            "engine": "model",
            "model": "accordion",
            "parameters": preset_label(path),
            "parameters_sha256": digest,
            "overrides": options,
        }

    metrics = {
        "stems": stems,
        "notes": count,
        "peak": peak,
        "audio_seconds": seconds,
        "render_seconds": time.perf_counter() - start,
    }
    args.manifest.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"accordion: {count} notes, {seconds:.2f}s; peak {peak:.3f}")


if __name__ == "__main__":
    main()
