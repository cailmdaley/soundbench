#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["mido>=1.3,<2", "numpy>=1.26", "numba>=0.61", "scipy>=1.11"]
# ///
"""Render a shared four-string electric bass from MIDI notes and controllers."""
from collections import defaultdict, deque
import math
import time

import mido
import numpy as np

from soundbench.scripts.models.electric_bass import SR, assign_string, load_config, note, render
from soundbench.scripts.paths import preset_path
from soundbench.scripts.perform import TempoMap
from soundbench.scripts.render_common import (
    check_options, config_digest, load_manifest, validate_gain, write_metrics, write_owner_stems,
)


def schedule(midi, indices, config, bend_range=12.0):
    tempo = TempoMap(midi)
    opens = config["strings"]["open_midi"]
    max_fret = config["strings"]["max_fret"]
    clamp = lambda s_idx, p: min(opens[s_idx] + max_fret, max(opens[s_idx], p))
    actions = []
    end = 0.0
    for owner, index in enumerate(indices):
        tick = 0
        for order, msg in enumerate(midi.tracks[index]):
            tick += msg.time
            t = tempo.seconds_at(tick)
            end = max(end, t)
            actions.append((t, owner, order, msg))
    cc = defaultdict(lambda: defaultdict(int))
    bend = defaultdict(float)
    active = defaultdict(deque)
    current = [None] * 4
    events, assignment, token = [], [], 0
    for t, owner, order, msg in sorted(actions, key=lambda a: (a[0], a[1], a[2])):
        if msg.is_meta:
            continue
        key = (owner, msg.channel)
        if msg.type == "control_change":
            if msg.control in (20, 21, 22, 23, 68):
                if msg.control == 23 and msg.value not in range(5):
                    raise ValueError("CC23 is auto=0 or physical string 1..4")
                cc[key][msg.control] = msg.value
            elif msg.control in (120, 123):
                for s, old in enumerate(current):
                    if old and old["key"] == key:
                        events.append([round(t * SR), 5, s, owner, 0, 0, 0, 0, 0, 0, old["token"]])
            elif msg.control == 64 and msg.value >= 64:
                raise ValueError("electric bass uses explicit note lengths, not CC64")
        elif msg.type == "pitchwheel":
            bend[key] = bend_range * msg.pitch / 8192
            for s, old in enumerate(current):
                if old and old["key"] == key and old["held"]:
                    target = clamp(s, old["pitch"] + bend[key])
                    events.append([round(t * SR), 2, s, owner, target, 0, 0.010 * SR, 0, 0, 0, old["token"]])
        elif msg.type == "note_on" and msg.velocity:
            pin = cc[key][23] or None
            pitch = msg.note + bend[key]
            try:
                s = assign_string(pitch, config, pin)
            except ValueError:
                s = assign_string(msg.note, config, pin)
                pitch = clamp(s, pitch)
            # Legato must be deliberately pinned; automatic string allocation
            # cannot establish which physical string a slur means.
            old = current[s]
            kind = 6 if cc[key][20] >= 64 else 7 if cc[key][21] >= 64 else 0
            if cc[key][68] >= 64:
                if pin is None or old is None or old["key"] != key or not old["held"] or pitch == old["pitch"]:
                    raise ValueError("CC68 legato needs a held source, pinned string and changed pitch")
                kind = 3 if pitch > old["pitch"] else 4
            r = dict(key=key, token=token, pitch=msg.note, held=True, string=s)
            active[key, msg.note].append(r)
            current[s] = r
            attack = note(t, t + 0.001, pitch, msg.velocity, s + 1, token, kind=kind,
                          hardness=int(cc[key][22] >= 64), owner=owner)[0]
            events.append(attack)
            assignment.append(dict(track=midi.tracks[indices[owner]].name, time_s=t, pitch=msg.note,
                                   string=s + 1, kind=kind, token=token))
            token += 1
        elif msg.type in ("note_off", "note_on"):
            queue = active[key, msg.note]
            if queue:
                old = queue.popleft()
                old["held"] = False
                events.append([round(t * SR), 1, old["string"], owner, 0, 0, 0, 0, 0, 0, old["token"]])
    # Unterminated MIDI notes fail instead of being hidden by a global fade.
    if any(active.values()):
        raise ValueError("electric-bass MIDI has unreleased notes")
    return sorted(events, key=lambda e: e[0]), end + config["engine"]["tail_seconds"], assignment


def main():
    manifest, data = load_manifest(__doc__)
    options = data["settings"].get("electric_bass_model", {})
    check_options(options, {"preset", "output_gain", "bend_range"}, "electric_bass_model")
    bend_range = float(options.get("bend_range", 12.0))
    if not math.isfinite(bend_range) or not 0 < bend_range <= 24:
        raise ValueError("bend_range must be in (0, 24] semitones")
    path = preset_path("electric-bass", options.get("preset"))
    config = load_config(path)
    if "output_gain" in options:
        config["engine"]["output_gain"] = validate_gain(options["output_gain"])
    midi = mido.MidiFile(data["performed_midi"])
    indices = [j["index"] for j in data["jobs"]]
    events, seconds, assignment = schedule(midi, indices, config, bend_range=bend_range)
    start = time.perf_counter()
    audio = render(events, seconds, len(indices), config)
    elapsed = time.perf_counter() - start
    stems = write_owner_stems(data["jobs"], audio, "electric-bass", path, config_digest(path, options), options)
    metrics = dict(stems=stems, audio_seconds=seconds, render_seconds=elapsed,
                   peak=float(np.max(abs(audio), initial=0)), assignment=assignment)
    write_metrics(manifest, metrics, f"Electric bass: {seconds:.2f}s in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
