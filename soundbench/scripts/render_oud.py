#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["mido>=1.3,<2", "numpy>=1.26", "numba>=0.61", "scipy>=1.11"]
# ///
"""Render Arabic oud MIDI tracks with quarter-tone maqam tuning, pitchwheel, and risha controls."""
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

from soundbench.scripts.instrumentation import matching_tracks
from soundbench.scripts.models.guitar_release import finish
from soundbench.scripts.models.maqam import (
    TUNING_OPTION_KEYS,
    parse_tuning,
    pitch_curve_for_note,
    read_pitchwheels,
)
from soundbench.scripts.models.oud import (
    SR,
    assign_course,
    configure,
    load_config,
    note,
    rash,
    render,
)
from soundbench.scripts.paths import preset_bytes, preset_path
from soundbench.scripts.perform import TempoMap
from soundbench.scripts.render_model import assignment_statistics, write_wav

ALLOWED_MODEL_OPTIONS = (
    frozenset({"preset", "tuning", "output_gain", "seed", "auto_alternate"}) | TUNING_OPTION_KEYS
)


def schedule(midi, settings, indices, config):
    """Translate MIDI notes, persistent pitchwheels, maqam tuning, and CCs into oud events."""
    tempo = TempoMap(midi)
    count = len(config["strings"]["open_midi"])
    names = {i: midi.tracks[i].name for i in indices}

    pins = {}
    for selector, course in settings.get("oud_strings", {}).items():
        matches = matching_tracks(selector, indices, names)
        if not matches or not isinstance(course, int) or not 1 <= course <= count:
            raise ValueError("oud_strings requires matching tracks and course numbers 1..6")
        for index in matches:
            if index in pins:
                raise ValueError("duplicate oud_strings course mapping")
            pins[index] = course

    options = settings.get("oud_model", {})
    tuning = parse_tuning(options)
    auto_alternate = bool(options.get("auto_alternate", False))

    records, channel_bends, duration = [], {}, 0.0
    for owner, index in enumerate(indices):
        channel_bends[index] = read_pitchwheels(midi.tracks[index], tempo, tuning.bend_range_cents)
        state = defaultdict(lambda: {20: 55, 21: 112, 22: 34, 23: 0, 24: 0, 25: 0, 26: 0, 64: 0})
        pending = defaultdict(deque)
        sustained = defaultdict(list)
        tick = 0
        for order, msg in enumerate(midi.tracks[index]):
            tick += msg.time
            t = float(tempo.seconds_at(tick))
            duration = max(duration, t)
            if msg.type == "control_change" and msg.control in (20, 21, 22, 23, 24, 25, 26, 64):
                state[msg.channel][msg.control] = msg.value
                if msg.control == 64 and msg.value < 64:
                    for rec in sustained.pop(msg.channel, []):
                        rec["off"] = max(rec["off"], t)
            elif msg.type == "note_on" and msg.velocity:
                rec = dict(
                    on=t,
                    off=None,
                    pitch=msg.note,
                    velocity=msg.velocity,
                    owner=owner,
                    index=index,
                    channel=msg.channel,
                    token=index * 1000000 + order,
                    state=dict(state[msg.channel]),
                    explicit=pins.get(index),
                )
                records.append(rec)
                pending[msg.channel, msg.note].append(rec)
            elif msg.type in ("note_on", "note_off") and pending[msg.channel, msg.note]:
                rec = pending[msg.channel, msg.note].popleft()
                rec["off"] = t
                if state[msg.channel][64] >= 64:
                    sustained[msg.channel].append(rec)
        # Close any pedal-held or unterminated notes cleanly at track end.
        for rec_list in list(pending.values()) + list(sustained.values()):
            for rec in rec_list:
                if rec["off"] is None:
                    rec["off"] = max(duration, rec["on"] + 0.25)
                else:
                    rec["off"] = max(rec["off"], duration)

    current = [None] * count
    last_stroke_time = -1.0
    last_direction = "up"
    events, assignment = [], []

    for r in sorted(records, key=lambda rec: (rec["on"], -rec["pitch"], rec["owner"], rec["token"])):
        t, off, st = r["on"], r["off"], r["state"]
        if off <= t:
            raise ValueError("oud MIDI notes must have positive duration")

        bends = channel_bends[r["index"]].get(r["channel"], ())
        curve = pitch_curve_for_note(r["pitch"], t, off, bends, tuning)
        start_pitch = curve[0][1]

        ornament = st[24]
        if ornament not in (0, 1, 2, 3):
            raise ValueError("CC24 must be 0 (pluck), 1 (hammer), 2 (pull), or 3 (zahfa grace slide)")

        sounding = [old is not None and old["off"] > t for old in current]
        started = [old["on"] if old else -math.inf for old in current]
        course_idx = None
        if ornament in (1, 2) and r["explicit"] is None:
            # Prefer a currently sounding course from the same track that supports the hammer/pull.
            opens = config["strings"]["open_midi"]
            max_fret = config["strings"]["max_fret"]
            legato_candidates = [
                idx_c
                for idx_c, old in enumerate(current)
                if old is not None
                and old["index"] == r["index"]
                and old["off"] >= t - 0.002
                and -2.5 <= start_pitch - opens[idx_c] <= max_fret + 1e-6
                and abs(start_pitch - old["sounding_pitch"]) >= 0.05
                and ((start_pitch > old["sounding_pitch"]) == (ornament == 1))
            ]
            if legato_candidates:
                course_idx = max(legato_candidates, key=lambda idx_c: current[idx_c]["on"])
        if course_idx is None:
            course_idx = assign_course(start_pitch, config, r["explicit"], sounding, started)

        old = current[course_idx]
        if ornament in (1, 2):
            if (
                old is None
                or old["index"] != r["index"]
                or old["off"] < t - 0.002
                or abs(start_pitch - old["sounding_pitch"]) < 0.05
                or ((start_pitch > old["sounding_pitch"]) != (ornament == 1))
            ):
                # Fall back to soft pluck if MIDI lacked overlapping source on the same course.
                ornament = 0

        cc23 = st[23]
        if cc23 < 43:
            mode = 0       # ordinary risha pluck
        elif cc23 < 96:
            mode = 64      # risha tremolo (rash)
        else:
            mode = 127     # muted katm choke

        if mode and ornament in (1, 2):
            raise ValueError("rash tremolo / katm choke cannot combine with hammer-on/pull-off")

        pos = 0.0 if st[26] == 0 else (0.08 + 0.32 * (st[26] - 1) / 126.0)
        let_ring = st[64] >= 64

        if st[25] >= 64:
            direction = "up"
        elif auto_alternate and mode == 0 and (t - last_stroke_time) < 0.16:
            direction = "up" if last_direction == "down" else "down"
        else:
            direction = "down"
        last_stroke_time = t
        last_direction = direction

        if mode == 64:
            generated = rash(
                t,
                off,
                start_pitch,
                r["velocity"],
                course_idx + 1,
                100000000 + r["token"] * 4096,
                rate=5.0 + 15.0 * st[20] / 127.0,
                evenness=st[21] / 127.0,
                accent=1.0 + 0.45 * st[22] / 127.0,
                position=pos,
                seed=config["engine"]["seed"],
                owner=r["owner"],
                let_ring=let_ring,
            )
        else:
            kind = 3 if ornament == 1 else (4 if ornament == 2 else 0)
            entry_pitch = start_pitch
            zahfa_slide_s = 0.0
            if ornament == 3:
                # Zahfa: fretless slide-in from up to 1 semitone below, clamped to open course.
                open_p = float(config["strings"]["open_midi"][course_idx])
                low_lim = min(open_p, start_pitch)
                entry_pitch = max(low_lim, start_pitch - 1.0)
            generated = note(
                t,
                off,
                entry_pitch,
                r["velocity"],
                course_idx + 1,
                r["token"],
                owner=r["owner"],
                kind=kind,
                direction=direction,
                position=pos,
                let_ring=let_ring,
            )
            if ornament == 3 and abs(start_pitch - entry_pitch) > 0.02:
                zahfa_slide_s = min(0.065, max(0.025, 0.35 * (off - t)))
                generated.append([
                    round(t * SR), 2, course_idx, r["owner"], float(start_pitch),
                    0, max(1, round(zahfa_slide_s * SR)), 1, 0, 0, r["token"],
                ])
            if mode == 127:
                generated.append([round((t + 0.022) * SR), 5, course_idx, r["owner"], 0.0, 0, 0, 0, 0, 0.0, r["token"]])

        # Apply mid-note continuous pitchwheel bends across attacks (including rash strokes).
        if len(curve) > 1:
            c_times = np.array([t + dt for dt, _ in curve], dtype=float)
            c_pitches = np.array([p for _, p in curve], dtype=float)
            attacks = [ev for ev in generated if ev[1] in (0, 3, 4)]
            for idx_a, att in enumerate(attacks):
                a_start = att[0] / SR
                a_stop = (attacks[idx_a + 1][0] / SR) if idx_a + 1 < len(attacks) else off
                p_start = float(np.interp(a_start, c_times, c_pitches))
                if ornament != 3 or idx_a > 0:
                    att[4] = p_start
                assign_course(att[4], config, course_idx + 1)
                ramp_from = (a_start + zahfa_slide_s) if (ornament == 3 and idx_a == 0 and zahfa_slide_s > 0.0) else a_start
                if ramp_from >= a_stop - 1e-6:
                    continue
                pts = [(ramp_from, float(np.interp(ramp_from, c_times, c_pitches)))]
                for ct, cp in zip(c_times, c_pitches):
                    if ramp_from + 1e-6 < ct < a_stop - 1e-6:
                        pts.append((float(ct), float(cp)))
                pts.append((a_stop, float(np.interp(a_stop, c_times, c_pitches))))
                for (t_a, p_a), (t_b, p_b) in zip(pts, pts[1:]):
                    assign_course(p_b, config, course_idx + 1)
                    if t_b > t_a and abs(p_b - p_a) > 1e-6:
                        generated.append([
                            round(t_a * SR), 2, course_idx, r["owner"], float(p_b),
                            0, max(1, round((t_b - t_a) * SR)), 0, 0, 0, att[10],
                        ])

        r["sounding_pitch"] = start_pitch
        events.extend(generated)
        current[course_idx] = r
        assignment.append(
            dict(
                track=names[r["index"]],
                time_s=t,
                off_time_s=off,
                pitch=r["pitch"],
                sounding_pitch=round(start_pitch, 4),
                course=course_idx + 1,
                kind=mode or ornament,
                direction=direction,
                token=r["token"],
            )
        )

    seconds = duration + config["engine"]["tail_seconds"]
    events = finish(events, duration + config["engine"]["tail_seconds"] / 2.0)
    events.sort(key=lambda ev: (ev[0], 0 if ev[1] == 1 else 1))
    return events, seconds, assignment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text())
    options = data["settings"].get("oud_model", {})
    unknown = set(options) - ALLOWED_MODEL_OPTIONS
    if unknown:
        raise ValueError(f"unknown oud_model options: {sorted(unknown)}")
    path = preset_path("oud", options.get("preset"))
    c = configure(load_config(path), options.get("tuning"))
    if "output_gain" in options:
        gain = float(options["output_gain"])
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError("output_gain must be positive and finite")
        c["engine"]["output_gain"] = gain
    if "seed" in options:
        seed = int(options["seed"])
        if seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        c["engine"]["seed"] = seed

    midi = mido.MidiFile(data["performed_midi"])
    indices = [job["index"] for job in data["jobs"]]
    events, seconds, assignment = schedule(midi, data["settings"], indices, c)
    # Warm JIT outside timing measurement.
    render([], 0.001, len(indices), c)
    start = time.perf_counter()
    audio = render(events, seconds, len(indices), c)
    elapsed = time.perf_counter() - start

    stems = {}
    digest = hashlib.sha256(
        preset_bytes(path) + json.dumps(options, sort_keys=True).encode()
    ).hexdigest()
    for owner, job in enumerate(data["jobs"]):
        write_wav(Path(job["output"]), audio[owner])
        stems[str(job["index"])] = dict(
            engine="model",
            model="oud",
            preset=path.stem,
            parameters=str(path),
            parameters_sha256=digest,
            overrides=options,
        )
    metrics = dict(
        stems=stems,
        audio_seconds=seconds,
        render_seconds=elapsed,
        realtime_factor=seconds / max(elapsed, 1e-6),
        peak=float(np.max(np.abs(audio), initial=0.0)),
        assignment=assignment,
        assignment_statistics=assignment_statistics(events),
    )
    args.manifest.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"oud ({path.stem}): {seconds:.2f}s in {elapsed:.3f}s ({seconds / max(elapsed, 1e-6):.1f}x realtime)")


if __name__ == "__main__":
    main()
