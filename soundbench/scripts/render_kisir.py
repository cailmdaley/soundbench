#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["mido>=1.3,<2", "numpy>=2", "numba>=0.61", "scipy>=1.14"]
# ///
"""Render Nubian kisir / tanbura and Egyptian simsimiyya MIDI stems.

Honors standard MIDI pitchwheel (default bend_range = 2.0 semitones = +/-200c,
persistent per channel across notes for LilyPond arabic.ly quarter tones),
maqam/pentatonic tuning (`maqam`, `tonic`, `tuning_cents`, `nuance`), custom
open-string `tuning`, CC64 let-ring sustain, and Nubian strum-and-block via
CC23 (0..31 pluck, 32..95 strum-and-block, 96..127 all-muted percussive chuck),
CC20 (strum sweep ms), CC24 (bridge buzz shimmer), and CC25 (stroke direction).
"""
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
from soundbench.scripts.models.kisir import (
    SR,
    assign_string,
    chuck,
    load_config,
    note as kisir_note,
    render,
    strum_block,
)
from soundbench.scripts.paths import preset_bytes, preset_label, preset_path
from soundbench.scripts.perform import BarMap, TempoMap
from soundbench.scripts.render_model import assignment_statistics, write_wav

from soundbench.scripts.models.maqam import (
    DEFAULT_BEND_RANGE,
    TUNING_OPTION_KEYS,
    note_pitch as maqam_note_pitch,
    parse_tuning as maqam_parse_tuning,
    pitch_curve_for_note as maqam_pitch_curve_for_note,
    read_pitchwheels as maqam_read_pitchwheels,
)


ALLOWED_OPTIONS = {"preset", "output_gain", "tuning", "buzz", "strum_ms", "let_ring"} | set(TUNING_OPTION_KEYS)


def _tuning_bend_range(tuning):
    return float(tuning.bend_range)


def _read_track_notes(track, tempo, default_strum_ms, default_let_ring):
    """Extract note records with CC20/23/24/25/64 state at onset."""
    active = defaultdict(deque)
    held = defaultdict(list)
    pedal = defaultdict(bool)
    cc = defaultdict(lambda: {20: None, 23: 0, 24: None, 25: 0})
    rows = []
    tick = 0
    for order, msg in enumerate(track):
        tick += msg.time
        t = float(tempo.seconds_at(tick))
        if msg.type == "control_change":
            if msg.control == 64:
                pedal[msg.channel] = msg.value >= 64
                if not pedal[msg.channel]:
                    for r in held.pop(msg.channel, []):
                        r["off_tick"] = tick
                        r["off_time"] = t
            elif msg.control in (20, 23, 24, 25):
                cc[msg.channel][msg.control] = msg.value
        elif msg.type == "note_on" and msg.velocity:
            st = cc[msg.channel]
            strum_ms = default_strum_ms if st[20] is None else (4.0 + 32.0 * st[20] / 127.0)
            buzz_scale = 1.0 if st[24] is None else (2.0 * st[24] / 127.0)
            row = {
                "tick": tick,
                "off_tick": tick,
                "time": t,
                "off_time": t,
                "midi": int(msg.note),
                "velocity": int(msg.velocity),
                "channel": int(msg.channel),
                "mode_cc": int(st[23]),
                "strum_ms": float(strum_ms),
                "buzz_scale": float(buzz_scale),
                "dir_cc": int(st[25]),
                "let_ring": bool(default_let_ring or pedal[msg.channel]),
                "order": order,
                "token": len(rows),
            }
            rows.append(row)
            active[msg.channel, msg.note].append(row)
        elif msg.type in ("note_off", "note_on") and active[msg.channel, msg.note]:
            row = active[msg.channel, msg.note].popleft()
            row["off_tick"] = tick
            row["off_time"] = t
            if pedal[msg.channel]:
                row["let_ring"] = True
                held[msg.channel].append(row)
    end_t = float(tempo.seconds_at(tick))
    for pending in [*active.values(), *held.values()]:
        for row in pending:
            row["off_time"] = max(end_t, row["time"] + 0.25)
    return rows


def schedule(performed, score, settings, indices, config, *, tuning=None, default_strum_ms=16.0, default_let_ring=False):
    """Schedule MIDI tracks onto shared kisir/simsimiyya strings with pitchwheel & strum-and-block."""
    tempo = TempoMap(performed)
    bars = BarMap(score) if score is not None else BarMap(performed)
    source_tempo = TempoMap(score) if score is not None else tempo
    names = {i: performed.tracks[i].name for i in indices}
    n_strings = len(config["strings"]["open_midi"])
    resolved_tuning = maqam_parse_tuning(None) if tuning is None else tuning
    range_cents = _tuning_bend_range(resolved_tuning) * 100.0

    # Retune a local copy of the open strings into the requested maqam/tuning_cents without mutating config.
    retuned_opens = [maqam_note_pitch(p, resolved_tuning) for p in config["strings"]["open_midi"]]
    work_config = {**config, "strings": {**config["strings"], "open_midi": retuned_opens}}

    pins = {}
    for selector, string in settings.get("kisir_strings", {}).items():
        matches = matching_tracks(selector, indices, names)
        if not matches or not isinstance(string, int) or not 1 <= string <= n_strings:
            raise ValueError(f"invalid kisir_strings entry {selector!r} = {string!r} (strings 1..{n_strings})")
        for idx in matches:
            if idx in pins:
                raise ValueError("duplicate kisir string mapping")
            pins[idx] = string

    all_notes = {}
    bends_by_track = {}
    for owner, index in enumerate(indices):
        played = _read_track_notes(performed.tracks[index], tempo, default_strum_ms, default_let_ring)
        bends_by_track[index] = maqam_read_pitchwheels(performed.tracks[index], tempo, range_cents=range_cents)
        for r in played:
            r["owner"] = owner
            r["index"] = index
            r["explicit"] = pins.get(index)
            curve = maqam_pitch_curve_for_note(
                r["midi"],
                r["time"],
                max(r["off_time"], r["time"] + 1e-4),
                bends_by_track[index].get(r["channel"], ()),
                resolved_tuning,
            )
            r["pitch_curve"] = curve
            r["pitch"] = float(curve[0][1])
        all_notes[index] = played

    # Optional score-addressed [articulation] marks.
    chokes = []
    art_allowed = {"track", "bar", "beat", "kind", "to", "duration_beats", "shape", "string", "pitch", "strum_ms", "direction"}
    for art in settings.get("articulation", []):
        if set(art) - art_allowed or not {"track", "bar", "kind"} <= set(art):
            raise ValueError(f"invalid articulation keys: {art}")
        matches = matching_tracks(art["track"], indices, names)
        if len(matches) != 1:
            continue
        index = matches[0]
        tick = bars.position(int(art["bar"]), float(art.get("beat", 1)))
        t_sec = float(source_tempo.seconds_at(tick))
        kind = art["kind"]
        if kind not in ("pluck", "strum_block", "chuck", "choke", "bend", "slide"):
            raise ValueError(f"unknown kisir articulation {kind!r}")
        if kind == "choke":
            chokes.append((index, t_sec, art.get("string")))
            continue
        nearest = [r for r in all_notes[index] if abs(r["time"] - t_sec) <= 0.04]
        if "pitch" in art:
            nearest = [r for r in nearest if r["midi"] == int(art["pitch"])]
        for r in nearest:
            if "string" in art:
                r["explicit"] = int(art["string"])
            if kind == "strum_block":
                r["mode_cc"] = 64
                if "strum_ms" in art:
                    r["strum_ms"] = float(art["strum_ms"])
            elif kind == "chuck":
                r["mode_cc"] = 127
            elif kind in ("bend", "slide"):
                to = float(art["to"])
                end_tick = tick + float(art["duration_beats"]) * bars.beat_length_at(tick)
                dur_s = float(source_tempo.seconds_at(end_tick) - t_sec)
                r["art_ramp"] = (r["pitch"] + to, max(0.01, dur_s), 1 if art.get("shape") == "ease" else 0)

    ordered = sorted(
        (r for rows in all_notes.values() for r in rows),
        key=lambda r: (round(r["time"] * SR), r["owner"], r["midi"], r["token"]),
    )

    events = []
    assignment = []
    current = [None] * n_strings
    stroke_counter = 0
    next_token = 100

    i = 0
    while i < len(ordered):
        r = ordered[i]
        mode = r["mode_cc"]
        if mode >= 32:
            # Group simultaneous notes (within 18 ms) on same owner into one Nubian strum-and-block sweep!
            group = [r]
            j = i + 1
            while j < len(ordered) and ordered[j]["owner"] == r["owner"] and ordered[j]["mode_cc"] >= 32 and (ordered[j]["time"] - r["time"]) <= 0.018:
                group.append(ordered[j])
                j += 1
            i = j

            if r["dir_cc"] >= 96:
                direction = "up"
            elif r["dir_cc"] >= 64:
                direction = "down"
            else:
                direction = "up" if (stroke_counter % 2 == 1) else "down"
            stroke_counter += 1

            t_on = min(g["time"] for g in group)
            t_off = max(g["off_time"] for g in group)
            vel = max(g["velocity"] for g in group)
            if mode >= 96:
                # All-muted percussive chuck + skin thump.
                ev_rows = chuck(
                    t_on,
                    work_config,
                    velocity=vel,
                    direction=direction,
                    strum_ms=r["strum_ms"],
                    token=next_token,
                    owner=r["owner"],
                )
                events.extend(ev_rows)
                assignment.append({
                    "track": names[r["index"]],
                    "time_s": t_on,
                    "off_time_s": t_on + 0.05,
                    "pitch": r["pitch"],
                    "string": 0,
                    "kind": "chuck",
                    "direction": direction,
                    "token": next_token,
                })
                next_token += n_strings + 2
                continue

            pitches = [g["pitch"] for g in group]
            let_ring = any(g["let_ring"] for g in group)
            ev_rows = strum_block(
                t_on,
                t_off,
                pitches,
                work_config,
                velocity=vel,
                direction=direction,
                strum_ms=r["strum_ms"],
                token=next_token,
                owner=r["owner"],
                let_ring=let_ring,
                buzz_scale=r["buzz_scale"],
            )
            # Mirror strum_block string allocation so mid-note pitchwheel curves and assignment match.
            used = [False] * n_strings
            step = (float(r["strum_ms"]) * 1e-3) / max(n_strings - 1, 1)
            for g in group:
                s_idx = assign_string(g["pitch"], work_config, sounding=used)
                used[s_idx] = True
                k_order = s_idx if direction == "down" else (n_strings - 1 - s_idx)
                tok = next_token + k_order
                if len(g["pitch_curve"]) > 1:
                    min_ramp_sample = round((t_on + k_order * step) * SR) + 1
                    for (dt0, _), (dt1, p1) in zip(g["pitch_curve"], g["pitch_curve"][1:]):
                        dur_samp = max(1, round(min(0.015, max(0.001, dt1 - dt0)) * SR))
                        at_sample = max(min_ramp_sample, round((t_on + dt1) * SR))
                        ev_rows.append([at_sample, 2, s_idx, r["owner"], float(p1), 0, dur_samp, 0, 0.0, 0.0, tok, 1.0])
                current[s_idx] = g
                assignment.append({
                    "track": names[g["index"]],
                    "time_s": t_on,
                    "off_time_s": g["off_time"],
                    "pitch": g["pitch"],
                    "string": s_idx + 1,
                    "kind": "strum_block",
                    "direction": direction,
                    "token": tok,
                })
            events.extend(ev_rows)
            next_token += n_strings + 2
            continue

        # Individual pluck (CC23 < 32).
        i += 1
        t = r["time"]
        sounding = [c is not None and c["off_time"] > t for c in current]
        started = [c["time"] if c is not None else -math.inf for c in current]
        s = assign_string(r["pitch"], work_config, r["explicit"], sounding=sounding, started=started)
        current[s] = r
        tok = next_token
        next_token += 1
        r["assigned_string"] = s
        r["assigned_token"] = tok

        if r["dir_cc"] >= 96:
            direction = "up"
        elif r["dir_cc"] >= 64:
            direction = "down"
        else:
            direction = "up" if (stroke_counter % 2 == 1) else "down"
        stroke_counter += 1

        ev_rows = kisir_note(
            t,
            r["off_time"],
            r["pitch"],
            r["velocity"],
            s + 1,
            tok,
            owner=r["owner"],
            direction=direction,
            let_ring=r["let_ring"],
            buzz_scale=r["buzz_scale"],
        )
        # Schedule mid-note pitchwheel transitions.
        curve = r["pitch_curve"]
        if len(curve) > 1:
            for (dt0, _), (dt1, p1) in zip(curve, curve[1:]):
                dur_samp = max(1, round(min(0.015, max(0.001, dt1 - dt0)) * SR))
                ev_rows.append([round((t + dt1) * SR), 2, s, r["owner"], float(p1), 0, dur_samp, 0, 0.0, 0.0, tok, 1.0])
        if "art_ramp" in r:
            target_p, dur_s, shp = r["art_ramp"]
            ev_rows.append([round(t * SR), 2, s, r["owner"], float(target_p), 0, max(1, round(dur_s * SR)), shp, 0.0, 0.0, tok, 1.0])
        events.extend(ev_rows)
        assignment.append({
            "track": names[r["index"]],
            "time_s": t,
            "off_time_s": r["off_time"],
            "pitch": r["pitch"],
            "string": s + 1,
            "kind": "pluck",
            "direction": direction,
            "token": tok,
        })

    for index, t_sec, string in chokes:
        cands = [r for r in all_notes[index] if r["time"] < t_sec and "assigned_token" in r and (string is None or r["assigned_string"] == int(string) - 1)]
        if cands:
            src = max(cands, key=lambda r: r["time"])
            events.append([round(t_sec * SR), 5, src["assigned_string"], src["owner"], src["pitch"], 0, 0, 0, 0.0, 0.0, src["assigned_token"], 1.0])

    events.sort(key=lambda ev: (ev[0], 0 if ev[1] == 1 else 1))
    end_tick = max((sum(m.time for m in tr) for tr in performed.tracks), default=0)
    seconds = max(float(tempo.seconds_at(end_tick)), max((ev[0] + ev[6] for ev in events), default=0) / SR)
    return events, seconds + float(config["engine"]["tail_seconds"]), assignment


def _apply_tuning_override(config, tuning_list):
    if not isinstance(tuning_list, list) or not 3 <= len(tuning_list) <= 12:
        raise ValueError("kisir tuning needs a list of 3..12 MIDI open pitches")
    if any(not isinstance(p, (int, float)) or isinstance(p, bool) or not 21 <= float(p) <= 96 for p in tuning_list):
        raise ValueError("kisir tuning pitches must be finite numbers in 21..96")
    old_n = len(config["strings"]["open_midi"])
    new_n = len(tuning_list)
    config["strings"]["open_midi"] = [float(p) for p in tuning_list]
    if new_n == old_n:
        return
    # Resample per-string arrays smoothly by register index when string count changes.
    idx_old = np.linspace(0.0, 1.0, old_n)
    idx_new = np.linspace(0.0, 1.0, new_n)
    s = config["strings"]
    for key in ("t60", "loss_mix", "dispersion", "polarization_mix", "polarization_rate", "polarization_cents"):
        if key in s:
            s[key] = [float(v) for v in np.interp(idx_new, idx_old, s[key])]
    if "decay_t60" in s:
        arr = np.asarray(s["decay_t60"], dtype=np.float64)
        s["decay_t60"] = [[float(v) for v in np.interp(idx_new, idx_old, arr[:, j])] for j in range(arr.shape[1])]
        s["decay_t60"] = np.asarray(s["decay_t60"]).T.tolist()
    if "dispersion_stages" in s:
        arr = np.asarray(s["dispersion_stages"], dtype=np.float64)
        s["dispersion_stages"] = np.column_stack([np.interp(idx_new, idx_old, arr[:, j]) for j in range(3)]).tolist()
    e = config["excitation"]
    for key in ("pick_ms_strings", "lowpass_hz_strings", "pluck_position_strings"):
        if key in e:
            e[key] = [float(v) for v in np.interp(idx_new, idx_old, e[key])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text())
    selection = data["settings"].get("kisir_model", {})
    unknown = set(selection) - ALLOWED_OPTIONS
    if unknown:
        raise ValueError(f"unknown kisir_model options: {sorted(unknown)}")
    parameter_path = preset_path("kisir", selection.get("preset"))
    config = load_config(parameter_path)
    parameter_name = preset_label(parameter_path)
    options = {k: v for k, v in selection.items() if k != "preset"}
    if "output_gain" in options:
        gain = float(options["output_gain"])
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError("invalid kisir_model.output_gain")
        config["engine"]["output_gain"] = gain
    if "tuning" in options:
        _apply_tuning_override(config, options["tuning"])
    if "buzz" in options:
        bz = float(options["buzz"])
        if not math.isfinite(bz) or not 0.0 <= bz <= 1.0:
            raise ValueError("kisir_model.buzz must be in 0..1")
        config["buzz"]["amount"] = bz
    default_strum_ms = float(options.get("strum_ms", 16.0))
    if not math.isfinite(default_strum_ms) or not 2.0 <= default_strum_ms <= 80.0:
        raise ValueError("kisir_model.strum_ms must be in 2..80")
    default_let_ring = bool(options.get("let_ring", False))
    tuning_spec = maqam_parse_tuning({k: options[k] for k in TUNING_OPTION_KEYS if k in options})

    parameter_hash = hashlib.sha256(
        preset_bytes(parameter_path) + (json.dumps(options, sort_keys=True).encode() if options else b"")
    ).hexdigest()
    performed = mido.MidiFile(data["performed_midi"])
    score = mido.MidiFile(data["score_midi"]) if data.get("score_midi") else performed
    indices = [job["index"] for job in data["jobs"]]
    events, seconds, assignment = schedule(
        performed,
        score,
        data["settings"],
        indices,
        config,
        tuning=tuning_spec,
        default_strum_ms=default_strum_ms,
        default_let_ring=default_let_ring,
    )
    render_config = {
        **config,
        "strings": {
            **config["strings"],
            "open_midi": [maqam_note_pitch(p, tuning_spec) for p in config["strings"]["open_midi"]],
        },
    }
    warm = time.perf_counter()
    render([], 0.001, len(indices), render_config)
    compile_seconds = time.perf_counter() - warm
    start = time.perf_counter()
    audio = render(events, seconds, len(indices), render_config)
    elapsed = time.perf_counter() - start
    stems = {}
    for owner, job in enumerate(data["jobs"]):
        write_wav(Path(job["output"]), audio[owner])
        stems[str(job["index"])] = {
            "engine": "model",
            "model": "kisir",
            "parameters": parameter_name,
            "parameters_sha256": parameter_hash,
            "overrides": options,
        }
    metrics = {
        "stems": stems,
        "audio_seconds": seconds,
        "render_seconds": elapsed,
        "compile_or_cache_seconds": compile_seconds,
        "realtime_factor": seconds / max(elapsed, 1e-9),
        "assignment": assignment,
        "assignment_statistics": assignment_statistics([ev[:11] for ev in events]),
        "peak": float(np.max(np.abs(audio), initial=0.0)),
    }
    args.manifest.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Kisir model: {seconds:.2f} s audio in {elapsed:.3f} s ({seconds / max(elapsed, 1e-9):.1f}x realtime)")


if __name__ == "__main__":
    main()
