#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["mido>=1.3,<2", "numpy>=1.26", "numba>=0.61", "scipy>=1.11"]
# ///
"""Render one shared physical guitar into source-attributed studio stems."""
from __future__ import annotations
import math
import time

import mido
import numpy as np

from soundbench.scripts.instrumentation import matching_tracks
from soundbench.scripts.models.guitar import assign_string, configure, load_config, note, render, strum
from soundbench.scripts.models.guitar_release import finish
from soundbench.scripts.paths import preset_path
from soundbench.scripts.plucked import track_options
from soundbench.scripts.render_common import (
    align_scored_notes, check_options, config_digest, load_manifest,
    pin_tracks, validate_gain, write_metrics, write_owner_stems,
)
from soundbench.scripts.render_model import assignment_statistics, notes

SR = 48000
STROKE_KINDS = ("strum", "chuck", "rasgueado")
GESTURE_KINDS = ("pluck", "hammer", "pull", "slide", "bend", "strum", "chuck", "rasgueado", "damp", "palm-mute")


def schedule_guitar(
    performed,
    score,
    settings,
    indices,
    config,
    *,
    prefix: str,
    assign_fn,
    note_fn,
    strum_fn,
    allow_barre: bool = False,
    enable_pitchwheel: bool = False,
    extra_hardness: dict[str, int] | None = None,
    extra_events=None,
    tail_seconds: float | None = None,
    finish_margin: float | None = None,
):
    """Shared six-string score/performance scheduler for acoustic and electric guitars."""
    names = {i: performed.tracks[i].name for i in indices}
    note_tracks = [i for i, t in enumerate(performed.tracks) if any(m.type == "note_on" and m.velocity for m in t)]
    options = track_options(settings, note_tracks, {i: t.name for i, t in enumerate(performed.tracks)})
    pins = pin_tracks(settings, f"{prefix}_strings", indices, names, 6)
    rows_by_track, at, tempo, _, bars = align_scored_notes(performed, score, indices, pins, notes)
    rows = []
    for index in indices:
        for r in rows_by_track[index]:
            r["token"] = index * 1000000 + r["token"]
            r["art"] = {}
            rows.append(r)

    damps, occupied = [], set()
    allowed = {
        "track", "bar", "beat", "kind", "string", "hardness", "position",
        "to", "duration_beats", "shape", "direction", "speed_ms", "accent",
        "fingers", "strings", "reach", "mute",
    } | ({"barre", "fret"} if allow_barre else set())

    for art in settings.get(f"{prefix}_articulation", []):
        if set(art) - allowed or not {"track", "bar", "kind"} <= set(art):
            raise ValueError(f"invalid {prefix} articulation: {art}")
        matches = matching_tracks(art["track"], indices, names)
        if len(matches) != 1 or not isinstance(art["bar"], int):
            raise ValueError(f"{prefix} articulation needs one track and integer bar")
        index = matches[0]
        tick = bars.position(art["bar"], float(art.get("beat", 1)))
        if (index, tick) in occupied:
            raise ValueError(f"one {prefix} gesture per track/onset")
        occupied.add((index, tick))
        kind = art["kind"]
        if kind not in GESTURE_KINDS:
            raise ValueError(f"unknown {prefix} gesture {kind}")
        if "string" in art and (not isinstance(art["string"], int) or art["string"] not in range(1, 7)):
            raise ValueError("gesture string must be 1..6")
        if kind == "damp":
            damps.append((index, tick, art.get("string")))
            continue
        selected = [r for r in rows if r["index"] == index and r["score_tick"] == tick]
        strumming = kind in STROKE_KINDS
        if not selected or (not strumming and len(selected) != 1):
            raise ValueError("gesture needs an exact scored onset; pitch gestures need one note")
        if "fingers" in art and (not isinstance(art["fingers"], int) or art["fingers"] not in range(1, 5)):
            raise ValueError("fingers must be an integer 1..4")
        barre = allow_barre and (bool(art.get("barre", False)) or ("fret" in art))
        if barre and not strumming:
            raise ValueError("barre/fret belongs to strum, chuck, or rasgueado")
        if "strings" in art:
            strings = art["strings"]
            if (not strumming or not isinstance(strings, list)
                    or (not barre and len(strings) != len(selected))
                    or len(set(strings)) != len(strings)
                    or any(not isinstance(s, int) or s not in range(1, 7) for s in strings)):
                raise ValueError("strum strings must pair distinct strings 1..6 with pitches, highest first")
        if strumming and "string" in art:
            raise ValueError("strums use strings, not string")
        if ("reach" in art and not strumming) or ("mute" in art and kind not in ("strum", "rasgueado")):
            raise ValueError("reach belongs to strokes; mute to strum and rasgueado")
        reach_max = len(art.get("strings", range(1, 7))) if barre else len(selected)
        if "reach" in art and (not isinstance(art["reach"], int) or isinstance(art["reach"], bool) or not 1 <= art["reach"] <= reach_max):
            raise ValueError("reach is a string count within the chord")
        if "mute" in art and (isinstance(art["mute"], bool) or not isinstance(art["mute"], (int, float)) or not 0.005 <= art["mute"] <= 2):
            raise ValueError("mute is a damping T60 of 0.005..2 s; use kind = 'chuck' for a choked brush")
        for ordinal, r in enumerate(sorted(selected, key=lambda r: -r["pitch"])):
            r["art"] = art
            if not barre:
                r["explicit"] = art["strings"][ordinal] if "strings" in art else art.get("string", r["explicit"])
        if kind == "bend" and not abs(float(art.get("to", 99))) <= config["strings"]["max_bend_semitones"]:
            raise ValueError(f"this preset's strings bend at most {config['strings']['max_bend_semitones']} semitones")
        if kind in ("slide", "bend"):
            if (not {"to", "duration_beats"} <= set(art)
                    or not math.isfinite(float(art["to"])) or not math.isfinite(float(art["duration_beats"]))
                    or float(art["duration_beats"]) <= 0
                    or art.get("shape", "linear") not in ("linear", "ease")):
                raise ValueError("pitch ramp needs finite to, positive duration_beats and linear/ease shape")

    pws = {}
    if enable_pitchwheel:
        max_bend = max(0.0, float(config["strings"]["max_bend_semitones"]))
        if max_bend > 0.0:
            for index in indices:
                track_pw, tick = [], 0
                for msg in performed.tracks[index]:
                    tick += msg.time
                    if msg.type == "pitchwheel":
                        track_pw.append((tempo.seconds_at(tick), max_bend * (msg.pitch / 8192.0)))
                if track_pw:
                    pws[index] = track_pw

    def _bend_clamp(pitch_val, s_idx):
        lo = config["strings"]["open_midi"][s_idx]
        return min(lo + config["strings"]["max_fret"], max(lo, pitch_val))

    def _choose_string(pitch_val, explicit, sounding, started, track_index, t_on, t_off):
        if explicit is not None or track_index not in pws:
            return assign_fn(pitch_val, config, explicit, sounding, started)
        track_pw = pws[track_index]
        held = next((semi for at_s, semi in reversed(track_pw) if at_s <= t_on), 0.0)
        bends = [held] + [semi for at_s, semi in track_pw if t_on < at_s < t_off]
        min_p, max_p = pitch_val + min(bends), pitch_val + max(bends)
        if min_p == pitch_val and max_p == pitch_val:
            return assign_fn(pitch_val, config, None, sounding, started)
        opens, max_fret = config["strings"]["open_midi"], config["strings"]["max_fret"]
        playable = [s for s in range(6) if opens[s] <= min_p and max_p <= opens[s] + max_fret]
        if playable:
            free = [s for s in playable if not sounding[s]]
            return min(free, key=lambda s: (pitch_val - opens[s], s)) if free else min(playable, key=lambda s: (started[s], s))
        return assign_fn(pitch_val, config, None, sounding, started)

    hardness_map = {"preset": 0, "pick": 0, "flesh": 1, "nail": 2, **(extra_hardness or {})}
    current = [None] * 6
    events, assignment, damp_history, pw_targets = [], [], [], []
    for r in sorted(rows, key=lambda r: (r["time"], -r["pitch"], r["owner"], r["token"])):
        if r.get("handled", False):
            continue
        art, t = r["art"], r["time"]
        held_bend = next((semi for at_s, semi in reversed(pws.get(r["index"], ())) if at_s <= t), 0.0) if pws else 0.0
        kind = art.get("kind", "pluck")
        hardness = hardness_map.get(art.get("hardness", "preset"))
        if hardness is None:
            raise ValueError(f"hardness must be one of {'/'.join(hardness_map)}")
        strumming = kind in STROKE_KINDS
        chord = [q for q in rows if q["index"] == r["index"] and q["score_tick"] == r["score_tick"]] if strumming else [r]
        tempo_bpm = min(300, max(30, 60 / (tempo.seconds_at(r["tick"] + performed.ticks_per_beat) - tempo.seconds_at(r["tick"]))))
        barre = allow_barre and strumming and (bool(art.get("barre", False)) or ("fret" in art))
        if barre:
            target_strings = list(art.get("strings", [1, 2, 3, 4, 5, 6]))
            if "fret" in art:
                fret = int(art["fret"])
            else:
                low_open = config["strings"]["open_midi"][max(target_strings) - 1]
                fret = int(round(min(q["pitch"] for q in chord) - low_open))
            if not 0 <= fret <= config["strings"]["max_fret"]:
                raise ValueError(f"barre fret {fret} outside 0..{config['strings']['max_fret']}")
            end_s = max(q["end"] for q in chord)
            for q in chord:
                q["handled"] = True
            entries = [
                dict(index=r["index"], owner=r["owner"], time=t, end=end_s,
                     pitch=config["strings"]["open_midi"][s - 1] + fret, string=s, previous=current[s - 1])
                for s in target_strings
            ]
            for e in entries:
                current[e["string"] - 1] = e
        else:
            used = set()
            for q in sorted(chord, key=lambda q: -q["pitch"]):
                sounding = [s in used or (old is not None and old["end"] > t) for s, old in enumerate(current)]
                started = [old["time"] if old else -math.inf for old in current]
                s = _choose_string(q["pitch"], q["explicit"], sounding, started, q["index"], t, q["end"])
                if s in used:
                    raise ValueError("chord cannot fit distinct strings; split/pin voices")
                if kind in ("hammer", "pull"):
                    if q["explicit"] is None:
                        raise ValueError("hammer/pull needs an explicit string or pinned track")
                    old = current[s]
                    if old is None or old["index"] != q["index"] or old["end"] < t - 0.001 or ((q["pitch"] > old["pitch"]) != (kind == "hammer")) or q["pitch"] == old["pitch"]:
                        raise ValueError("hammer/pull needs a held source on the same track/string and correct pitch direction")
                q["string"] = s + 1
                used.add(s)
                q["previous"] = current[s]
                current[s] = q
                q["handled"] = True
            entries = chord
        if strumming:
            # Reserve a separate token range for sweep repeats; stale MIDI offs cannot damp them.
            generated = strum_fn(
                t, max(0.02, max(q["end"] for q in entries) - t),
                [q["pitch"] for q in entries], config, r["velocity"],
                art.get("direction", "down"), float(art["speed_ms"]) if "speed_ms" in art else None,
                [q["string"] for q in entries], float(art.get("accent", 1.0)),
                True if kind == "chuck" else float(art["mute"]) if "mute" in art else False,
                int(art.get("fingers", 3 if kind == "rasgueado" else 1)),
                100000000 + r["token"] * 32, r["owner"], hardness,
                let_ring=options[r["index"]].get("let_ring", True),
                tempo_bpm=tempo_bpm, reach=art.get("reach"),
            )
            if held_bend != 0.0:
                for ev in generated:
                    if ev[1] in (0, 3, 4):
                        ev[4] = _bend_clamp(ev[4] + held_bend, int(ev[2]))
            if kind != "chuck":
                # Stroke offsets change attacks, not the authored sustain boundary.
                ends = {q["string"] - 1: round(q["end"] * SR) for q in entries}
                starts = {int(ev[10]): int(ev[0]) for ev in generated if ev[1] == 0}
                for ev in generated:
                    if ev[1] == 1:
                        ev[0] = max(ends[int(ev[2])], starts[int(ev[10])] + 1)
            events += generated
            for q in entries:
                struck = [ev for ev in generated if ev[1] == 0 and ev[2] == q["string"] - 1]
                if not struck:
                    q["silent"] = True
                    current[q["string"] - 1] = q["previous"]
                    continue
                q["token"] = int(max(struck, key=lambda ev: ev[0])[10])
                damp_history.append(q)
                asg = dict(track=names[q["index"]], time_s=t, off_time_s=q["end"], pitch=q["pitch"], string=q["string"], kind=kind, token=q["token"])
                assignment.append(asg)
                pw_targets.append((q["index"], q["owner"], asg))
        else:
            k = 3 if kind == "hammer" else 4 if kind == "pull" else 0
            start_pitch = _bend_clamp(r["pitch"] + held_bend, r["string"] - 1) if held_bend != 0.0 else r["pitch"]
            generated = note_fn(
                t, max(t + 0.001, r["end"]), start_pitch, r["velocity"], r["string"], r["token"],
                owner=r["owner"], kind=k, hardness=hardness,
                let_ring=options[r["index"]].get("let_ring", False),
            )
            generated[0][8] = float(art.get("position", 0))
            events += generated
            damp_history.append(r)
            asg = dict(track=names[r["index"]], time_s=t, off_time_s=r["end"], pitch=r["pitch"], string=r["string"], kind=kind, token=r["token"])
            assignment.append(asg)
            pw_targets.append((r["index"], r["owner"], asg))
            if kind == "palm-mute":
                events.append([round((t + 0.03) * SR), 5, r["string"] - 1, r["owner"], 0, 0, 0, 0, 0, 0, r["token"]])
            if kind in ("slide", "bend"):
                target = r["pitch"] + float(art["to"])
                assign_fn(target, config, r["string"])
                end_tick = r["score_tick"] + float(art["duration_beats"]) * bars.beat_length_at(r["score_tick"])
                length = round((at(r["index"], end_tick) - t) * SR)
                events.append([round(t * SR), 2, r["string"] - 1, r["owner"], target, 0, max(1, length), art.get("shape") == "ease", 0, 0, r["token"]])

    if pws:
        for index, track_pw in pws.items():
            for t_pw, semi in track_pw:
                for rec_index, rec_owner, rec in pw_targets:
                    if rec_index == index and rec["time_s"] < t_pw < rec["off_time_s"]:
                        target = _bend_clamp(rec["pitch"] + semi, rec["string"] - 1)
                        events.append([round(t_pw * SR), 2, rec["string"] - 1, rec_owner, target, 0, round(0.012 * SR), 0, 0, 0, rec["token"]])

    if extra_events is not None:
        extra_events(performed, indices, names, tempo, events, assignment)

    for index, tick, string in damps:
        t = at(index, tick)
        candidates = [r for r in damp_history if r["index"] == index and r["time"] < t and (string is None or r["string"] == string)]
        if not candidates:
            raise ValueError("damp needs a preceding note")
        for s in {r["string"] for r in candidates}:
            r = max((q for q in candidates if q["string"] == s), key=lambda q: q["time"])
            events.append([round(t * SR), 5, s - 1, r["owner"], 0, 0, 0, 0, 0, 0, r["token"]])

    events.sort(key=lambda ev: (ev[0], 0 if ev[1] == 1 else 1))
    end_tick = max(sum(m.time for m in track) for track in performed.tracks)
    end = max(tempo.seconds_at(end_tick), max((ev[0] + ev[6] for ev in events), default=0) / SR)
    tail = float(config["engine"]["tail_seconds"]) if tail_seconds is None else float(tail_seconds)
    margin = tail / 2 if finish_margin is None else float(finish_margin)
    events = finish(events, end + margin)
    events.sort(key=lambda ev: (ev[0], 0 if ev[1] == 1 else 1))
    return events, end + tail, assignment


def schedule(performed, score, settings, indices, config):
    return schedule_guitar(
        performed, score, settings, indices, config,
        prefix="guitar", assign_fn=assign_string, note_fn=note, strum_fn=strum,
    )


def main():
    manifest, data = load_manifest(__doc__)
    options = data["settings"].get("guitar_model", {})
    check_options(options, {"preset", "output_gain", "tuning", "capo"}, "guitar_model")
    path = preset_path("guitar", options.get("preset"))
    c = configure(load_config(path), options.get("tuning", "standard"), options.get("capo", 0))
    if "output_gain" in options:
        c["engine"]["output_gain"] = validate_gain(options["output_gain"])
    performed, score = mido.MidiFile(data["performed_midi"]), mido.MidiFile(data["score_midi"])
    indices = [job["index"] for job in data["jobs"]]
    events, seconds, assignment = schedule(performed, score, data["settings"], indices, c)
    render([], 0.001, len(indices), c)
    start = time.perf_counter()
    audio = render(events, seconds, len(indices), c)
    elapsed = time.perf_counter() - start
    stems = write_owner_stems(data["jobs"], audio, "guitar", path, config_digest(path, options), options)
    metrics = dict(
        stems=stems, audio_seconds=seconds, render_seconds=elapsed,
        realtime_factor=seconds / elapsed, assignment=assignment,
        peak=float(np.max(np.abs(audio), initial=0)), assignment_statistics=assignment_statistics(events),
    )
    write_metrics(manifest, metrics, f"Guitar ({path.stem}): {seconds:.2f}s in {elapsed:.3f}s ({seconds/elapsed:.1f}x realtime)")


if __name__ == "__main__":
    main()
