#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["mido>=1.3,<2", "numpy>=1.26", "numba>=0.61", "scipy>=1.11"]
# ///
"""Render Arabic qanun MIDI with maqam mandal tuning, pitchwheel, tremolos, and hand damping."""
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

from soundbench.scripts.models.guitar_release import finish
from soundbench.scripts.models.maqam import (
    TUNING_OPTION_KEYS,
    parse_tuning,
    pitch_curve_for_note,
    read_pitchwheels,
    sample_pitch_curve,
)
from soundbench.scripts.models.qanun import (
    MAX_PITCH,
    MIN_PITCH,
    SR,
    load_config,
    note,
    render,
    tremolo,
)
from soundbench.scripts.paths import preset_bytes, preset_path
from soundbench.scripts.perform import TempoMap
from soundbench.scripts.render_model import assignment_statistics, write_wav

ALLOWED_OPTIONS = {"preset", "output_gain", "seed"} | set(TUNING_OPTION_KEYS)


def _clamp_pitch(pitch: float) -> float:
    return min(MAX_PITCH, max(MIN_PITCH, float(pitch)))


def schedule(midi: mido.MidiFile, settings: dict, indices: list[int], config: dict):
    """Translate MIDI tracks + `[qanun_model]` tuning into 11-column qanun engine events."""
    tempo = TempoMap(midi)
    options = settings.get("qanun_model", {})
    unknown = set(options) - ALLOWED_OPTIONS
    if unknown:
        raise ValueError(f"unknown qanun_model options: {sorted(unknown)}")
    tuning = parse_tuning(options)
    names = {i: midi.tracks[i].name for i in indices}

    records = []
    bends_by_track: dict[int, dict[int, list[tuple[float, float]]]] = {}
    duration = 0.0

    for owner, index in enumerate(indices):
        bends_by_track[index] = read_pitchwheels(midi.tracks[index], tempo, tuning.bend_range_cents)
        # CC20 tremolo rate (42 -> ~12/s), CC21 evenness (112 -> 0.88), CC22 accent (34 -> 1.12)
        # CC23 mode (0 pluck, 64 unison tremolo, 96 octave tremolo, 127 choked/hand-damped)
        # CC25 hand (0..42 auto-alternate, 43..84 right, 85..127 left)
        # CC64 sustain / open-course let-ring, CC71 soft hand damping (0..127)
        state = defaultdict(lambda: {20: 42, 21: 112, 22: 34, 23: 0, 25: 0, 64: 0, 71: 0})
        pending = defaultdict(deque)
        sustained = defaultdict(list)
        tick = 0
        for order, msg in enumerate(midi.tracks[index]):
            tick += msg.time
            t = float(tempo.seconds_at(tick))
            duration = max(duration, t)
            if msg.type == "control_change" and msg.control in (20, 21, 22, 23, 25, 64, 71):
                state[msg.channel][msg.control] = msg.value
                if msg.control == 64 and msg.value < 64:
                    for rec in sustained.pop(msg.channel, []):
                        rec["off"] = max(rec["off"], t)
                        rec["let_ring"] = False
            elif msg.type == "note_on" and msg.velocity:
                rec = dict(
                    on=t,
                    off=None,
                    midi_off=None,
                    let_ring=False,
                    pitch=int(msg.note),
                    velocity=int(msg.velocity),
                    owner=owner,
                    index=index,
                    channel=int(msg.channel),
                    token=index * 1000000 + order,
                    state=dict(state[msg.channel]),
                )
                records.append(rec)
                pending[(msg.channel, msg.note)].append(rec)
            elif msg.type in ("note_on", "note_off") and pending[(msg.channel, msg.note)]:
                rec = pending[(msg.channel, msg.note)].popleft()
                rec["off"] = t
                rec["midi_off"] = t
                if state[msg.channel][64] >= 64:
                    rec["let_ring"] = True
                    sustained[msg.channel].append(rec)
        if any(pending.values()):
            raise ValueError("every qanun MIDI note needs an explicit note-off")
        for rec_list in sustained.values():
            for rec in rec_list:
                rec["off"] = max(rec["off"], duration)

    events: list[list[float]] = []
    assignment = []
    last_on_by_owner: dict[int, float] = {}
    last_hand_by_owner: dict[int, int] = {}
    choke_t60 = float(config["strings"]["choke_seconds"])

    for r in sorted(records, key=lambda rec: (rec["on"], -rec["pitch"], rec["owner"], rec["token"])):
        t = r["on"]
        effective_off = r["off"]
        midi_off = r["midi_off"]
        if effective_off is None or midi_off is None or midi_off <= t:
            raise ValueError("notes need positive duration")
        st = r["state"]
        ch_bends = bends_by_track[r["index"]].get(r["channel"], ())
        curve = pitch_curve_for_note(r["pitch"], t, midi_off, ch_bends, tuning)
        start_pitch = _clamp_pitch(curve[0][1])
        let_ring = bool(r["let_ring"])

        # Continuous hand damping CC71 maps 1..127 -> 0.45s down to choke_t60
        damp_val = st[71]
        damp_t60 = 0.0
        if damp_val > 0:
            u_d = damp_val / 127.0
            damp_t60 = max(choke_t60, 0.45 * ((choke_t60 / 0.45) ** u_d))

        # Hand selection CC25
        hand_cc = st[25]
        if hand_cc <= 42:
            prev_t = last_on_by_owner.get(r["owner"], -10.0)
            if t - prev_t < 0.16:
                hand = 1 - last_hand_by_owner.get(r["owner"], 0)
            else:
                hand = 0
        elif hand_cc <= 84:
            hand = 0
        else:
            hand = 1
        last_on_by_owner[r["owner"]] = t
        last_hand_by_owner[r["owner"]] = hand

        mode = st[23]
        if 48 <= mode <= 119:
            is_octave = mode >= 96
            rate = 6.0 + 18.0 * st[20] / 127.0
            evenness = st[21] / 127.0
            accent = 1.0 + 0.45 * st[22] / 127.0
            generated = tremolo(
                t,
                effective_off,
                start_pitch,
                r["velocity"],
                100000000 + r["token"] * 4096,
                rate=rate,
                evenness=evenness,
                accent=accent,
                octave=is_octave,
                seed=config["engine"]["seed"],
                owner=r["owner"],
                let_ring=let_ring,
            )
            # Apply mid-note mandal pitchwheel steps to tremolo strokes
            if len(curve) > 1:
                attacks = [ev for ev in generated if ev[1] == 0]
                attack_dts = np.array([a[0] / SR - t for a in attacks], dtype=np.float64)
                deltas = sample_pitch_curve(curve, attack_dts, smooth_ms=0.0) - curve[0][1]
                for idx_a, (a, d0) in enumerate(zip(attacks, deltas)):
                    t_a = a[0] / SR
                    t_next = attacks[idx_a + 1][0] / SR if idx_a + 1 < len(attacks) else effective_off
                    base_a = a[4]
                    a[4] = _clamp_pitch(base_a + float(d0))
                    for (dt_c, p_c) in curve[1:]:
                        at = t + dt_c
                        if t_a < at < t_next:
                            target_p = _clamp_pitch(base_a + (p_c - curve[0][1]))
                            generated.append([round(at * SR), 2, -1, r["owner"], target_p, 0.0, max(1, round(0.004 * SR)), 0.0, 0.0, 0.0, a[10]])
            kind_label = "octave_tremolo" if is_octave else "tremolo"
        else:
            generated = note(
                t,
                effective_off,
                start_pitch,
                r["velocity"],
                r["token"],
                owner=r["owner"],
                hand=hand,
                let_ring=let_ring and mode < 120,
                damp_t60=damp_t60,
            )
            # CC23 >= 120: crisp hand-damped / muted pluck
            if mode >= 120:
                generated.append([round((t + 0.025) * SR), 5, -1, r["owner"], 0.0, 0.0, 0.0, 0.0, 0.0, choke_t60, r["token"]])
                kind_label = "choke"
            else:
                kind_label = "pluck"
            # Mid-note mandal pitchwheel bends
            for dt_c, p_c in curve[1:]:
                at = t + dt_c
                generated.append([round(at * SR), 2, -1, r["owner"], _clamp_pitch(p_c), 0.0, max(1, round(0.004 * SR)), 0.0, 0.0, 0.0, r["token"]])

        events.extend(generated)
        assignment.append(dict(
            track=names[r["index"]],
            time_s=round(t, 5),
            off_time_s=round(effective_off, 5),
            midi_note=r["pitch"],
            sounding_pitch=round(start_pitch, 4),
            hand="left" if hand == 1 else "right",
            kind=kind_label,
            token=r["token"],
        ))

    seconds = duration + float(config["engine"]["tail_seconds"])
    events = finish(events, duration + float(config["engine"]["tail_seconds"]) * 0.65)
    events.sort(key=lambda ev: (ev[0], 0 if ev[1] == 1 else 1))
    return events, seconds, assignment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text())
    options = data["settings"].get("qanun_model", {})
    unknown = set(options) - ALLOWED_OPTIONS
    if unknown:
        raise ValueError(f"unknown qanun_model options: {sorted(unknown)}")
    path = preset_path("qanun", options.get("preset"))
    c = load_config(path)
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
    # Warm Numba kernel cleanly before timing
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
            model="qanun",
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
        assignment=assignment,
        peak=float(np.max(np.abs(audio), initial=0.0)),
        assignment_statistics=assignment_statistics(events),
    )
    args.manifest.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"qanun ({path.stem}): {seconds:.2f}s in {elapsed:.3f}s ({seconds / max(elapsed, 1e-6):.1f}x realtime)")


if __name__ == "__main__":
    main()
