"""Render Egyptian nay and kawala stems from a studio JSON manifest.

`[nay_model]` accepts `preset` (`default`, `kawala`, or a `.toml` path),
`output_gain`, and maqam tuning options (`maqam`, `tonic`, `tuning_cents`,
`bend_range`, `nuance`). Standard MIDI `pitchwheel` is honored persistently
per channel across notes with default `bend_range = 2.0` semitones (+/-200
cents for +/-8192, matching LilyPond `\\include "arabic.ly"` quarter tones).
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path
import time
import mido
import numpy as np
from scipy.io import wavfile

from soundbench.scripts.models import maqam
from soundbench.scripts.models.nay import load_config, render
from soundbench.scripts.paths import preset_bytes, preset_label, preset_path
from soundbench.scripts.perform import TempoMap

ALLOWED_OPTIONS = {"preset", "output_gain"} | set(maqam.TUNING_OPTION_KEYS)


def midi_track_events(midi: mido.MidiFile, index: int) -> tuple[list[dict], list[dict]]:
    """Read notes (retaining MIDI channel) and CCs for one track."""
    tempo = TempoMap(midi)
    active: dict[tuple[int, int], deque] = defaultdict(deque)
    rows, controls, tick = [], [], 0
    for msg in midi.tracks[index]:
        tick += msg.time
        at = float(tempo.seconds_at(tick))
        if msg.type == "control_change":
            controls.append(dict(time=at, control=msg.control, value=msg.value))
        elif msg.type == "note_on" and msg.velocity:
            row = dict(time=at, off=None, pitch=msg.note, velocity=msg.velocity, channel=msg.channel)
            rows.append(row)
            active[msg.channel, msg.note].append(row)
        elif msg.type in ("note_off", "note_on"):
            if not active[msg.channel, msg.note]:
                raise ValueError("nay MIDI has unmatched note-off")
            active[msg.channel, msg.note].popleft()["off"] = at
    if any(active.values()):
        raise ValueError("nay MIDI has notes without release")
    return rows, controls


def write_float_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    """Write unnormalized finite float32 stereo WAV (mono duplicated for mixer pan)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not np.all(np.isfinite(audio)):
        raise ValueError("non-finite nay output")
    stereo = np.repeat(np.asarray(audio, dtype=np.float32)[:, None], 2, axis=1)
    wavfile.write(path, sr, stereo)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text())
    options = data.get("settings", {}).get("nay_model", {})
    extra = set(options) - ALLOWED_OPTIONS
    if extra:
        raise ValueError(f"nay_model accepts {sorted(ALLOWED_OPTIONS)}; got unknown {sorted(extra)}")
    path = preset_path("nay", options.get("preset"))
    config = load_config(path)
    if "output_gain" in options:
        gain = float(options["output_gain"])
        if not np.isfinite(gain) or gain <= 0:
            raise ValueError("output_gain must be finite and positive")
        config["output_gain"] = gain

    tuning_opts = {k: options[k] for k in maqam.TUNING_OPTION_KEYS if k in options}
    tuning = maqam.parse_tuning(tuning_opts) if tuning_opts else maqam.EQUAL_TUNING

    digest = hashlib.sha256(preset_bytes(path) + json.dumps(options, sort_keys=True).encode()).hexdigest()
    midi = mido.MidiFile(data["performed_midi"])
    tempo = TempoMap(midi)
    seconds = tempo.seconds_at(max(sum(m.time for m in t) for t in midi.tracks)) + config["tail_seconds"]
    stems, schedule, peak = {}, {}, 0.0
    start = time.perf_counter()
    for job in data["jobs"]:
        rows, controls = midi_track_events(midi, job["index"])
        bends = maqam.read_pitchwheels(midi.tracks[job["index"]], tempo, range_cents=tuning.bend_range_cents)
        audio = render(rows, seconds, config, controls=controls, track_id=job["index"], bends=bends, tuning=tuning)
        write_float_wav(Path(job["output"]), audio, config["sample_rate"])
        peak = max(peak, float(np.max(np.abs(audio), initial=0.0)))
        stems[str(job["index"])] = dict(
            engine="model", model="nay",
            parameters=preset_label(path), parameters_sha256=digest, overrides=options,
        )
        schedule[str(job["index"])] = dict(
            notes=rows,
            controls=controls,
            bends={str(ch): evs for ch, evs in bends.items()},
        )
    metrics = dict(
        stems=stems, audio_seconds=seconds, render_seconds=time.perf_counter() - start, peak=peak,
        schedule=schedule, includes_compile_or_cache=True,
    )
    args.manifest.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"nay: {len(stems)} stem(s), {seconds:.2f}s, peak {peak:.3f}")


if __name__ == "__main__":
    main()
