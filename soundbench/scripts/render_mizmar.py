"""Render Egyptian mizmar and arghul stems from a studio JSON manifest.

Honors standard MIDI pitchwheel (default `bend_range = 2.0` semitones = +/-200c
for +/-8192, persistent per channel across notes) alongside `[mizmar_model]`
options: `preset`, `output_gain`, `maqam`, `tonic`, `nuance`, `tuning_cents`,
`bend_range`, `drone_midi`, and `drone_gain`.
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
from soundbench.scripts.models.mizmar import load_config, parse_midi_or_note, render
from soundbench.scripts.paths import preset_bytes, preset_label, preset_path
from soundbench.scripts.perform import TempoMap

ALLOWED_OPTIONS = frozenset({"preset", "output_gain", "drone_midi", "drone_gain"}) | maqam.TUNING_OPTION_KEYS


def midi_track_events(midi: mido.MidiFile, index: int) -> tuple[list[dict], list[dict]]:
    """Read notes (preserving MIDI channel) and CCs for one track."""
    tempo = TempoMap(midi)
    active: dict[tuple[int, int], deque] = defaultdict(deque)
    rows: list[dict] = []
    controls: list[dict] = []
    tick = 0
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
                raise ValueError("mizmar MIDI has unmatched note-off")
            active[msg.channel, msg.note].popleft()["off"] = at
    if any(active.values()):
        raise ValueError("mizmar MIDI has notes without release")
    return rows, controls


def write_float_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    """Write unnormalized finite float32 stereo WAV (mono duplicated for mixer pan)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not np.all(np.isfinite(audio)):
        raise ValueError("non-finite mizmar output")
    stereo = np.repeat(np.asarray(audio, dtype=np.float32)[:, None], 2, axis=1)
    wavfile.write(path, sr, stereo)


def selected_config(settings: dict):
    """Resolve `[mizmar_model]` options against the chosen preset and maqam tuning."""
    options = dict(settings.get("mizmar_model", {}))
    extra = set(options) - ALLOWED_OPTIONS
    if extra:
        raise ValueError(f"unknown mizmar_model options: {sorted(extra)}")
    path = preset_path("mizmar", options.get("preset"))
    config = load_config(path=path)

    if "output_gain" in options:
        gain = float(options["output_gain"])
        if not np.isfinite(gain) or not 0.0 < gain <= 10.0:
            raise ValueError("output_gain must be finite and in (0, 10]")
        config["output_gain"] = gain

    preset_tuning = {k: config[k] for k in ("maqam", "tonic", "nuance", "bend_range") if k in config}
    tuning_opts = {**preset_tuning, **{k: options[k] for k in maqam.TUNING_OPTION_KEYS if k in options}}
    tuning = maqam.parse_tuning(tuning_opts) if tuning_opts else maqam.EQUAL_TUNING

    if "drone_gain" in options:
        dg = float(options["drone_gain"])
        if not np.isfinite(dg) or not 0.0 <= dg <= 2.0:
            raise ValueError("drone_gain must be finite and in [0, 2]")
        config["drone_gain"] = dg

    if "drone_midi" in options:
        config["drone_midi"] = parse_midi_or_note(options["drone_midi"], tonic_pc=tuning.tonic)
    elif isinstance(config.get("drone_midi"), str):
        config["drone_midi"] = parse_midi_or_note(config["drone_midi"], tonic_pc=tuning.tonic)

    digest = hashlib.sha256(
        preset_bytes(path) + json.dumps(options, sort_keys=True).encode()
    ).hexdigest()
    return config, path, digest, options, tuning


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text())
    config, path, digest, options, tuning = selected_config(data.get("settings", {}))
    midi = mido.MidiFile(data["performed_midi"])
    tempo = TempoMap(midi)
    ticks = max(sum(m.time for m in t) for t in midi.tracks)
    seconds = float(tempo.seconds_at(ticks)) + float(config["tail_seconds"])
    stems, schedule, peak = {}, {}, 0.0
    start = time.perf_counter()
    for job in data["jobs"]:
        rows, controls = midi_track_events(midi, job["index"])
        bends = maqam.read_pitchwheels(midi.tracks[job["index"]], tempo, range_cents=tuning.bend_range_cents)
        audio = render(rows, seconds, config, controls, bends, tuning=tuning, track_id=job["index"])
        write_float_wav(Path(job["output"]), audio, int(config["sample_rate"]))
        peak = max(peak, float(np.max(np.abs(audio), initial=0.0)))
        stems[str(job["index"])] = dict(
            engine="model",
            model="mizmar",
            parameters=preset_label(path),
            parameters_sha256=digest,
            overrides=options,
        )
        schedule[str(job["index"])] = dict(
            notes=rows,
            controls=controls,
            bends={str(ch): evs for ch, evs in bends.items()},
        )
    metrics = dict(
        stems=stems,
        audio_seconds=seconds,
        render_seconds=time.perf_counter() - start,
        peak=peak,
        schedule=schedule,
        includes_compile_or_cache=True,
    )
    args.manifest.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"mizmar: {len(stems)} stem(s), {seconds:.2f}s, peak {peak:.3f}")


if __name__ == "__main__":
    main()
