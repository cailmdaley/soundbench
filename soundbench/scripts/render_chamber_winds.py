"""Render brass, clarinet or flute stems from a studio JSON manifest.

The model is named by the manifest's suffix (`<piece>.trumpet.json`) or its
`instrument` field. `[<model>_model]` settings accept `preset` and `output_gain`.
"""
from pathlib import Path
import time

import mido
import numpy as np

from soundbench.scripts.models.chamber_winds import INSTRUMENTS, load_config, render
from soundbench.scripts.paths import preset_label, preset_path
from soundbench.scripts.perform import TempoMap
from soundbench.scripts.render_common import (
    check_options,
    config_digest,
    load_manifest,
    manifest_model,
    midi_end_seconds,
    validate_gain,
    write_float32_wav,
    write_metrics,
)
from soundbench.scripts.render_winds import midi_controls


def midi_bends(midi, index, range_cents=200.0):
    """Pitch-wheel events on one track, in cents (±200 c for full 14-bit range)."""
    tempo = TempoMap(midi)
    bends, tick = [], 0
    for msg in midi.tracks[index]:
        tick += msg.time
        if msg.type == "pitchwheel":
            bends.append(dict(time=tempo.seconds_at(tick), cents=msg.pitch / 8192.0 * range_cents))
    return bends


def write_float_wav(path, audio, sr):
    """Write unnormalized finite float32 stereo WAV (mono duplicated for mixer pan)."""
    write_float32_wav(path, audio, sr, check_clip=False, label="chamber wind")


def main():
    manifest, data = load_manifest(__doc__)
    instrument = manifest_model(manifest, data, INSTRUMENTS, field="instrument")
    options = data.get("settings", {}).get(f"{instrument.replace('-', '_')}_model", {})
    check_options(options, {"preset", "output_gain"}, f"{instrument}_model")
    path = preset_path(instrument, options.get("preset"))
    config = load_config(instrument, path)
    if "output_gain" in options:
        config["output_gain"] = validate_gain(options["output_gain"])
    digest = config_digest(path, options)
    midi = mido.MidiFile(data["performed_midi"])
    seconds = midi_end_seconds(midi, config["tail_seconds"])
    stems, schedule, peak = {}, {}, 0.0
    start = time.perf_counter()
    for job in data["jobs"]:
        rows, controls = midi_controls(midi, job["index"])
        bends = midi_bends(midi, job["index"])
        audio = render(rows, seconds, config, instrument, controls, track_id=job["index"], bends=bends)
        write_float_wav(Path(job["output"]), audio, config["sample_rate"])
        peak = max(peak, float(np.max(np.abs(audio), initial=0)))
        stems[str(job["index"])] = dict(engine="model", model=instrument, parameters=preset_label(path),
                                        parameters_sha256=digest, overrides=options)
        schedule[str(job["index"])] = dict(notes=rows, controls=controls, bends=bends)
    metrics = dict(stems=stems, audio_seconds=seconds, render_seconds=time.perf_counter() - start, peak=peak,
                   schedule=schedule, includes_compile_or_cache=True)
    write_metrics(manifest, metrics, f"{instrument}: {len(stems)} stem(s), {seconds:.2f}s, peak {peak:.3f}")


if __name__ == "__main__":
    main()
