"""Render brass, clarinet or flute stems from a studio JSON manifest.

The model is named by the manifest's suffix (`<piece>.trumpet.json`) or its
`instrument` field. `[<model>_model]` settings accept `preset` and `output_gain`.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import mido
import numpy as np
from scipy.io import wavfile
from soundbench.scripts.paths import preset_bytes, preset_label, preset_path
from soundbench.scripts.perform import TempoMap
from soundbench.scripts.render_winds import midi_controls
from soundbench.scripts.models.chamber_winds import INSTRUMENTS, load_config, render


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
    path.parent.mkdir(parents=True, exist_ok=True)
    if not np.all(np.isfinite(audio)):
        raise ValueError("non-finite chamber wind output")
    stereo = np.repeat(np.asarray(audio, dtype=np.float32)[:, None], 2, axis=1)
    wavfile.write(path, sr, stereo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text())
    instrument = data.get("instrument") or args.manifest.stem.rsplit(".", 1)[-1]
    if instrument not in INSTRUMENTS:
        raise ValueError(f"manifest must name one of {', '.join(INSTRUMENTS)}")
    options = data.get("settings", {}).get(f"{instrument.replace('-', '_')}_model", {})
    if set(options) - {"preset", "output_gain"}:
        raise ValueError(f"{instrument}_model accepts preset and output_gain only")
    path = preset_path(instrument, options.get("preset"))
    config = load_config(instrument, path)
    if "output_gain" in options:
        gain = float(options["output_gain"])
        if not np.isfinite(gain) or gain <= 0:
            raise ValueError("output_gain must be finite and positive")
        config["output_gain"] = gain
    digest = hashlib.sha256(preset_bytes(path)+json.dumps(options, sort_keys=True).encode()).hexdigest()
    midi = mido.MidiFile(data["performed_midi"])
    tempo = TempoMap(midi)
    seconds = tempo.seconds_at(max(sum(m.time for m in t) for t in midi.tracks)) + config["tail_seconds"]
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
    metrics = dict(stems=stems, audio_seconds=seconds, render_seconds=time.perf_counter()-start, peak=peak,
                   schedule=schedule, includes_compile_or_cache=True)
    args.manifest.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2)+"\n")
    print(f"{instrument}: {len(stems)} stem(s), {seconds:.2f}s, peak {peak:.3f}")


if __name__ == "__main__":
    main()
