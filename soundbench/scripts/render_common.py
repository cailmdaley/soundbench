"""Shared manifest, MIDI, preset-digest, WAV and metrics plumbing for stem renderers."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import hashlib
import json
import math
from pathlib import Path
import wave

import mido
import numpy as np
from scipy.io import wavfile

from soundbench.scripts.instrumentation import matching_tracks
from soundbench.scripts.paths import preset_bytes, preset_label
from soundbench.scripts.perform import BarMap, TempoMap


def load_manifest(description: str | None = None) -> tuple[Path, dict]:
    """Parse a single manifest CLI argument and load its JSON body."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("manifest", type=Path)
    path = parser.parse_args().manifest
    return path, json.loads(path.read_text())


def manifest_model(manifest: Path, data: dict, choices, *, field: str = "model") -> str:
    """Resolve a model name from the manifest field or filename suffix."""
    model = data.get(field)
    if model is None:
        stem = manifest.stem
        for candidate in sorted(choices, key=len, reverse=True):
            if stem.endswith("." + candidate):
                model = candidate
                break
    if model not in choices:
        raise ValueError(f"manifest must name one of {', '.join(choices)}")
    return model


def check_options(options, allowed, label: str):
    """Reject non-dict or unknown option keys for a model settings block."""
    if not isinstance(options, dict):
        raise ValueError(f"{label} must be a table")
    unknown = set(options) - set(allowed)
    if unknown:
        raise ValueError(f"unknown {label} option(s): {sorted(unknown)}")


def validate_gain(value, *, max_gain: float | None = None, exclusive_max: bool = False, label: str = "output_gain") -> float:
    """Validate a positive finite output gain, with optional upper bound."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"invalid {label}")
    gain = float(value)
    above = gain >= max_gain if exclusive_max else gain > max_gain if max_gain is not None else False
    if not math.isfinite(gain) or gain <= 0 or (max_gain is not None and above):
        raise ValueError(f"invalid {label}")
    return gain


def config_digest(path: Path | None, options=None, *, extra: bytes = b"", omit_empty: bool = False) -> str:
    """SHA-256 of resolved preset bytes, optional calibration bytes, and serialized overrides."""
    raw = preset_bytes(path) if path is not None else b""
    opt = b"" if (options is None or (omit_empty and not options)) else json.dumps(options, sort_keys=True).encode()
    return hashlib.sha256(raw + extra + opt).hexdigest()


def midi_end_seconds(midi: mido.MidiFile, tail_seconds: float = 0.0) -> float:
    """Total render length in seconds: last MIDI event across all tracks plus tail."""
    end = max((sum(m.time for m in track) for track in midi.tracks), default=0)
    return TempoMap(midi).seconds_at(end) + tail_seconds


def extract_track_events(
    midi: mido.MidiFile,
    index: int,
    *,
    controls=None,
    include_channel: bool = False,
    include_seq: bool = False,
    strict_release: bool = True,
    cc_dict: bool = False,
    error_prefix: str = "MIDI",
):
    """Extract FIFO-paired notes and optional CC events from one MIDI track."""
    tempo = TempoMap(midi)
    active = defaultdict(deque)
    rows, ccs, tick = [], [], 0
    keep_all = controls == "all"
    cc_set = None if (controls is None or keep_all) else set(controls)
    for seq, msg in enumerate(midi.tracks[index]):
        tick += msg.time
        at = tempo.seconds_at(tick)
        if msg.type == "control_change" and (keep_all or (cc_set is not None and msg.control in cc_set)):
            if cc_dict:
                ccs.append(dict(time=at, control=msg.control, value=msg.value))
            elif include_seq:
                ccs.append((at, msg.control, msg.value, seq))
            else:
                ccs.append((at, msg.control, msg.value, msg.channel))
        elif msg.type == "note_on" and msg.velocity:
            row = dict(time=at, off=None, pitch=msg.note, velocity=msg.velocity)
            if include_channel:
                row["channel"] = msg.channel
            if include_seq:
                row["on_seq"] = seq
            rows.append(row)
            active[msg.channel, msg.note].append(row)
        elif msg.type in ("note_off", "note_on"):
            queue = active[msg.channel, msg.note]
            if not queue:
                if strict_release:
                    raise ValueError(f"{error_prefix} has unmatched note-off")
                continue
            row = queue.popleft()
            row["off"] = at
            if include_seq:
                row["off_seq"] = seq
    if any(active.values()):
        raise ValueError(f"{error_prefix} has unterminated notes without release")
    return rows, ccs


def write_pcm32_wav(path, audio, sr: int = 48000, *, stereo_only: bool = False, label: str = "model"):
    """Write finite, non-clipping 32-bit PCM stereo WAV (duplicating mono when allowed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not np.all(np.isfinite(audio)):
        raise ValueError(f"non-finite {label} output")
    if np.max(np.abs(audio), initial=0) >= 1:
        raise ValueError(f"{label} clips; lower output_gain")
    pcm = np.rint(audio * 2147483647).astype("<i4")
    if stereo_only:
        if pcm.ndim != 2 or pcm.shape[1] != 2:
            raise ValueError(f"{label} stems are stereo")
        stereo = pcm
    elif pcm.ndim == 2 and pcm.shape[1] == 2:
        stereo = pcm
    elif pcm.ndim == 1:
        stereo = np.repeat(pcm[:, None], 2, axis=1)
    else:
        raise ValueError(f"{label} output must be mono (N,) or stereo (N, 2), got {pcm.shape}")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(4)
        wav.setframerate(sr)
        wav.writeframes(stereo.tobytes())


def write_float32_wav(path, audio, sr: int = 48000, *, check_clip: bool = True, label: str = "wind"):
    """Write finite float32 stereo WAV (mono duplicated so equal-power pan applies once)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not np.all(np.isfinite(audio)) or (check_clip and np.max(np.abs(audio), initial=0) >= 1):
        raise ValueError(f"non-finite or clipping {label} output")
    stereo = np.repeat(np.asarray(audio, dtype=np.float32)[:, None], 2, axis=1)
    wavfile.write(path, sr, stereo)


def write_metrics(manifest_path: Path, metrics: dict, summary: str | None = None, *, default=None):
    """Write `<manifest>.metrics.json` and optionally print a one-line summary."""
    manifest_path.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2, default=default) + "\n")
    if summary:
        print(summary)


def stem_entry(model: str, path: Path, digest: str, options=None, *, relative: bool = True, **extra) -> dict:
    """Standard per-stem provenance dictionary written into `<manifest>.metrics.json`."""
    entry = {
        "engine": "model",
        "model": model,
        **extra,
        "parameters": preset_label(path) if relative else str(path),
        "parameters_sha256": digest,
    }
    if options is not None:
        entry["overrides"] = options
    return entry


def write_owner_stems(jobs, audio, model: str, path: Path, digest: str, options=None, *,
                      relative: bool = False, sr: int = 48000, label: str = "model", **extra) -> dict:
    """Write one PCM32 WAV per owner job and return the `stems` provenance mapping."""
    stems = {}
    for owner, job in enumerate(jobs):
        write_pcm32_wav(Path(job["output"]), audio[owner], sr, label=label)
        stems[str(job["index"])] = stem_entry(model, path, digest, options, relative=relative, **extra)
    return stems


def pin_tracks(settings: dict, key: str, indices: list[int], names: dict[int, str], max_string: int) -> dict[int, int]:
    """Resolve explicit track-to-string pins from `settings[key]`."""
    pins = {}
    for selector, string in settings.get(key, {}).items():
        matches = matching_tracks(selector, indices, names)
        if not matches or type(string) is not int or not 1 <= string <= max_string:
            raise ValueError(f"{key} needs matching tracks and strings 1..{max_string}")
        for index in matches:
            if index in pins:
                raise ValueError(f"duplicate {key} mapping")
            pins[index] = string
    return pins


def align_scored_notes(performed: mido.MidiFile, score: mido.MidiFile, indices: list[int], pins: dict[int, int], note_reader):
    """Pair performed notes with scored notes per track and build a score-tick interpolator."""
    tempo, source_tempo, bars = TempoMap(performed), TempoMap(score), BarMap(score)
    rows_by_track, anchors = {}, {}
    for owner, index in enumerate(indices):
        scored = defaultdict(deque)
        for row in note_reader(score, index):
            scored[row["pitch"]].append(row)
        played = note_reader(performed, index)
        groups = defaultdict(list)
        for row in played:
            if not scored[row["pitch"]]:
                raise ValueError("score/performance note mismatch")
            src = scored[row["pitch"]].popleft()
            row.update(
                owner=owner,
                index=index,
                score_tick=src["tick"],
                time=tempo.seconds_at(row["tick"]),
                end=tempo.seconds_at(row["off"]),
                explicit=pins.get(index),
            )
            groups[source_tempo.seconds_at(src["tick"])].append(row["time"])
        if any(scored.values()):
            raise ValueError("unmatched scored notes")
        xs = np.array(sorted(groups))
        ys = np.array([np.mean(groups[t]) for t in xs])
        anchors[index] = (xs, ys)
        rows_by_track[index] = played

    def at(index: int, tick: float) -> float:
        x, y = anchors[index]
        if not len(x):
            raise ValueError("gesture track has no notes")
        t = source_tempo.seconds_at(tick)
        if t < x[0]:
            return max(0.0, t + y[0] - x[0])
        if t > x[-1]:
            return t + y[-1] - x[-1]
        return float(np.interp(t, x, y))

    return rows_by_track, at, tempo, source_tempo, bars
