"""Shared MIDI track selection, instrument registry and ensemble routing."""
from __future__ import annotations
from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Any
import mido

@dataclass(frozen=True)
class InstrumentSpec:
    """Declarative registry entry for an instrument or physical model."""
    renderer: str | None = None
    suffix: str | None = None
    mix: tuple[float, float] | None = (0.0, 0.0)
    stereo: bool = False
    sfz: str | None = None
    cc64: bool = False
    singer: bool = False


# Single source of truth for instruments and physical models; the module-level
# collections below are derived from this table and remain mutable for host extensions.
INSTRUMENT_SPECS: dict[str, InstrumentSpec] = {
    # Sampled-only instruments (a project supplies its own SFZ files).
    "grand": InstrumentSpec(mix=(0.0, 0.15), stereo=True, sfz="soundfonts/SalamanderGrandPiano-SFZ+FLAC-V3+20200602/SalamanderGrandPiano-V3+20200602.sfz", cc64=True),
    "upright": InstrumentSpec(mix=(0.0, 0.15), stereo=True, sfz="instruments/upright.sfz", cc64=True),
    "banjo-thumb": InstrumentSpec(mix=(2.0, 0.35), sfz="instruments/banjo-thumb.sfz", cc64=True),
    # Physical models (some also have sampled counterparts).
    "banjo": InstrumentSpec("render_model.py", suffix="models", mix=(2.0, 0.35), sfz="instruments/banjo.sfz", cc64=True),
    "fiddle": InstrumentSpec("render_fiddle.py"),
    "viola": InstrumentSpec("render_fiddle.py"),
    "cello": InstrumentSpec("render_fiddle.py"),
    "rababa": InstrumentSpec("render_rababa.py", mix=(0.0, -0.15)),
    "chimera": InstrumentSpec("render_chimera.py", singer=True),
    "flabiol": InstrumentSpec("render_flabiol.py", mix=(0.0, -0.2)),
    "xeremia": InstrumentSpec("render_xeremia.py", mix=(0.0, 0.2)),
    "trumpet": InstrumentSpec("render_chamber_winds.py", mix=(0.0, 0.15)),
    "french-horn": InstrumentSpec("render_chamber_winds.py", mix=(0.0, -0.25)),
    "trombone": InstrumentSpec("render_chamber_winds.py", mix=(0.0, 0.25)),
    "clarinet": InstrumentSpec("render_chamber_winds.py", mix=(0.0, -0.15)),
    "flute": InstrumentSpec("render_chamber_winds.py", mix=(0.0, -0.3)),
    "nay": InstrumentSpec("render_nay.py", mix=(0.0, 0.15)),
    "mizmar": InstrumentSpec("render_mizmar.py", mix=(0.0, 0.1)),
    "skinpipe": InstrumentSpec("render_skinpipe.py", mix=(0.0, -0.1)),
    "guitar": InstrumentSpec("render_guitar.py", mix=(-6.0, -0.35), sfz="instruments/guitar.sfz", cc64=True),
    "electric-guitar": InstrumentSpec("render_electric_guitar.py", cc64=True),
    "mandolin": InstrumentSpec("render_folk_strings.py"),
    "dobro": InstrumentSpec("render_folk_strings.py"),
    "kisir": InstrumentSpec("render_kisir.py", mix=(0.0, 0.2), cc64=True),
    "oud": InstrumentSpec("render_oud.py", cc64=True),
    "qanun": InstrumentSpec("render_qanun.py", mix=(0.0, 0.2), cc64=True),
    "electric-bass": InstrumentSpec("render_electric_bass.py"),
    "tambori": InstrumentSpec("render_mallorca_percussion.py"),
    "castanyoles": InstrumentSpec("render_mallorca_percussion.py"),
    "ximbomba": InstrumentSpec("render_mallorca_percussion.py"),
    "piano": InstrumentSpec("render_piano.py", mix=None),
    "drums": InstrumentSpec("render_drums.py", stereo=True),
    "organ": InstrumentSpec("render_keys.py", stereo=True),
    "pipe-organ": InstrumentSpec("render_keys.py", stereo=True),
    "electric-piano": InstrumentSpec("render_keys.py", stereo=True, cc64=True),
    "accordion": InstrumentSpec("render_accordion.py", stereo=True),
    "bass": InstrumentSpec("render_bass.py", mix=(6.0, 0.0), sfz="instruments/bass.sfz", cc64=True),
    "tr808": InstrumentSpec("render_drum_machine.py", stereo=True),
    "tr808-bass": InstrumentSpec("render_drum_machine.py", stereo=True),
    "tr909": InstrumentSpec("render_drum_machine.py", stereo=True),
    "linn": InstrumentSpec("render_drum_machine.py", stereo=True),
    "tambourine": InstrumentSpec("render_shaken_struck.py", mix=(0.0, 0.25)),
    "shaker": InstrumentSpec("render_shaken_struck.py", mix=(0.0, -0.25)),
    "handclaps": InstrumentSpec("render_shaken_struck.py"),
    "hand-percussion": InstrumentSpec("render_shaken_struck.py", mix=(0.0, 0.15)),
    "glockenspiel": InstrumentSpec("render_shaken_struck.py"),
    "celesta": InstrumentSpec("render_shaken_struck.py", cc64=True),
}

ALIASES = {"piano": "grand", "upright-bass": "bass", "meatbass": "bass"}
PIANOS = frozenset(("grand", "upright"))
SFZ_INSTRUMENTS = {name: Path(spec.sfz) for name, spec in INSTRUMENT_SPECS.items() if spec.sfz is not None}
MODELS = frozenset(name for name, spec in INSTRUMENT_SPECS.items() if spec.renderer is not None)
MODEL_ONLY_INSTRUMENTS = frozenset(
    name for name, spec in INSTRUMENT_SPECS.items()
    if spec.renderer is not None and spec.sfz is None and name not in ALIASES
)
STEREO_INSTRUMENTS = frozenset(name for name, spec in INSTRUMENT_SPECS.items() if spec.stereo)
PLAYABLE_KEYS = {
    "bass": frozenset(range(12, 66)) | frozenset(range(72, 80)),
    "guitar": frozenset(range(39, 86)),
    "electric-guitar": frozenset(range(38, 87)),
    "banjo": frozenset((36, 38, 96, 98, 100, 101, 103, 105)) | frozenset(range(41, 46)) | frozenset(range(48, 94)),
    "banjo-thumb": frozenset(range(65, 70)),
}
# Relative, pre-master gains; center uses -3 dB per channel for mono sources.
MIX_DEFAULTS = {name: spec.mix for name, spec in INSTRUMENT_SPECS.items() if spec.mix is not None}
# Instruments whose sustain mechanism is verified by tests/probes. Others use note-off extension.
CC64_SUSTAIN = frozenset(name for name, spec in INSTRUMENT_SPECS.items() if spec.cc64)


def aliases(name: str) -> set[str]:
    name = name.strip().casefold().rstrip(":")
    return {name, *[part.strip() for part in name.split(":") if part.strip()]}


def matching_tracks(selector: Any, note_tracks: list[int], names: dict[int, str]) -> list[int]:
    if isinstance(selector, int) or str(selector).isdigit():
        ordinal = int(selector)
        if not 1 <= ordinal <= len(note_tracks):
            raise ValueError(f"track {selector!r} does not select a note-bearing MIDI track")
        return [note_tracks[ordinal-1]]
    target = str(selector).strip().casefold().rstrip(":")
    exact = [i for i in note_tracks if names.get(i, "").strip().casefold().rstrip(":") == target]
    return exact or [i for i in note_tracks if target in aliases(names.get(i, ""))]


@dataclass(frozen=True)
class Binding:
    instrument: str
    gain_db: float
    pan: float
    model: str | None = None
    eq: tuple[tuple[str, float, float], ...] = ()
    room_send: float = 1.0   # share of the stem sent to the convolution room (its dry share is unchanged)


EQ_TYPES = ("highshelf", "lowshelf", "peak", "lowpass", "highpass")


def parse_eq(selector: str, bands) -> tuple[tuple[str, float, float], ...]:
    """`eq = [{type, hz, db}]`: the instrument's tone in this piece, applied to its raw render.

    Shelves and peaks take `db` (peaks are one octave wide); lowpass/highpass are 12 dB/octave
    and take no `db`.
    """
    if not isinstance(bands, list):
        raise ValueError(f"eq for {selector!r} must be a list of {{type, hz, db}} tables")
    out = []
    for band in bands:
        if not isinstance(band, dict) or band.get("type") not in EQ_TYPES or set(band) - {"type", "hz", "db"}:
            raise ValueError(f"eq band for {selector!r} needs type (one of {EQ_TYPES}), hz and db: {band!r}")
        hz = float(band.get("hz", 0))
        db = float(band.get("db", 0))
        cut = band["type"] in ("lowpass", "highpass")
        if not 20 <= hz <= 20000 or not -30 <= db <= 12 or (cut and "db" in band) or (not cut and "db" not in band):
            raise ValueError(f"eq band for {selector!r}: hz 20..20000, db -30..12 (none for lowpass/highpass): {band!r}")
        out.append((band["type"], hz, db))
    return tuple(out)


def eq_filter(eq) -> str:
    """The ffmpeg filter chain for a binding's eq, or '' when it has none."""
    parts = []
    for kind, hz, db in eq:
        if kind in ("lowpass", "highpass"):
            parts.append(f"{kind}=f={hz:g}:p=2")
        elif kind == "peak":
            parts.append(f"equalizer=f={hz:g}:t=o:w=1:g={db:g}")
        else:
            parts.append(f"{kind}=f={hz:g}:g={db:g}")
    return ",".join(parts)


def resolve_instruments(midi: mido.MidiFile, settings: dict) -> dict[int, Binding]:
    """All note tracks must be mapped; a named banjo thumb inherits its band's banjo mix."""
    note_tracks = [i for i, t in enumerate(midi.tracks)
                   if any(m.type == "note_on" and m.velocity for m in t)]
    names = {i: t.name for i, t in enumerate(midi.tracks)}
    table = settings.get("instruments")
    if table is None:
        return {i: Binding("grand", 0.0, 0.0) for i in note_tracks}
    if not isinstance(table, dict) or not table:
        raise ValueError("instruments must be a nonempty track-to-instrument table")
    bindings = {}
    for selector, value in table.items():
        options = {"instrument": value} if isinstance(value, str) else value
        if not isinstance(options, dict) or not ({"instrument", "model"} & set(options)):
            raise ValueError(f"instrument mapping {selector!r} needs instrument or model = 'name'")
        model = options.get("model")
        if "model" in options and (model not in MODELS or "instrument" in options):
            raise ValueError(f"model mappings need model = one of {sorted(MODELS)}, without instrument")
        unknown = set(options) - {"instrument", "model", "gain_db", "gain", "pan", "eq", "room_send"}
        if unknown:
            raise ValueError(f"unknown instrument options for {selector!r}: {sorted(unknown)}")
        requested = options.get("instrument", model)
        if not isinstance(requested, str):
            raise ValueError(f"instrument name for {selector!r} must be a string")
        instrument = ALIASES.get(requested, requested)
        if instrument in MODEL_ONLY_INSTRUMENTS and model != instrument:
            raise ValueError(f"{instrument!r} exists only as a physical model: use model = {instrument!r}")
        if instrument not in SFZ_INSTRUMENTS and instrument not in MODEL_ONLY_INSTRUMENTS:
            raise ValueError(f"unknown instrument {instrument!r}; choices: {', '.join(SFZ_INSTRUMENTS)}")
        gain, pan = MIX_DEFAULTS[instrument]
        gain = float(options.get("gain_db", options.get("gain", gain)))
        pan = float(options.get("pan", pan))
        if not math.isfinite(gain) or not -60 <= gain <= 24 or not math.isfinite(pan) or not -1 <= pan <= 1:
            raise ValueError(f"invalid gain/pan for {selector!r}: gain -60..24 dB, pan -1..1")
        room_send = float(options.get("room_send", 1.0))
        if not math.isfinite(room_send) or not 0 <= room_send <= 1:
            raise ValueError(f"room_send for {selector!r} must be 0..1")
        matches = matching_tracks(selector, note_tracks, names)
        if not matches:
            raise ValueError(f"instrument track {selector!r} matched no note tracks; names: {names}")
        for index in matches:
            if index in bindings:
                raise ValueError(f"MIDI track {names[index]!r} mapped more than once")
            bindings[index] = Binding(instrument, gain, pan, model, parse_eq(selector, options.get("eq", [])), room_send)
    banjos = set(b for b in bindings.values() if b.instrument == "banjo")
    skinpipes = [b for i, b in bindings.items() if b.model == "skinpipe" and "skinthumb" not in aliases(names[i])]
    for index in note_tracks:
        if index not in bindings and "skinthumb" in aliases(names[index]) and len(skinpipes) == 1:
            bindings[index] = skinpipes[0]
        thumb = "thumb" in aliases(names[index])
        if index not in bindings and thumb and len(banjos) == 1:
            gm_names = [m.name.casefold() for m in midi.tracks[index] if m.type == "instrument_name"]
            if "banjo" in gm_names or next(iter(banjos)).model == "banjo":
                bindings[index] = next(iter(banjos))
        if index not in bindings:
            raise ValueError(f"unmapped note track {names[index]!r} (ordinal {note_tracks.index(index)+1})")
        if thumb and bindings[index].instrument == "banjo":
            bindings[index] = replace(bindings[index], instrument="banjo-thumb")
    return bindings
