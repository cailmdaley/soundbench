"""Live instrument catalog and one-command musical audition phrases.

`instruments()` reads directly from `soundbench.scripts.model_dispatch.RENDERERS`,
`soundbench.api.presets()`, and `soundbench.scripts.instrumentation.STEREO_INSTRUMENTS`,
so newly registered models appear immediately without editing a static table.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tomllib
from typing import Any

import soundfile as sf

from .api import Note, presets, render
from .qa import QAReport, report
from .scripts import instrumentation, model_dispatch

# Optional descriptive metadata for built-in models: (family, compass, summary).
_MODEL_META: dict[str, tuple[str, str, str]] = {
    "accordion": ("keys", "E1-G7 (28-103)", "Egyptian quarter-tone akordiyon, musette & cassotto"),
    "banjo": ("plucked", "D3-D6 (50-86)", "5-string plucked banjo with bridge/head body"),
    "bass": ("plucked", "E1-G4 (28-67)", "Physical upright bass (pizzicato, slap, damp)"),
    "castanyoles": ("percussion", "keys 60-64", "Mallorcan castanets (femella, mascle, roll, golpe)"),
    "celesta": ("keys", "C4-C8 (60-108)", "Struck steel-bar celesta with damper pedal"),
    "cello": ("bowed", "C2-E5 (36-76)", "Bowed cello with 24-mode wooden corpus"),
    "chimera": ("voice", "singer compass", "Articulatory vocal-tract singer (needs lyrics)"),
    "clarinet": ("wind", "D3-C6 (50-84)", "Beating-reed cylindrical-bore B-flat clarinet"),
    "dobro": ("plucked", "G2-D6 (43-86)", "Square-neck resonator guitar (GBDGBD)"),
    "drums": ("drums", "kit 35-61", "Physical acoustic drum kit (stereo close/overhead)"),
    "electric-bass": ("plucked", "E1-G4 (28-67)", "Electric bass with fret collision and amp"),
    "electric-guitar": ("plucked", "D2-D6 (38-86)", "Electric guitar with valve combo, tremolo, spring"),
    "electric-piano": ("keys", "E1-E7 (28-100)", "Tine electric piano with bark and tremolo"),
    "fiddle": ("bowed", "G3-C7 (55-96)", "Bowed folk fiddle with sympathetic body modes"),
    "flabiol": ("wind", "D5-D7 (74-98)", "Mallorcan duct flute and soprano recorder"),
    "flute": ("wind", "C4-C7 (60-96)", "Jet-driven open-pipe concert flute"),
    "french-horn": ("wind", "F2-F5 (41-77)", "Double French horn (F/B-flat lip-valve bore)"),
    "glockenspiel": ("percussion", "C5-E8 (72-112)", "Hard-mallet struck steel glockenspiel"),
    "guitar": ("plucked", "E2-C6 (40-84)", "Acoustic picked guitar (steel and nylon)"),
    "hand-percussion": ("percussion", "keys 36-67, 73", "Bongos, congas, cowbell, guiro; Cairo/Nubia kit"),
    "handclaps": ("percussion", "key 60", "Group handclaps (cavity resonance + palm slap)"),
    "kisir": ("plucked", "D3-B5 (50-83)", "Nubian skin-headed bowl lyre & Suez simsimiyya"),
    "linn": ("drums", "kit 35-70", "LM-1-style 8-bit companded drum machine"),
    "mandolin": ("plucked", "G3-C7 (55-96)", "Paired-course mandolin with detuned beats"),
    "mizmar": ("wind", "E3-D6 (52-86)", "Sa'idi conical double-reed shawm & dual-pipe arghul"),
    "nay": ("wind", "D3-G6 (50-91)", "Oblique end-blown Egyptian cane nay & folk kawala"),
    "organ": ("keys", "C2-C7 (36-96)", "Tonewheel organ with Leslie / two-reed harmonium"),
    "oud": ("plucked", "C2-G5 (36-79)", "Six-course fretless Egyptian & Istanbul oud"),
    "piano": ("keys", "A0-C8 (21-108)", "Modal grand piano with sympathetic strings"),
    "pipe-organ": ("keys", "C2-C7 (36-96)", "Additive church pipe organ with registrations"),
    "qanun": ("plucked", "G2-G6 (43-91)", "Arabic triple-course plucked zither with mandal tuning"),
    "rababa": ("bowed", "G3-D6 (55-86)", "Egyptian/Nubian skin-resonator spike fiddle"),
    "shaker": ("percussion", "keys 60, 62", "Stochastic particle bead shaker, maraca, cabasa"),
    "skinpipe": ("wind", "A3-B4 (57-71)", "Reed pipe with drum-skin bell and sympathetic courses"),
    "tambori": ("percussion", "keys 36-42", "Physical Mallorcan tabor (center, edge, flam, roll)"),
    "tambourine": ("percussion", "keys 60-63", "Brass-jingle tambourine with hand arrest and head"),
    "tr808": ("drums", "kit 35-75", "Circuit-modeled TR-808 analog drum machine"),
    "tr808-bass": ("drums", "C1-C4 (24-60)", "Pitched gliding 808 sub bass"),
    "tr909": ("drums", "kit 35-51", "Analog + 6-bit virtual-ROM TR-909 drum machine"),
    "trombone": ("wind", "E2-Bb4 (40-70)", "Slide tenor trombone (lip valve + bore)"),
    "trumpet": ("wind", "E3-C6 (52-84)", "Open and muted B-flat trumpet / flugelhorn"),
    "viola": ("bowed", "C3-E6 (48-88)", "Bowed viola with 24-mode wooden corpus"),
    "xeremia": ("wind", "B3-C5 (59-72)", "Mallorcan bagpipe chanter and drone"),
    "ximbomba": ("percussion", "keys 48-49", "Stick-slip friction drum (up/down strokes)"),
}

# Melodic audition specs: model -> (pitches, step_s, dur_s, ramp_pitch, chord).
_MELODIC_AUDITIONS: dict[str, tuple[tuple[int, ...], float, float, int | None, tuple[int, ...] | None]] = {
    "piano": ((48, 55, 60, 64, 67, 72, 76), 0.30, 0.36, 60, (48, 60, 64, 67)),
    "electric-piano": ((48, 55, 59, 62, 66, 69), 0.32, 0.40, 60, (55, 59, 62, 66)),
    "organ": ((48, 55, 60, 64, 67, 72), 0.34, 0.32, 60, (48, 55, 60, 64)),
    "pipe-organ": ((48, 52, 55, 60, 64, 67), 0.38, 0.36, 60, (48, 55, 60, 64)),
    "accordion": ((50, 55, 62, 65, 69, 74, 79), 0.34, 0.36, 62, (50, 62, 65, 69)),
    "glockenspiel": ((72, 76, 79, 84, 88, 91, 96), 0.28, 0.25, 84, None),
    "celesta": ((60, 64, 67, 72, 76, 79, 84), 0.30, 0.34, 72, (60, 67, 72)),
    "banjo": ((50, 55, 59, 62, 67, 71, 74), 0.26, 0.24, 62, None),
    "guitar": ((40, 47, 52, 56, 59, 64, 67), 0.30, 0.34, 59, None),
    "electric-guitar": ((50, 55, 57, 62, 66, 69, 74), 0.30, 0.34, 62, None),
    "mandolin": ((55, 62, 67, 71, 74, 79, 83), 0.26, 0.24, 67, None),
    "dobro": ((43, 50, 55, 59, 62, 67, 71), 0.30, 0.34, 62, None),
    "kisir": ((50, 52, 55, 57, 59, 62, 64), 0.30, 0.34, 57, (50, 55, 59)),
    "oud": ((41, 45, 50, 53, 55, 60, 62), 0.32, 0.34, 55, None),
    "qanun": ((48, 55, 60, 64, 67, 72, 79), 0.28, 0.34, 64, (48, 60, 67)),
    "bass": ((36, 40, 43, 45, 48, 52, 55), 0.34, 0.30, 43, None),
    "electric-bass": ((36, 40, 43, 45, 48, 52, 55), 0.34, 0.30, 43, None),
    "fiddle": ((55, 62, 69, 73, 76, 81), 0.46, 0.42, 69, None),
    "viola": ((48, 55, 62, 65, 69, 74), 0.46, 0.42, 62, None),
    "cello": ((36, 43, 50, 53, 57, 62), 0.48, 0.44, 50, None),
    "rababa": ((55, 59, 62, 65, 69, 74), 0.46, 0.42, 62, None),
    "trumpet": ((55, 60, 64, 67, 72, 76), 0.40, 0.35, 67, None),
    "french-horn": ((48, 55, 60, 64, 67, 72), 0.44, 0.38, 60, None),
    "trombone": ((45, 50, 53, 57, 60, 65), 0.44, 0.38, 53, None),
    "clarinet": ((53, 57, 60, 65, 69, 72, 77), 0.38, 0.33, 65, None),
    "flute": ((62, 67, 71, 74, 79, 83, 86), 0.38, 0.33, 74, None),
    "nay": ((55, 57, 60, 62, 65, 69, 74), 0.42, 0.36, 62, None),
    "mizmar": ((55, 57, 60, 62, 65, 69, 74), 0.42, 0.36, 62, None),
    "flabiol": ((74, 76, 78, 79, 81, 83, 86), 0.32, 0.28, 81, None),
    "skinpipe": ((57, 60, 62, 64, 67, 69), 0.38, 0.33, 64, None),
}
_XEREMIA_PITCHES = {"d": (59, 62, 64, 66, 69, 71), "g": (62, 64, 67, 69, 71, 74)}

_DRUM_MACHINE_PATTERN: tuple[tuple[Any, ...], ...] = (
    (36, 0.05, 0.15, 104), (42, 0.05, 0.10, 78), (42, 0.30, 0.10, 58),
    (38, 0.55, 0.15, 102), (42, 0.55, 0.10, 78), (42, 0.80, 0.10, 64),
    (36, 1.05, 0.15, 108), (42, 1.05, 0.10, 78), (37, 1.30, 0.12, 84),
    (38, 1.55, 0.15, 106), (46, 1.55, 0.24, 82), (42, 1.85, 0.10, 76),
    (36, 2.10, 0.15, 96), (43, 2.35, 0.18, 90), (45, 2.60, 0.18, 94), (38, 2.90, 0.15, 110),
)

# Idiomatic percussion/vocal phrases: (model, preset_override_or_None) -> tuple of Note args.
_PATTERN_AUDITIONS: dict[tuple[str, str | None], tuple[tuple[Any, ...], ...]] = {
    ("tr808-bass", None): (
        (36, 0.05, 0.55, 96), (43, 0.70, 0.45, 88), (41, 1.25, 0.45, 92), (39, 1.80, 0.45, 86), (36, 2.35, 0.85, 112),
    ),
    ("drums", "tucker"): (
        (36, 0.05, 0.15, 76), (41, 0.30, 0.15, 66), (38, 0.55, 0.15, 86), (41, 0.80, 0.15, 72),
        (36, 1.05, 0.15, 92), (36, 1.30, 0.15, 68), (38, 1.55, 0.15, 102), (41, 1.80, 0.15, 84),
        (38, 2.25, 0.15, 42), (38, 2.65, 0.15, 78), (38, 3.05, 0.15, 112),
    ),
    ("drums", None): (
        (36, 0.05, 0.15, 90), (42, 0.05, 0.10, 74), (42, 0.30, 0.10, 56),
        (38, 0.55, 0.15, 96), (42, 0.55, 0.10, 74), (42, 0.80, 0.10, 60),
        (36, 1.05, 0.15, 96), (42, 1.05, 0.10, 74), (36, 1.30, 0.15, 72), (42, 1.30, 0.10, 58),
        (38, 1.55, 0.15, 104), (46, 1.55, 0.25, 78), (42, 1.85, 0.10, 70),
        (43, 2.10, 0.20, 82), (47, 2.35, 0.20, 88), (38, 2.75, 0.15, 36), (38, 3.10, 0.15, 76), (38, 3.45, 0.15, 112),
    ),
    ("tr808", None): _DRUM_MACHINE_PATTERN,
    ("tr909", None): _DRUM_MACHINE_PATTERN,
    ("linn", None): _DRUM_MACHINE_PATTERN,
    ("hand-percussion", "cairo"): (
        (36, 0.05, 0.18, 92), (40, 0.30, 0.20, 88), (37, 0.55, 0.14, 84), (38, 0.80, 0.14, 96),
        (43, 1.05, 0.20, 90), (48, 1.35, 0.18, 94), (49, 1.60, 0.14, 86), (50, 1.78, 0.12, 74),
        (51, 2.00, 0.14, 102), (54, 2.25, 0.24, 84), (55, 2.55, 0.14, 92), (52, 2.80, 0.48, 88),
    ),
    ("hand-percussion", "tar"): (
        (36, 0.05, 0.20, 82), (37, 0.35, 0.14, 86), (38, 0.62, 0.14, 98),
        (36, 0.90, 0.20, 104), (37, 1.20, 0.14, 78), (39, 1.50, 0.60, 90), (36, 2.25, 0.22, 108),
    ),
    ("hand-percussion", "darbuka"): (
        (48, 0.05, 0.18, 86), (49, 0.30, 0.14, 84), (50, 0.48, 0.12, 72), (51, 0.72, 0.14, 102),
        (53, 0.98, 0.14, 90), (48, 1.25, 0.18, 106), (52, 1.55, 0.55, 88), (49, 2.22, 0.16, 98),
    ),
    ("hand-percussion", None): (
        (60, 0.05, 0.16, 76), (61, 0.28, 0.16, 86), (60, 0.50, 0.16, 98), (63, 0.80, 0.20, 82),
        (64, 1.05, 0.20, 94), (67, 1.30, 0.18, 108), (66, 1.60, 0.24, 96), (56, 1.95, 0.18, 84),
        (57, 2.20, 0.18, 96), (73, 2.55, 0.35, 88),
    ),
    ("tambourine", "riqq"): (
        (61, 0.05, 0.16, 92), (63, 0.30, 0.14, 88), (64, 0.48, 0.12, 72), (61, 0.68, 0.16, 98),
        (63, 0.94, 0.14, 92), (65, 1.22, 0.14, 100), (66, 1.52, 0.20, 90), (62, 1.85, 0.65, 86),
    ),
    ("tambourine", None): (
        (60, 0.05, 0.15, 64), (60, 0.30, 0.15, 84), (60, 0.55, 0.15, 102),
        (61, 0.90, 0.20, 96), (63, 1.25, 0.15, 88), (62, 1.60, 0.70, 84),
    ),
    ("shaker", None): (
        (60, 0.05, 0.15, 58), (60, 0.28, 0.15, 72), (60, 0.51, 0.15, 88), (60, 0.74, 0.15, 102), (62, 1.10, 0.80, 84),
    ),
    ("handclaps", None): ((60, 0.05, 0.15, 68), (60, 0.45, 0.15, 88), (60, 0.85, 0.15, 106), (60, 1.25, 0.15, 122)),
    ("tambori", None): (
        (36, 0.05, 0.15, 74), (37, 0.32, 0.15, 82), (38, 0.59, 0.15, 98), (39, 0.92, 0.18, 92),
        (41, 1.26, 0.15, 96), (42, 1.54, 0.15, 84), (40, 1.85, 0.65, 88),
    ),
    ("castanyoles", None): (
        (60, 0.05, 0.15, 74), (61, 0.30, 0.15, 82), (60, 0.55, 0.15, 96), (62, 0.85, 0.60, 86), (64, 1.60, 0.18, 104),
    ),
    ("ximbomba", None): ((48, 0.05, 0.45, 74), (49, 0.55, 0.45, 86), (48, 1.05, 0.45, 98), (49, 1.55, 0.50, 108)),
    ("chimera", None): (
        (55, 0.05, 0.50, 76, "ah"), (57, 0.60, 0.50, 82, "eh"), (60, 1.15, 0.55, 88, "oh"),
        (62, 1.75, 0.50, 84, "oo"), (60, 2.30, 0.65, 80, "ah"),
    ),
}


def _channels_for(model: str) -> str:
    canonical = instrumentation.ALIASES.get(model, model)
    return "stereo" if (canonical in instrumentation.STEREO_INSTRUMENTS or model in instrumentation.STEREO_INSTRUMENTS) else "mono"


def instruments() -> list[dict[str, Any]]:
    """Return live catalog entries for every model registered in `RENDERERS`."""
    entries: list[dict[str, Any]] = []
    for model in sorted(model_dispatch.RENDERERS):
        family, compass, summary = _MODEL_META.get(model, ("other", "-", "Registered physical model"))
        try:
            model_presets = list(presets(model))
        except Exception:
            model_presets = []
        entries.append({
            "model": model, "family": family, "channels": _channels_for(model),
            "compass": compass, "presets": model_presets, "summary": summary,
        })
    return entries


def format_instruments(entries: list[dict[str, Any]]) -> str:
    """Format catalog entries as a readable aligned table."""
    if not entries:
        return "Soundbench instruments (0 models)"
    cols = [("model", "model"), ("family", "family"), ("channels", "ch"), ("compass", "compass")]
    widths = {k: max(len(hdr), max(len(e[k]) for e in entries)) for k, hdr in cols}
    header = "  ".join(f"{hdr:<{widths[k]}}" for k, hdr in cols) + "  presets"
    lines = [f"Soundbench instruments ({len(entries)} models):", header, "-" * len(header)]
    for e in entries:
        row = "  ".join(f"{e[k]:<{widths[k]}}" for k, _ in cols)
        lines.append(f"{row}  {', '.join(e['presets']) if e['presets'] else '(none)'}")
    return "\n".join(lines)


def _arpeggio_and_ramp(
    pitches: tuple[int, ...], *, step_s: float = 0.34, dur_s: float = 0.30,
    ramp_pitch: int | None = None, chord: tuple[int, ...] | None = None,
) -> list[Note]:
    """Low-mid-high musical phrase followed by a pp->mf->ff velocity ramp and optional chord."""
    notes, t, span = [], 0.05, max(1, len(pitches) - 1)
    for idx, p in enumerate(pitches):
        notes.append(Note(p, round(t, 4), dur_s, round(54 + 48 * (idx / span))))
        t += step_s
    rp = pitches[len(pitches) // 2] if ramp_pitch is None else ramp_pitch
    t += 0.15
    for vel in (44, 78, 110):
        notes.append(Note(rp, round(t, 4), max(dur_s, 0.36), vel))
        t += max(step_s, 0.44)
    if chord:
        notes.extend(Note(p, round(t + 0.10, 4), 0.75, 80) for p in chord)
    return notes


def audition_notes(model: str, *, preset: str | None = None) -> list[Note]:
    """Build a short (~3-5 s) diagnostic musical phrase tailored to `model`'s compass and idiom."""
    if model not in model_dispatch.RENDERERS:
        raise ValueError(f"unknown model {model!r}; choose from {', '.join(sorted(model_dispatch.RENDERERS))}")
    if model == "xeremia":
        pitches = _XEREMIA_PITCHES.get(preset or "", (60, 62, 64, 65, 67, 69, 72))
        return _arpeggio_and_ramp(pitches, step_s=0.34, dur_s=0.30)
    if model in _MELODIC_AUDITIONS:
        pitches, step_s, dur_s, ramp_p, chord = _MELODIC_AUDITIONS[model]
        return _arpeggio_and_ramp(pitches, step_s=step_s, dur_s=dur_s, ramp_pitch=ramp_p, chord=chord)
    pattern = _PATTERN_AUDITIONS.get((model, preset)) or _PATTERN_AUDITIONS.get((model, None))
    if pattern is not None:
        return [Note(*row) for row in pattern]
    return _arpeggio_and_ramp((55, 60, 64, 67, 72), step_s=0.34, dur_s=0.32, ramp_pitch=64)


def audition(
    model: str, *, preset: str | None = None, settings: dict[str, Any] | None = None,
    out: str | Path | None = None, sheet: str | Path | None = None, json_out: str | Path | None = None,
    title: str | None = None, weighted: bool = True,
) -> tuple[Any, int, QAReport]:
    """Render an instrument's diagnostic audition phrase, optionally saving WAV, PNG sheet, and QA JSON."""
    audio, sr = render(model, audition_notes(model, preset=preset), preset=preset, settings=settings)
    if out is not None:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_path, audio, sr, subtype="FLOAT")
    label = title or (f"{model} ({preset})" if preset else f"{model} (default)")
    rep = report(audio, sample_rate=sr, title=label, sheet=sheet, json_out=json_out, weighted=weighted)
    return audio, sr, rep


# ---------------------------------------------------------------------------
# CLI entry points
# ---------------------------------------------------------------------------


def main_instruments(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="soundbench instruments", description="List registered instruments, presets, channels, and compass.")
    p.add_argument("--json", action="store_true", help="Print catalog as JSON")
    entries = instruments()
    print(json.dumps(entries, indent=2) if p.parse_args(argv).json else format_instruments(entries))
    return 0


def main_audition(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="soundbench audition", description="Render a built-in diagnostic phrase with QA report and optional PNG sheet.")
    p.add_argument("instrument", choices=sorted(model_dispatch.RENDERERS))
    p.add_argument("--preset", help="A bundled preset's name, or a path to your own preset file")
    p.add_argument("--settings", type=Path, help="Instrument/articulation TOML settings")
    p.add_argument("--out", type=Path, help="Output WAV path (default: build/<instrument>[.<preset>].wav)")
    p.add_argument("--sheet", type=Path, help="Write 1440x900 visual diagnostic PNG sheet")
    p.add_argument("--json", dest="json_out", nargs="?", const="-", metavar="PATH", help="Write JSON to PATH (or stdout when omitted)")
    p.add_argument("--title", help="Custom header title for the report and PNG sheet")
    p.add_argument("--unweighted", action="store_true", help="Plot unweighted spectrogram instead of A-weighted")
    args = p.parse_args(argv)
    settings = tomllib.loads(args.settings.read_text()) if args.settings else None
    out_wav = args.out if args.out is not None else Path("build") / f"{args.instrument}{'.' + Path(args.preset).stem if args.preset else ''}.wav"
    audio, sr, rep = audition(
        args.instrument, preset=args.preset, settings=settings, out=out_wav, sheet=args.sheet,
        json_out=None if args.json_out in (None, "-") else Path(args.json_out), title=args.title, weighted=not args.unweighted,
    )
    if args.json_out == "-":
        print(rep.to_json())
    else:
        print(f"{out_wav}: {len(audio) / sr:.2f} s, {sr} Hz, {audio.shape[1]} channel(s)\n{rep.to_table()}")
    return 0
