"""Arabic maqam and Nubian pentatonic tuning tables and MIDI pitch-wheel helpers.

Defaults follow 24-TET quarter-tone offsets (50-cent steps) with optional
traditional Egyptian/Levantine nuances (`nuance="traditional"`), explicit
`tuning_cents` overrides, and additive composition with standard MIDI
pitch-wheel curves (`bend_range=2.0` semitones = +/-200 cents for +/-8192,
matching LilyPond `\\include "arabic.ly"`).
"""
from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np

DEFAULT_BEND_RANGE = 2.0
TUNING_OPTION_KEYS = frozenset({"maqam", "tonic", "tuning_cents", "bend_range", "nuance"})

_NOTE_PC = {
    "c": 0, "b#": 0,
    "c#": 1, "db": 1,
    "d": 2,
    "d#": 3, "eb": 3,
    "e": 4, "fb": 4,
    "f": 5, "e#": 5,
    "f#": 6, "gb": 6,
    "g": 7,
    "g#": 8, "ab": 8,
    "a": 9,
    "a#": 10, "bb": 10,
    "b": 11, "cb": 11,
}
_PC_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_NOTE_OCTAVE_RE = re.compile(r"^([a-g])([#b]?)(-?\d+)$")


@dataclass(frozen=True)
class MaqamSpec:
    """Scale degrees and cent offsets relative to the tonic pitch class."""
    name: str
    default_tonic: int
    degrees: tuple[int, ...]
    offsets_24tet: Mapping[int, float]
    offsets_traditional: Mapping[int, float]
    description: str


MAQAMAT: dict[str, MaqamSpec] = {
    "equal": MaqamSpec(
        "equal", 0, tuple(range(12)),
        {}, {},
        "12-TET equal temperament (all pitch classes 0 cents)",
    ),
    "bayati": MaqamSpec(
        "bayati", 2, (0, 2, 3, 5, 7, 8, 10),
        {2: -50.0}, {2: -60.0},
        "Jins Bayati on 1 (neutral 2nd) + Jins Nahawand on 4 (canonical tonic D)",
    ),
    "rast": MaqamSpec(
        "rast", 0, (0, 2, 4, 5, 7, 9, 11),
        {4: -50.0, 11: -50.0}, {4: -45.0, 11: -45.0},
        "Jins Rast on 1 (neutral 3rd) + Jins Rast on 5 (neutral 7th; descending b7 stays 0c)",
    ),
    "hijaz": MaqamSpec(
        "hijaz", 2, (0, 1, 4, 5, 7, 8, 10),
        {9: -50.0}, {1: 15.0, 4: -15.0, 9: -45.0},
        "Jins Hijaz on 1 + Nahawand/Rast on 4 (B maps to B-half-flat; traditional narrows aug-2nd)",
    ),
    "saba": MaqamSpec(
        "saba", 2, (0, 2, 3, 4, 7, 8, 10, 11),
        {2: -50.0}, {2: -60.0, 4: -15.0},
        "Jins Saba on 1 (neutral 2nd, diminished 4th) + Jins Hijaz on 3 (canonical tonic D)",
    ),
    "sikah": MaqamSpec(
        "sikah", 4, (0, 1, 3, 5, 7, 8, 10),
        {0: -50.0, 7: -50.0}, {0: -45.0, 7: -45.0},
        "Tonic and 5th lowered a quarter tone (canonical E-half-flat, matching Rast on C)",
    ),
    "huzam": MaqamSpec(
        "huzam", 4, (0, 1, 3, 4, 7, 8, 10),
        {0: -50.0}, {0: -45.0, 4: 15.0, 7: -15.0},
        "Jins Sikah on half-flat tonic + Jins Hijaz on 3 (canonical tonic E -> E-half-flat)",
    ),
    "nahawand": MaqamSpec(
        "nahawand", 0, (0, 2, 3, 5, 7, 8, 11),
        {}, {8: 12.0, 11: -12.0},
        "Jins Nahawand on 1 + Jins Hijaz/Kurd on 5 (canonical tonic C)",
    ),
    "kurd": MaqamSpec(
        "kurd", 2, (0, 1, 3, 5, 7, 8, 10),
        {}, {1: -10.0},
        "Jins Kurd on 1 + Jins Nahawand on 4 (Phrygian-like; canonical tonic D)",
    ),
    "ajam": MaqamSpec(
        "ajam", 0, (0, 2, 4, 5, 7, 9, 11),
        {}, {4: -8.0, 9: -8.0},
        "Jins Ajam on 1 + Jins Ajam on 5 (major-like; canonical tonic C)",
    ),
    "nikriz": MaqamSpec(
        "nikriz", 0, (0, 2, 3, 6, 7, 9, 10),
        {}, {3: 15.0, 6: -15.0},
        "Jins Nikriz on 1 (augmented 2nd between 3 and #4) + Jins Nahawand on 5",
    ),
    "hijaz-kar": MaqamSpec(
        "hijaz-kar", 0, (0, 1, 4, 5, 7, 8, 11),
        {}, {1: 15.0, 4: -15.0, 8: 15.0, 11: -15.0},
        "Double Hijaz: Jins Hijaz on 1 + Jins Hijaz on 5 (canonical tonic C)",
    ),
    "shawq-afza": MaqamSpec(
        "shawq-afza", 0, (0, 2, 4, 5, 7, 8, 11),
        {}, {4: -8.0, 8: 15.0, 11: -15.0},
        "Jins Ajam on 1 + Jins Hijaz on 5 (canonical tonic C)",
    ),
    "nubian-pentatonic": MaqamSpec(
        "nubian-pentatonic", 0, (0, 2, 4, 7, 9),
        {}, {2: 4.0, 4: -12.0, 7: 2.0, 9: -10.0},
        "Nubian anhemitonic major/kumba pentatonic (1, 2, 3, 5, 6)",
    ),
    "nubian-minor": MaqamSpec(
        "nubian-minor", 0, (0, 3, 5, 7, 10),
        {}, {3: 12.0, 5: -2.0, 7: 2.0, 10: 12.0},
        "Nubian anhemitonic minor pentatonic (1, b3, 4, 5, b7)",
    ),
}

_MAQAM_ALIASES = {
    "12tet": "equal",
    "12-tet": "equal",
    "none": "equal",
    "standard": "equal",
    "bayat": "bayati",
    "segah": "sikah",
    "hijazkar": "hijaz-kar",
    "shawqafza": "shawq-afza",
    "kumba": "nubian-pentatonic",
    "nubian": "nubian-pentatonic",
    "nubian-major": "nubian-pentatonic",
}


def list_maqamat() -> tuple[str, ...]:
    """Return canonical names of all built-in maqamat and Nubian pentatonic scales."""
    return tuple(MAQAMAT)


def _normalize_maqam(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"maqam must be a non-empty string, got {name!r}")
    key = re.sub(r"[\s_]+", "-", name.strip().lower())
    key = _MAQAM_ALIASES.get(key, key)
    if key not in MAQAMAT:
        raise ValueError(f"unknown maqam {name!r}; choose from {', '.join(MAQAMAT)}")
    return key


def maqam_info(name: str) -> dict[str, Any]:
    """Return metadata and cent-offset tables for a named maqam."""
    spec = MAQAMAT[_normalize_maqam(name)]
    return {
        "name": spec.name,
        "default_tonic": _PC_NAMES[spec.default_tonic],
        "default_tonic_pc": spec.default_tonic,
        "degrees": spec.degrees,
        "offsets_24tet": dict(spec.offsets_24tet),
        "offsets_traditional": dict(spec.offsets_traditional),
        "description": spec.description,
    }


def _clean_note_str(text: str) -> str:
    return text.strip().lower().replace("♯", "#").replace("♭", "b")


def parse_tonic(tonic: str | int) -> int:
    """Parse a tonic note name ('D', 'Eb', 'F#') or MIDI pitch class 0..11."""
    if isinstance(tonic, bool):
        raise ValueError("tonic must be a note name or integer pitch class 0..11")
    if isinstance(tonic, (int, np.integer)):
        pc = int(tonic)
        if not 0 <= pc <= 11:
            raise ValueError(f"tonic pitch class must be 0..11, got {pc}")
        return pc
    if isinstance(tonic, str):
        cleaned = _clean_note_str(tonic)
        if cleaned in _NOTE_PC:
            return _NOTE_PC[cleaned]
        if re.fullmatch(r"\d+", cleaned):
            pc = int(cleaned)
            if 0 <= pc <= 11:
                return pc
    raise ValueError(f"invalid tonic {tonic!r}; expected note name (e.g. 'D', 'Eb') or pitch class 0..11")


def _parse_tuning_key(key: Any) -> tuple[str, int]:
    """Parse a tuning_cents dict key into ('pc', 0..11) or ('note', 0..127)."""
    if isinstance(key, bool):
        raise ValueError(f"invalid tuning_cents key {key!r}")
    if isinstance(key, (int, np.integer)):
        n = int(key)
        if 0 <= n <= 11:
            return "pc", n
        if 12 <= n <= 127:
            return "note", n
        raise ValueError(f"tuning_cents integer key must be 0..127, got {n}")
    if isinstance(key, str):
        cleaned = _clean_note_str(key)
        if cleaned in _NOTE_PC:
            return "pc", _NOTE_PC[cleaned]
        if re.fullmatch(r"\d+", cleaned):
            n = int(cleaned)
            if 0 <= n <= 11:
                return "pc", n
            if 12 <= n <= 127:
                return "note", n
            raise ValueError(f"tuning_cents integer key must be 0..127, got {n}")
        match = _NOTE_OCTAVE_RE.match(cleaned)
        if match:
            letter, acc, oct_s = match.groups()
            midi = (int(oct_s) + 1) * 12 + _NOTE_PC[letter + acc]
            if 0 <= midi <= 127:
                return "note", midi
    raise ValueError(f"invalid tuning_cents key {key!r}; expected pitch class 0..11, MIDI note 12..127, or note name")


def _check_cents(value: Any, label: str = "cents") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    cents = float(value)
    if not math.isfinite(cents) or abs(cents) > 1200.0:
        raise ValueError(f"{label} must be finite and within +/-1200 cents, got {cents}")
    return cents


@dataclass(frozen=True)
class MaqamTuning:
    """Immutable tuning specification for pitch-class/note cent offsets and wheel range."""
    maqam: str = "equal"
    tonic: int = 0
    nuance: str = "24tet"
    pc_cents: tuple[float, ...] = (0.0,) * 12
    note_cents: tuple[tuple[int, float], ...] = ()
    bend_range: float = DEFAULT_BEND_RANGE

    @property
    def bend_range_cents(self) -> float:
        return self.bend_range * 100.0

    @property
    def is_equal(self) -> bool:
        return all(c == 0.0 for c in self.pc_cents) and not self.note_cents

    def note_override(self, midi_note: int) -> float | None:
        for note, cents in self.note_cents:
            if note == midi_note:
                return cents
        return None


EQUAL_TUNING = MaqamTuning()


def parse_tuning(options: Mapping[str, Any] | MaqamTuning | None = None) -> MaqamTuning:
    """Build a MaqamTuning from a model options mapping (or None for 12-TET +/-200c)."""
    if options is None:
        return EQUAL_TUNING
    if isinstance(options, MaqamTuning):
        return options
    if not isinstance(options, Mapping):
        raise ValueError(f"tuning options must be a mapping, got {type(options).__name__}")

    raw_maqam = options.get("maqam")
    maqam_name = "equal" if raw_maqam is None else _normalize_maqam(raw_maqam)
    spec = MAQAMAT[maqam_name]

    raw_tonic = options.get("tonic")
    tonic = spec.default_tonic if raw_tonic is None else parse_tonic(raw_tonic)

    raw_nuance = options.get("nuance", "24tet")
    if not isinstance(raw_nuance, str) or raw_nuance.strip().lower() not in ("24tet", "traditional"):
        raise ValueError(f"nuance must be '24tet' or 'traditional', got {raw_nuance!r}")
    nuance = raw_nuance.strip().lower()

    raw_bend = options.get("bend_range", DEFAULT_BEND_RANGE)
    if isinstance(raw_bend, bool) or not isinstance(raw_bend, (int, float, np.number)):
        raise ValueError(f"bend_range must be a finite number in (0, 24], got {raw_bend!r}")
    bend_range = float(raw_bend)
    if not math.isfinite(bend_range) or not 0.0 < bend_range <= 24.0:
        raise ValueError(f"bend_range must be in (0, 24] semitones, got {bend_range}")

    pc_cents = [0.0] * 12
    base_offsets = spec.offsets_traditional if nuance == "traditional" else spec.offsets_24tet
    for degree, cents in base_offsets.items():
        pc_cents[(tonic + degree) % 12] = float(cents)

    note_overrides: dict[int, float] = {}
    raw_overrides = options.get("tuning_cents")
    if raw_overrides is not None:
        if isinstance(raw_overrides, Mapping):
            for key, val in raw_overrides.items():
                kind, idx = _parse_tuning_key(key)
                cents = _check_cents(val, f"tuning_cents[{key!r}]")
                if kind == "pc":
                    pc_cents[idx] = cents
                else:
                    note_overrides[idx] = cents
        elif isinstance(raw_overrides, (list, tuple, np.ndarray)) and not isinstance(raw_overrides, (str, bytes)):
            seq = list(raw_overrides)
            if len(seq) != 12:
                raise ValueError(f"tuning_cents list must have exactly 12 entries (C..B), got {len(seq)}")
            for pc, val in enumerate(seq):
                pc_cents[pc] = _check_cents(val, f"tuning_cents[{pc}]")
        else:
            raise ValueError("tuning_cents must be a dict of pitch-class/note -> cents or a 12-element list")

    return MaqamTuning(
        maqam=maqam_name,
        tonic=tonic,
        nuance=nuance,
        pc_cents=tuple(pc_cents),
        note_cents=tuple(sorted(note_overrides.items())),
        bend_range=bend_range,
    )


def pitchwheel_semitones(
    wheel: int | float | np.ndarray,
    bend_range: float = DEFAULT_BEND_RANGE,
) -> float | np.ndarray:
    """Convert MIDI pitchwheel (-8192..8191) to semitones at `bend_range` (default +/-2 st)."""
    if isinstance(wheel, np.ndarray):
        return wheel.astype(np.float64) / 8192.0 * float(bend_range)
    return float(wheel) / 8192.0 * float(bend_range)


def pitchwheel_cents(
    wheel: int | float | np.ndarray,
    range_cents: float = DEFAULT_BEND_RANGE * 100.0,
) -> float | np.ndarray:
    """Convert MIDI pitchwheel (-8192..8191) to cents (default +/-200c; -2048 -> -50c)."""
    if isinstance(wheel, np.ndarray):
        return wheel.astype(np.float64) / 8192.0 * float(range_cents)
    return float(wheel) / 8192.0 * float(range_cents)


def note_offset_cents(midi_note: int | float, tuning: MaqamTuning | None = None) -> float:
    """Return the tuning offset in cents for `midi_note` under `tuning`."""
    if tuning is None or tuning.is_equal:
        return 0.0
    key = int(round(float(midi_note)))
    override = tuning.note_override(key)
    if override is not None:
        return override
    return tuning.pc_cents[key % 12]


def note_pitch(
    midi_note: int | float,
    tuning: MaqamTuning | None = None,
    *,
    bend_semitones: float = 0.0,
    pitchwheel: int | float | None = None,
) -> float:
    """Return sounding float MIDI pitch after maqam tuning and optional pitchwheel/bend."""
    resolved = EQUAL_TUNING if tuning is None else tuning
    pitch = float(midi_note) + note_offset_cents(midi_note, resolved) / 100.0
    if bend_semitones:
        pitch += float(bend_semitones)
    if pitchwheel is not None:
        pitch += float(pitchwheel_semitones(pitchwheel, resolved.bend_range))
    return pitch


def note_hz(
    midi_note: int | float,
    tuning: MaqamTuning | None = None,
    *,
    bend_semitones: float = 0.0,
    pitchwheel: int | float | None = None,
    a4_hz: float = 440.0,
) -> float:
    """Return sounding frequency in Hz for `midi_note` under `tuning`."""
    pitch = note_pitch(midi_note, tuning, bend_semitones=bend_semitones, pitchwheel=pitchwheel)
    return float(a4_hz) * (2.0 ** ((pitch - 69.0) / 12.0))


def apply_maqam_to_pitch(
    pitch: int | float | Sequence[int | float] | np.ndarray,
    tuning: MaqamTuning | None = None,
    *,
    bend_semitones: float | Sequence[float] | np.ndarray = 0.0,
    pitchwheel: int | float | Sequence[int | float] | np.ndarray | None = None,
) -> float | np.ndarray:
    """Apply maqam tuning and optional bend/pitchwheel to a scalar or array of MIDI pitches."""
    resolved = EQUAL_TUNING if tuning is None else tuning
    p_is_scalar = isinstance(pitch, (int, float, np.number))
    b_is_scalar = isinstance(bend_semitones, (int, float, np.number))
    w_is_scalar = pitchwheel is None or isinstance(pitchwheel, (int, float, np.number))
    if p_is_scalar and b_is_scalar and w_is_scalar:
        return note_pitch(
            float(pitch),
            resolved,
            bend_semitones=float(bend_semitones),
            pitchwheel=None if pitchwheel is None else float(pitchwheel),
        )
    if p_is_scalar:
        out = np.asarray(note_pitch(float(pitch), resolved), dtype=np.float64)
    else:
        arr = np.asarray(pitch, dtype=np.float64)
        if resolved.is_equal:
            out = arr.copy()
        else:
            keys = np.rint(arr).astype(np.int64)
            pc_table = np.asarray(resolved.pc_cents, dtype=np.float64)
            offsets = pc_table[keys % 12]
            for note_key, cents in resolved.note_cents:
                offsets = np.where(keys == note_key, cents, offsets)
            out = arr + offsets / 100.0
    if not b_is_scalar or float(bend_semitones) != 0.0:
        out = out + np.asarray(bend_semitones, dtype=np.float64)
    if pitchwheel is not None:
        w_arr = np.asarray(pitchwheel, dtype=np.float64)
        out = out + w_arr / 8192.0 * resolved.bend_range
    return np.asarray(out, dtype=np.float64)


def read_pitchwheels(
    track: Sequence[Any],
    tempo: Any,
    range_cents: float = DEFAULT_BEND_RANGE * 100.0,
) -> dict[int, list[tuple[float, float]]]:
    """Read per-channel MIDI pitchwheel events on `track` as `{channel: [(time_s, cents), ...]}`."""
    if not math.isfinite(range_cents) or range_cents <= 0.0:
        raise ValueError(f"range_cents must be finite and positive, got {range_cents}")
    bends: dict[int, list[tuple[float, float]]] = {}
    tick = 0
    for msg in track:
        tick += msg.time
        if msg.type == "pitchwheel":
            t = float(tempo.seconds_at(tick))
            cents = float(msg.pitch) / 8192.0 * float(range_cents)
            bends.setdefault(msg.channel, []).append((t, cents))
    return bends


def bend_cents_at(
    channel_bends: Sequence[tuple[float, float]],
    time_s: float,
    *,
    eps: float = 1e-9,
) -> float:
    """Return persistent channel pitchwheel value in cents active at `time_s`."""
    if not channel_bends:
        return 0.0
    times = [t for t, _ in channel_bends]
    idx = bisect.bisect_right(times, float(time_s) + eps) - 1
    return float(channel_bends[idx][1]) if idx >= 0 else 0.0


def pitch_curve_for_note(
    midi_note: int | float,
    start_s: float,
    end_s: float,
    channel_bends: Sequence[tuple[float, float]] = (),
    tuning: MaqamTuning | None = None,
    *,
    eps: float = 1e-9,
) -> list[tuple[float, float]]:
    """Build persistent sounding pitch curve `[(dt_s, midi_pitch), ...]` for one note.

    Carries forward any channel pitchwheel event at or before `start_s`, includes
    mid-note bends strictly inside `(start_s, end_s)`, and ignores resets landing
    at `end_s` so the note's release tail stays on pitch.
    """
    base = note_pitch(midi_note, tuning)
    init_cents = bend_cents_at(channel_bends, start_s, eps=eps)
    curve: list[tuple[float, float]] = [(0.0, base + init_cents / 100.0)]
    for t, cents in channel_bends:
        if start_s + eps < t < end_s - eps:
            dt = float(t - start_s)
            pitch = base + float(cents) / 100.0
            if abs(dt - curve[-1][0]) <= eps:
                curve[-1] = (dt, pitch)
            else:
                curve.append((dt, pitch))
    return curve


def sample_pitch_curve(
    curve: Sequence[tuple[float, float]],
    times_s: np.ndarray,
    *,
    smooth_ms: float = 0.0,
) -> np.ndarray:
    """Evaluate `[(dt_s, pitch), ...]` on relative `times_s` with optional step smoothing."""
    t = np.asarray(times_s, dtype=np.float64)
    if not curve:
        raise ValueError("pitch curve must contain at least one point")
    out = np.full(t.shape, float(curve[0][1]), dtype=np.float64)
    if len(curve) == 1:
        return out
    ramp_s = max(0.0, float(smooth_ms) * 1e-3)
    prev_p = float(curve[0][1])
    for idx in range(1, len(curve)):
        at, target = float(curve[idx][0]), float(curve[idx][1])
        next_at = float(curve[idx + 1][0]) if idx + 1 < len(curve) else math.inf
        span = min(ramp_s, max(0.0, next_at - at))
        if span <= 0.0:
            out = np.where(t >= at, target, out)
        else:
            u = np.clip((t - at) / span, 0.0, 1.0)
            out = np.where(t >= at, prev_p + (target - prev_p) * u, out)
        prev_p = target
    return out
