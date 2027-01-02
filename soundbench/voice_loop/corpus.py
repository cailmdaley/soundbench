"""Fetch, verify, and index openly-licensed (CC BY 4.0 / CC0) singing voice corpora.

Strict speaker-disjoint splits:
- VocalSet (CC BY 4.0, Zenodo 1193957):
    heldout: male11, female4  (NEVER used for fitting, hyperparameter tuning, or stopping)
    val:     male9, female8
    train:   male1..male8, male10, female1..female3, female5..female7, female9
- vocadito (CC BY 4.0, Zenodo 5557945):
    Solo monophonic singing across multiple singers and languages with human f0, note, and lyric
    annotations. Split strictly by singer (or track group if unlabelled; see manifest).

Note on rejected candidate:
- Choral Singing Dataset (Zenodo 2649950) was checked via the Zenodo API and carries license
  `cc-by-nc-4.0` (Non-Commercial), so it is excluded under the strict CC BY 4.0 / CC0 policy.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import re
import time
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import soundfile as sf

# ---------------------------------------------------------------------------
# Verified corpus registry (strictly CC BY 4.0 or CC0)
# ---------------------------------------------------------------------------

CORPORA_REGISTRY = {
    "vocalset": {
        "name": "VocalSet: A Singing Voice Dataset",
        "zenodo_id": 1193957,
        "doi": "10.5281/zenodo.1193957",
        "license": "CC BY 4.0",
        "license_id": "cc-by-4.0",
        "url": "https://zenodo.org/records/1193957/files/VocalSet.zip?download=1",
        "filename": "VocalSet.zip",
        "md5": "c44f60d34b8724b9a6f6d15e0a3158a9",
        "expected_bytes": 2077087366,
    },
    "vocadito": {
        "name": "vocadito: A dataset of solo vocals with f0, note, and lyric annotations",
        "zenodo_id": 5557945,
        "doi": "10.5281/zenodo.5557945",
        "license": "CC BY 4.0",
        "license_id": "cc-by-4.0",
        "url": "https://zenodo.org/records/5557945/files/vocadito.zip?download=1",
        "filename": "vocadito.zip",
        "md5": "0f304a0088dbab4eb9657f7e400786d8",
        "expected_bytes": 58491239,
    },
}

REJECTED_CORPORA = [
    {
        "name": "Choral Singing Dataset",
        "zenodo_id": 2649950,
        "url": "https://zenodo.org/records/2649950",
        "observed_license_id": "cc-by-nc-4.0",
        "reason": "Non-Commercial (NC) license violates strict CC BY 4.0 / CC0 requirement",
    },
]

# ---------------------------------------------------------------------------
# Strict, non-negotiable VocalSet singer split
# ---------------------------------------------------------------------------

VOCALSET_HELDOUT_SINGERS = frozenset({"male11", "female4"})
VOCALSET_VAL_SINGERS = frozenset({"male9", "female8"})
VOCALSET_TRAIN_SINGERS = frozenset(
    {f"male{i}" for i in (1, 2, 3, 4, 5, 6, 7, 8, 10)}
    | {f"female{i}" for i in (1, 2, 3, 5, 6, 7, 9)}
)
VOCALSET_ALL_SINGERS = VOCALSET_HELDOUT_SINGERS | VOCALSET_VAL_SINGERS | VOCALSET_TRAIN_SINGERS

assert len(VOCALSET_ALL_SINGERS) == 20
assert not (VOCALSET_HELDOUT_SINGERS & VOCALSET_VAL_SINGERS)
assert not (VOCALSET_HELDOUT_SINGERS & VOCALSET_TRAIN_SINGERS)
assert not (VOCALSET_VAL_SINGERS & VOCALSET_TRAIN_SINGERS)

ROW_LYRIC = (
    "Row, row, row your boat, gently down the stream, "
    "merrily, merrily, merrily, merrily, life is but a dream"
)

SINGER_SHORT_TO_FULL = {
    **{f"m{i}": f"male{i}" for i in range(1, 12)},
    **{f"f{i}": f"female{i}" for i in range(1, 10)},
}
SINGER_FULL_TO_SHORT = {v: k for k, v in SINGER_SHORT_TO_FULL.items()}

VOWELS = ("a", "e", "i", "o", "u")


@dataclass
class CorpusItem:
    item_id: str
    corpus: str
    split: str  # "train" | "val" | "heldout"
    singer: str
    voice_class: str  # "male" | "female" | "unknown"
    category: str  # e.g. "long_tones", "excerpts", "arpeggios", "scales", "solo_excerpt"
    technique: str  # e.g. "straight", "vibrato", "breathy", "forte", "pp", "belt", "messa", "row", ...
    vowel: str | None  # "a"|"e"|"i"|"o"|"u"|None
    path: str
    rel_path: str
    sr: int
    duration_s: float
    language: str = "en"
    lyrics: str | None = None
    average_pitch_midi: float | None = None
    f0_annotation_path: str | None = None
    note_annotation_path: str | None = None
    license: str = "CC BY 4.0"


def vocalset_singer_split(singer: str) -> str:
    """Return strict split ('heldout', 'val', or 'train') for a VocalSet singer."""
    s = SINGER_SHORT_TO_FULL.get(singer.lower(), singer.lower())
    if s in VOCALSET_HELDOUT_SINGERS:
        return "heldout"
    if s in VOCALSET_VAL_SINGERS:
        return "val"
    if s in VOCALSET_TRAIN_SINGERS:
        return "train"
    raise ValueError(f"Unknown VocalSet singer: {singer!r}")


# ---------------------------------------------------------------------------
# Fast multi-stream HTTP range downloader with MD5 verification
# ---------------------------------------------------------------------------

def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _probe_url(url: str) -> tuple[int, bool]:
    req = urllib.request.Request(
        url, headers={"Range": "bytes=0-0", "User-Agent": "soundbench-voice-loop/1.0"}
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        cr = r.headers.get("Content-Range", "")
        m = re.search(r"/(\d+)$", cr)
        if m:
            return int(m.group(1)), True
        cl = r.headers.get("Content-Length")
        return (int(cl) if cl else 0), False


def download_parallel(
    url: str,
    dest: Path,
    *,
    expected_md5: str | None = None,
    n_workers: int = 16,
    verbose: bool = True,
) -> Path:
    """Download a file using parallel HTTP byte-range slices and verify MD5."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_md5 and md5_file(dest) == expected_md5:
        if verbose:
            print(f"[skip] {dest.name} already verified (md5={expected_md5})", flush=True)
        return dest

    total, supports_range = _probe_url(url)
    if verbose:
        print(
            f"Downloading {dest.name}: {total / 1e6:.1f} MB "
            f"(range={supports_range}, workers={n_workers})",
            flush=True,
        )
    tmp = dest.with_suffix(dest.suffix + ".part")
    t0 = time.time()

    if total > 0 and supports_range and n_workers > 1:
        with open(tmp, "wb") as f:
            f.truncate(total)
        slice_size = (total + n_workers - 1) // n_workers
        ranges = [(i, min(i + slice_size - 1, total - 1)) for i in range(0, total, slice_size)]
        bytes_done = [0]
        last_report = [0.0]

        def fetch_slice(idx_rng: tuple[int, tuple[int, int]]) -> None:
            idx, (a, b) = idx_rng
            pos = a
            for attempt in range(8):
                try:
                    rq = urllib.request.Request(
                        url,
                        headers={
                            "Range": f"bytes={pos}-{b}",
                            "User-Agent": "soundbench-voice-loop/1.0",
                        },
                    )
                    with urllib.request.urlopen(rq, timeout=90) as resp:
                        with open(tmp, "r+b") as f:
                            f.seek(pos)
                            while pos <= b:
                                chunk = resp.read(256 * 1024)
                                if not chunk:
                                    break
                                f.write(chunk)
                                n = len(chunk)
                                pos += n
                                bytes_done[0] += n
                                now = time.time()
                                if verbose and now - last_report[0] >= 5.0:
                                    last_report[0] = now
                                    dt = max(now - t0, 1e-3)
                                    print(
                                        f"  {dest.name}: {bytes_done[0] / 1e6:.1f}/{total / 1e6:.1f} MB "
                                        f"({bytes_done[0] / 1e6 / dt:.2f} MB/s)",
                                        flush=True,
                                    )
                    if pos > b:
                        return
                    raise IOError(f"slice {idx} ended early at {pos}/{b}")
                except Exception as exc:
                    if verbose:
                        print(f"  [retry {attempt + 1}] slice {idx} pos={pos}: {exc}", flush=True)
                    if attempt == 7:
                        raise
                    time.sleep(2 * (attempt + 1))

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as ex:
            list(ex.map(fetch_slice, enumerate(ranges)))
    else:
        urllib.request.urlretrieve(url, tmp)

    dt = max(time.time() - t0, 1e-3)
    got_md5 = md5_file(tmp)
    if verbose:
        print(
            f"Finished {dest.name} in {dt:.1f}s ({total / 1e6 / dt:.2f} MB/s), md5={got_md5}",
            flush=True,
        )
    if expected_md5 and got_md5 != expected_md5:
        raise RuntimeError(f"MD5 mismatch for {dest}: got {got_md5}, expected {expected_md5}")
    tmp.replace(dest)
    return dest


def fetch_and_unpack_all(data_dir: Path, *, corpora: Iterable[str] = ("vocadito", "vocalset")) -> dict[str, Path]:
    """Download, verify MD5, and unpack requested openly-licensed corpora into data_dir."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    roots: dict[str, Path] = {}
    for key in corpora:
        meta = CORPORA_REGISTRY[key]
        zip_path = data_dir / meta["filename"]
        n_workers = 16 if meta["expected_bytes"] > 500_000_000 else 8
        download_parallel(meta["url"], zip_path, expected_md5=meta["md5"], n_workers=n_workers)
        out_dir = data_dir / key
        marker = out_dir / ".unpacked_ok"
        if not marker.exists():
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"Unpacking {zip_path.name} -> {out_dir} ...", flush=True)
            with zipfile.ZipFile(zip_path) as zf:
                members = [m for m in zf.namelist() if "__MACOSX" not in m and not Path(m).name.startswith("._")]
                zf.extractall(out_dir, members=members)
            marker.write_text(f"md5={meta['md5']}\nfiles={len(members)}\n")
            print(f"Unpacked {len(members)} entries for {key}", flush=True)
        roots[key] = out_dir
    return roots


# ---------------------------------------------------------------------------
# VocalSet indexer
# ---------------------------------------------------------------------------

def _parse_vocalset_vowel(stem: str) -> str | None:
    """Extract vowel ('a','e','i','o','u') from a VocalSet filename stem."""
    tokens = [t for t in stem.lower().split("_") if t]
    for tok in reversed(tokens):
        if tok in VOWELS:
            return tok
        # Handles rare typos like 'a2', 'e1' if any
        if len(tok) == 2 and tok[0] in VOWELS and tok[1].isdigit():
            return tok[0]
    return None


def _parse_vocalset_path(wav: Path, root: Path) -> tuple[str, str, str, str | None] | None:
    """Parse (singer, category, technique, vowel) from a VocalSet wav path."""
    rel = wav.relative_to(root)
    parts = [p.lower() for p in rel.parts]
    singer = next((p for p in parts if re.fullmatch(r"(?:male|female)\d+", p)), None)
    if singer is None:
        m = re.match(r"^(m\d+|f\d+)_", wav.stem.lower())
        if m:
            singer = SINGER_SHORT_TO_FULL.get(m.group(1))
    if singer not in VOCALSET_ALL_SINGERS:
        return None

    # Locate category directory (long_tones, scales, arpeggios, excerpts)
    s_idx = parts.index(singer) if singer in parts else -1
    after = parts[s_idx + 1 : -1] if s_idx >= 0 else parts[:-1]
    category = after[0] if after else "unknown"
    sub = after[1] if len(after) > 1 else ""
    stem = wav.stem.lower()

    # Normalize category names across VocalSet quirks
    if "long" in category:
        category = "long_tones"
    elif "arp" in category:
        category = "arpeggios"
    elif "scale" in category:
        category = "scales"
    elif "excerpt" in category:
        category = "excerpts"

    # Normalize common filename/directory typos in VocalSet
    stem_clean = re.sub(r"\s+", "_", stem)
    sub_clean = "vibrato" if sub == "vibrado" else sub

    # Determine technique and vowel
    vowel = _parse_vocalset_vowel(stem_clean) if category != "excerpts" else None
    technique = sub_clean or "unknown"
    if category == "long_tones":
        if "messa" in sub_clean or "messa" in stem_clean:
            technique = "messa"
        elif "straight" in sub_clean or "straight" in stem_clean:
            technique = "straight"
        elif "vibrato" in sub_clean or "vibrato" in stem_clean or "vibrado" in stem_clean:
            technique = "vibrato"
        elif "breathy" in sub_clean or "breathy" in stem_clean:
            technique = "breathy"
        elif "belt" in sub_clean or "belt" in stem_clean:
            technique = "belt"
        elif "forte" in sub_clean or "forte" in stem_clean:
            technique = "forte"
        elif sub_clean in ("pp", "piano") or "_pp_" in f"_{stem_clean}_" or "_piano_" in f"_{stem_clean}_":
            technique = "pp"
        elif "vocal_fry" in sub_clean or "fry" in stem_clean:
            technique = "vocal_fry"
        elif "lip_trill" in sub_clean or "lip_trill" in stem_clean:
            technique = "lip_trill"
        elif "spoken" in sub_clean or "spoken" in stem_clean:
            technique = "spoken"
        elif "inhaled" in sub_clean or "inhaled" in stem_clean:
            technique = "inhaled"
        elif "trillo" in sub_clean or "trillo" in stem_clean:
            technique = "trillo"
        elif "trill" in sub_clean or "trill" in stem_clean:
            technique = "trill"
    elif category == "excerpts":
        if "_row_" in f"_{stem_clean}_" or "row" in stem_clean.split("_"):
            sub_tech = sub_clean or next(
                (t for t in ("straight", "vibrato", "breathy", "belt", "forte", "pp", "fast_forte", "fast_piano", "slow_forte", "slow_piano", "spoken", "lullaby", "messa") if t in stem_clean),
                "other",
            )
            technique = f"row:{sub_tech}"
        else:
            song = next((s for s in ("caro", "dona", "fisch") if s in stem_clean), "other")
            technique = f"{song}:{sub_clean or 'other'}"
    else:
        if "messa" in sub_clean or "messa" in stem_clean:
            technique = "messa"
        elif "vibrado" in sub_clean or "vibrado" in stem_clean:
            technique = "vibrato"

    return singer, category, technique, vowel


def index_vocalset(vocalset_root: Path) -> list[CorpusItem]:
    """Index all VocalSet audio files with strict speaker-disjoint splits."""
    vocalset_root = Path(vocalset_root)
    wavs = sorted(
        p for p in vocalset_root.rglob("*.wav")
        if "__MACOSX" not in p.parts and not p.name.startswith("._")
    )
    items: list[CorpusItem] = []
    for wav in wavs:
        parsed = _parse_vocalset_path(wav, vocalset_root)
        if parsed is None:
            continue
        singer, category, technique, vowel = parsed
        try:
            info = sf.info(str(wav))
        except Exception:
            continue
        if info.frames <= 0 or info.samplerate <= 0:
            continue
        split = vocalset_singer_split(singer)
        voice_class = "male" if singer.startswith("male") else "female"
        rel_path = str(wav.relative_to(vocalset_root))
        lyrics = ROW_LYRIC if technique.startswith("row:") else None
        item_id = f"vocalset:{singer}:{category}:{wav.stem}"
        items.append(
            CorpusItem(
                item_id=item_id,
                corpus="vocalset",
                split=split,
                singer=singer,
                voice_class=voice_class,
                category=category,
                technique=technique,
                vowel=vowel,
                path=str(wav.resolve()),
                rel_path=rel_path,
                sr=int(info.samplerate),
                duration_s=round(float(info.frames / info.samplerate), 4),
                language="en" if technique.startswith("row:") else "vowel",
                lyrics=lyrics,
                license="CC BY 4.0",
            )
        )
    return items


# ---------------------------------------------------------------------------
# vocadito indexer (CC BY 4.0, Zenodo 5557945)
# ---------------------------------------------------------------------------

def _load_vocadito_metadata(vocadito_root: Path) -> dict[str, dict[str, str]]:
    """Read vocadito metadata CSV if present."""
    meta: dict[str, dict[str, str]] = {}
    for csv_path in sorted(vocadito_root.rglob("*.csv")):
        if "metadata" not in csv_path.name.lower():
            continue
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                tid = (row.get("track_id") or row.get("id") or "").strip()
                if tid:
                    meta[str(int(tid)) if tid.isdigit() else tid] = {
                        k.strip(): (v.strip() if isinstance(v, str) else "") for k, v in row.items() if k
                    }
    return meta


# Deterministic singer-disjoint split for vocadito (29 singers total).
# Heldout selects 6 English singers spanning low (MIDI 49-52) and high (MIDI 59-62) registers.
VOCADITO_HELDOUT_SINGERS = frozenset(
    {"vocadito_S7", "vocadito_S13", "vocadito_S16", "vocadito_S9", "vocadito_S12", "vocadito_S29"}
)
VOCADITO_VAL_SINGERS = frozenset(
    {"vocadito_S14", "vocadito_S26", "vocadito_S5", "vocadito_S8"}
)


def index_vocadito(vocadito_root: Path) -> list[CorpusItem]:
    """Index all vocadito solo singing excerpts with clean singer-disjoint splits."""
    vocadito_root = Path(vocadito_root)
    meta = _load_vocadito_metadata(vocadito_root)

    wavs = sorted(
        p for p in vocadito_root.rglob("*.wav")
        if "__MACOSX" not in p.parts and not p.name.startswith("._")
    )
    f0_by_tid: dict[str, Path] = {}
    notes_by_tid: dict[str, Path] = {}
    lyrics_by_tid: dict[str, str] = {}
    for p in vocadito_root.rglob("*"):
        if not p.is_file() or "__MACOSX" in p.parts:
            continue
        m = re.search(r"vocadito_(\d+)", p.name.lower())
        if not m:
            continue
        tid = str(int(m.group(1)))
        nl = p.name.lower()
        if "f0" in nl and p.suffix == ".csv":
            f0_by_tid[tid] = p
        elif "notes" in nl and p.suffix == ".csv" and tid not in notes_by_tid:
            notes_by_tid[tid] = p
        elif "lyrics" in nl and p.suffix == ".txt":
            lyrics_by_tid[tid] = p.read_text(encoding="utf-8", errors="replace").strip()

    items: list[CorpusItem] = []
    for wav in wavs:
        m = re.search(r"vocadito_(\d+)", wav.stem.lower())
        tid = str(int(m.group(1))) if m else wav.stem
        row = meta.get(tid, {})
        singer_raw = (row.get("singer_id") or row.get("singer") or f"T{tid}").strip()
        singer = singer_raw if singer_raw.startswith("vocadito_") else f"vocadito_{singer_raw}"
        lang = (row.get("language") or "unknown").strip().lower()
        avg_midi = None
        if row.get("average_pitch"):
            try:
                avg_midi = float(row["average_pitch"])
            except ValueError:
                avg_midi = None
        # vocadito metadata reports average MIDI pitch rather than gender; split by register cleanly
        if avg_midi is not None:
            voice_class = "low_pitch" if avg_midi <= 54.0 else "high_pitch"
        else:
            voice_class = "unknown"
        try:
            info = sf.info(str(wav))
        except Exception:
            continue
        if info.frames <= 0 or info.samplerate <= 0:
            continue
        if singer in VOCADITO_HELDOUT_SINGERS:
            split = "heldout"
        elif singer in VOCADITO_VAL_SINGERS:
            split = "val"
        else:
            split = "train"
        lyrics = lyrics_by_tid.get(tid) or row.get("lyrics") or None
        items.append(
            CorpusItem(
                item_id=f"vocadito:{singer}:t{tid}",
                corpus="vocadito",
                split=split,
                singer=singer,
                voice_class=voice_class,
                category="solo_excerpt",
                technique=f"solo_{lang}",
                vowel=None,
                path=str(wav.resolve()),
                rel_path=str(wav.relative_to(vocadito_root)),
                sr=int(info.samplerate),
                duration_s=round(float(info.frames / info.samplerate), 4),
                language=lang,
                lyrics=lyrics,
                average_pitch_midi=avg_midi,
                f0_annotation_path=str(f0_by_tid[tid].resolve()) if tid in f0_by_tid else None,
                note_annotation_path=str(notes_by_tid[tid].resolve()) if tid in notes_by_tid else None,
                license="CC BY 4.0",
            )
        )
    return items


def build_corpus_index(data_dir: Path, out_json: Path | None = None) -> dict:
    """Index all unpacked corpora under data_dir and return a full summary + item list."""
    data_dir = Path(data_dir)
    items: list[CorpusItem] = []
    if (data_dir / "vocalset").exists():
        items.extend(index_vocalset(data_dir / "vocalset"))
    if (data_dir / "vocadito").exists():
        items.extend(index_vocadito(data_dir / "vocadito"))

    # Strict non-leakage invariants on VocalSet
    for it in items:
        if it.corpus == "vocalset":
            if it.singer in VOCALSET_HELDOUT_SINGERS:
                assert it.split == "heldout", f"Leakage: {it}"
            elif it.singer in VOCALSET_VAL_SINGERS:
                assert it.split == "val", f"Wrong val split: {it}"
            else:
                assert it.split == "train", f"Wrong train split: {it}"

    # Verify singer-disjointness per corpus
    summary: dict = {}
    for corpus_name in sorted({it.corpus for it in items}):
        sub = [it for it in items if it.corpus == corpus_name]
        by_split = {}
        singer_sets = {}
        for sp in ("train", "val", "heldout"):
            sp_items = [it for it in sub if it.split == sp]
            singers = sorted({it.singer for it in sp_items})
            singer_sets[sp] = set(singers)
            by_split[sp] = {
                "n_files": len(sp_items),
                "total_duration_s": round(sum(it.duration_s for it in sp_items), 1),
                "n_singers": len(singers),
                "singers": singers,
            }
        assert not (singer_sets["heldout"] & singer_sets["train"]), f"Singer leak in {corpus_name}"
        assert not (singer_sets["heldout"] & singer_sets["val"]), f"Singer leak in {corpus_name}"
        assert not (singer_sets["val"] & singer_sets["train"]), f"Singer leak in {corpus_name}"

        cats: dict[str, int] = {}
        techs: dict[str, int] = {}
        for it in sub:
            cats[it.category] = cats.get(it.category, 0) + 1
            techs[it.technique] = techs.get(it.technique, 0) + 1
        summary[corpus_name] = {
            "registry": CORPORA_REGISTRY[corpus_name],
            "n_files": len(sub),
            "total_duration_s": round(sum(it.duration_s for it in sub), 1),
            "splits": by_split,
            "categories": dict(sorted(cats.items())),
            "techniques": dict(sorted(techs.items())),
        }

    payload = {
        "schema_version": "voice_loop_corpus_index_v1",
        "license_policy": "CC BY 4.0 or CC0 only (no NC, no commercial/copyrighted audio)",
        "rejected_corpora": REJECTED_CORPORA,
        "summary": summary,
        "items": [asdict(it) for it in items],
    }
    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fetch and index CC BY 4.0 singing corpora")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="Download, MD5-verify, and unpack corpora")
    f.add_argument("--data-dir", type=Path, default=Path("/content/voice-loop/data"))
    f.add_argument("--corpora", nargs="+", default=["vocadito", "vocalset"], choices=list(CORPORA_REGISTRY))
    ix = sub.add_parser("index", help="Index unpacked corpora and write JSON manifest")
    ix.add_argument("--data-dir", type=Path, default=Path("/content/voice-loop/data"))
    ix.add_argument("--out", type=Path, default=Path("/content/voice-loop/artifacts/corpus/corpus_index.json"))
    all_cmd = sub.add_parser("all", help="Fetch, unpack, and index all corpora")
    all_cmd.add_argument("--data-dir", type=Path, default=Path("/content/voice-loop/data"))
    all_cmd.add_argument("--out", type=Path, default=Path("/content/voice-loop/artifacts/corpus/corpus_index.json"))
    args = p.parse_args(argv)

    if args.cmd == "fetch":
        fetch_and_unpack_all(args.data_dir, corpora=args.corpora)
    elif args.cmd == "index":
        payload = build_corpus_index(args.data_dir, args.out)
        print(json.dumps(payload["summary"], indent=2))
    else:
        fetch_and_unpack_all(args.data_dir)
        payload = build_corpus_index(args.data_dir, args.out)
        print(json.dumps(payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
