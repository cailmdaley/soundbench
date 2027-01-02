"""Tests for live catalog (`instruments`), `audition`, and CLI feature integration."""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import soundbench
from soundbench.api import RENDERERS, notes_to_midi
from soundbench.catalog import audition_notes
from soundbench.cli import main as cli_main
from soundbench.scripts import model_dispatch


def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


def test_instruments_catalog_is_live_from_registry(monkeypatch):
    entries = soundbench.instruments()
    names = {e["model"] for e in entries}
    assert names == set(RENDERERS)
    by_name = {e["model"]: e for e in entries}
    assert by_name["piano"]["channels"] == "stereo"
    assert by_name["drums"]["channels"] == "stereo"
    assert by_name["banjo"]["channels"] == "mono"
    assert "steel" in by_name["banjo"]["presets"]
    assert by_name["banjo"]["presets"][0] == "default"

    # Dynamically adding a model to RENDERERS appears automatically.
    patched = dict(model_dispatch.RENDERERS)
    patched["test-oud"] = (Path("render_test_oud.py"), "test-oud")
    monkeypatch.setattr(model_dispatch, "RENDERERS", patched)
    live_names = {e["model"] for e in soundbench.instruments()}
    assert "test-oud" in live_names


def test_audition_notes_valid_for_every_registered_model():
    for model in sorted(RENDERERS):
        notes = audition_notes(model)
        assert len(notes) >= 4
        midi = notes_to_midi(notes)
        assert any(m.type == "note_on" and m.velocity > 0 for tr in midi.tracks for m in tr)
        if model == "chimera":
            assert all(n.lyric for n in notes)
    # Preset-specific phrases also validate cleanly.
    for preset in ("default", "tucker"):
        assert len(audition_notes("drums", preset=preset)) >= 8
    for preset in ("default", "d", "g"):
        assert len(audition_notes("xeremia", preset=preset)) >= 6
    for preset in ("default", "cairo", "tar", "darbuka"):
        assert len(audition_notes("hand-percussion", preset=preset)) >= 6
    with pytest.raises(ValueError, match="unknown model"):
        audition_notes("nonexistent-instrument")


def test_cli_instruments_table_and_json(capsys):
    assert cli_main(["instruments"]) == 0
    out = capsys.readouterr().out
    assert f"({len(RENDERERS)} models)" in out
    assert "piano" in out and "banjo" in out and "hand-percussion" in out

    assert cli_main(["instruments", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data) == len(RENDERERS)
    assert all({"model", "family", "channels", "compass", "presets", "summary"} <= set(row) for row in data)


def test_cli_report_and_ab(tmp_path, capsys):
    sr = 48000
    t = np.arange(sr) / float(sr)
    env = np.minimum(1.0, t / 0.02) * np.exp(-t / 0.25) * np.minimum(1.0, (1.0 - t) / 0.08)
    clean = 0.25 * env * np.sin(2 * math.pi * 440.0 * t)
    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"
    wav_bad = tmp_path / "bad.wav"
    sf.write(wav_a, clean, sr, subtype="FLOAT")
    sf.write(wav_b, clean * 1.5, sr, subtype="FLOAT")
    bad = clean.copy()
    bad[sr // 2] += 0.65
    sf.write(wav_bad, bad, sr, subtype="FLOAT")

    sheet_r = tmp_path / "rep.png"
    json_r = tmp_path / "rep.json"
    assert cli_main(["report", str(wav_a), "--sheet", str(sheet_r), "--json", str(json_r), "--strict"]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out
    assert _png_size(sheet_r) == (1440, 900)
    assert json.loads(json_r.read_text())["verdict"] == "PASS"

    # Faulty WAV exits 0 without --strict and 1 with --strict.
    assert cli_main(["report", str(wav_bad)]) == 0
    assert "FAIL" in capsys.readouterr().out
    assert cli_main(["report", str(wav_bad), "--strict"]) == 1
    capsys.readouterr()

    # A/B CLI with --sheet, --json, --match-out, and --require-null.
    sheet_ab = tmp_path / "ab.png"
    json_ab = tmp_path / "ab.json"
    match_dir = tmp_path / "matched"
    assert cli_main([
        "ab", str(wav_a), str(wav_b),
        "--sheet", str(sheet_ab),
        "--json", str(json_ab),
        "--match-out", str(match_dir),
    ]) == 0
    out_ab = capsys.readouterr().out
    assert "Soundbench A/B Report" in out_ab
    assert _png_size(sheet_ab) == (1440, 900)
    assert json.loads(json_ab.read_text())["equivalent_90db"] is False
    assert cli_main(["ab", str(wav_a), str(wav_b), "--require-null"]) == 1
    capsys.readouterr()
    assert cli_main(["ab", str(wav_a), str(wav_a), "--require-null"]) == 0
    capsys.readouterr()


def test_cli_play_with_sheet_and_audition_end_to_end(tmp_path, capsys):
    # Real physical model render via `play --report --sheet --json`.
    wav_play = tmp_path / "claps.wav"
    sheet_play = tmp_path / "claps.png"
    json_play = tmp_path / "claps.json"
    assert cli_main([
        "play", "handclaps", "--pitch", "60",
        "--out", str(wav_play),
        "--report", "--sheet", str(sheet_play), "--json", str(json_play),
    ]) == 0
    out_play = capsys.readouterr().out
    assert "Soundbench QA Report" in out_play
    assert wav_play.exists()
    assert _png_size(sheet_play) == (1440, 900)
    assert json.loads(json_play.read_text())["passed"] is True

    # Real physical model render via `audition --out --sheet --json`.
    wav_aud = tmp_path / "hp.wav"
    sheet_aud = tmp_path / "hp.png"
    json_aud = tmp_path / "hp.json"
    assert cli_main([
        "audition", "hand-percussion",
        "--out", str(wav_aud),
        "--sheet", str(sheet_aud),
        "--json", str(json_aud),
    ]) == 0
    out_aud = capsys.readouterr().out
    assert "Soundbench QA Report" in out_aud
    assert wav_aud.exists()
    assert _png_size(sheet_aud) == (1440, 900)
    rep_data = json.loads(json_aud.read_text())
    assert rep_data["passed"] is True
    assert rep_data["click_count"] == 0
