"""The FLEURS fetcher, run against a fake archive served from local files (no network)."""

import importlib.util
import io
import json
import tarfile
from pathlib import Path

from asrbench.dataset import load_manifest
from conftest import write_silence

ROOT = Path(__file__).resolve().parent.parent


def _module():
    spec = importlib.util.spec_from_file_location("prepare_fleurs", ROOT / "scripts" / "prepare_fleurs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_fleurs(tmp: Path) -> str:
    """Build data/hi_in-like layout: test.tsv + audio/test.tar.gz, return a file:// base URL."""
    base = tmp / "hi_in"
    (base / "audio").mkdir(parents=True)
    rows = [
        ("1", "a.wav", "पहला वाक्य।", "पहला वाक्य"),
        ("2", "b.wav", "दूसरा वाक्य (कोष्ठक)।", "दूसरा वाक्य कोष्ठक"),
        ("3", "c.wav", "तीसरा", "तीसरा"),
    ]
    (base / "test.tsv").write_text("".join("\t".join(r + ("x", "1234", "MALE")) + "\n" for r in rows), encoding="utf-8")
    wavs = tmp / "wavs"
    wavs.mkdir()
    with tarfile.open(base / "audio" / "test.tar.gz", "w:gz") as tar:
        tar.addfile(tarfile.TarInfo("test"))  # a directory-like entry, must be skipped
        for name, secs in [("readme.txt", 0), ("b.wav", 1.25), ("a.wav", 0.5), ("c.wav", 2.0)]:
            p = wavs / name
            if name.endswith(".wav"):
                write_silence(p, secs)
            else:
                p.write_text("not audio")
            tar.add(p, arcname=f"test/{name}")
    return base.as_uri()


def test_streams_the_first_n_clips_in_archive_order(tmp_path):
    mod = _module()
    out = tmp_path / "out"
    n = mod.fetch(fake_fleurs(tmp_path), "test", 2, out)
    assert n == 2
    rows = [json.loads(l) for l in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {"id": "fleurs-hi-b", "audio": "audio/b.wav", "text": "दूसरा वाक्य (कोष्ठक)।", "duration": 1.25},
        {"id": "fleurs-hi-a", "audio": "audio/a.wav", "text": "पहला वाक्य।", "duration": 0.5},
    ]
    assert not (out / "audio" / "c.wav").exists()
    assert [u.id for u in load_manifest(out / "manifest.jsonl")] == ["fleurs-hi-b", "fleurs-hi-a"]


def test_cli_entry_point(tmp_path, capsys):
    mod = _module()
    mod.main(["--limit", "5", "--out", str(tmp_path / "o"), "--base-url", fake_fleurs(tmp_path)])
    assert "wrote 3 utterances" in capsys.readouterr().out
