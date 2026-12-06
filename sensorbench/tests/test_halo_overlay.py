"""halo_overlay.py: our Halo files overlay only onto the v1.3.0 they were written against (no network)."""

import importlib.util
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "sensorbench" / "scripts" / "hf_jobs" / "halo_overlay.py"
_spec = importlib.util.spec_from_file_location("halo_overlay", SCRIPT)
halo_overlay = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(halo_overlay)

HELLO_SHA = "ce013625030ba8dba906f756967f9e9ca394464a"  # git hash-object of b"hello\n"
OLD = b"old halo v1.3.0 file\n"
NEW = b"our overlaid file\n"


def _tree(tmp_path, image_files, source_files):
    image_root, source_root = tmp_path / "image" / "halo", tmp_path / "sb" / "halo"
    for rel, data in image_files.items():
        (image_root / rel).parent.mkdir(parents=True, exist_ok=True)
        (image_root / rel).write_bytes(data)
    for rel, data in source_files.items():
        (source_root / rel).parent.mkdir(parents=True, exist_ok=True)
        (source_root / rel).write_bytes(data)
    return image_root, source_root


def test_blob_sha_matches_git_hash_object(tmp_path):
    f = tmp_path / "hello.txt"
    f.write_bytes(b"hello\n")
    git = subprocess.run(["git", "hash-object", str(f)], capture_output=True, text=True, check=True).stdout.strip()
    assert halo_overlay.blob_sha(b"hello\n") == git == HELLO_SHA


def test_matching_base_is_copied_and_reported(tmp_path, capsys):
    base = halo_overlay.blob_sha(OLD)
    image_root, source_root = _tree(tmp_path, {"a/x.py": OLD}, {"a/x.py": NEW})
    copied = halo_overlay.overlay([("a/x.py", base)], image_root, source_root)
    assert copied == ["a/x.py"]
    assert (image_root / "a" / "x.py").read_bytes() == NEW
    assert "HALO_OVERLAY ok a/x.py" in capsys.readouterr().out


def test_different_image_file_aborts_and_copies_nothing(tmp_path):
    base = halo_overlay.blob_sha(OLD)
    image_root, source_root = _tree(
        tmp_path,
        {"a/x.py": b"some other halo\n", "b/y.py": OLD},
        {"a/x.py": NEW, "b/y.py": NEW},
    )
    entries = [("b/y.py", base), ("a/x.py", base)]
    with pytest.raises(RuntimeError, match="a/x.py differs from v1.3.0"):
        halo_overlay.overlay(entries, image_root, source_root)
    # The matching file is not copied either: one refusal leaves the image untouched.
    assert (image_root / "b" / "y.py").read_bytes() == OLD
    assert (image_root / "a" / "x.py").read_bytes() == b"some other halo\n"


def test_missing_base_file_aborts(tmp_path):
    image_root, source_root = _tree(tmp_path, {}, {"a/x.py": NEW})
    with pytest.raises(RuntimeError, match="a/x.py is missing from the image"):
        halo_overlay.overlay([("a/x.py", halo_overlay.blob_sha(OLD))], image_root, source_root)
    assert not (image_root / "a" / "x.py").exists()


def test_new_file_is_copied_when_absent_and_refused_when_present(tmp_path):
    image_root, source_root = _tree(tmp_path, {}, {"d/new.py": NEW})
    halo_overlay.overlay([("d/new.py", None)], image_root, source_root)
    assert (image_root / "d" / "new.py").read_bytes() == NEW

    image_root, source_root = _tree(tmp_path / "again", {"d/new.py": OLD}, {"d/new.py": NEW})
    with pytest.raises(RuntimeError, match="exists in the image, but it is new in ours"):
        halo_overlay.overlay([("d/new.py", None)], image_root, source_root)
    assert (image_root / "d" / "new.py").read_bytes() == OLD


def test_missing_shipped_file_aborts(tmp_path):
    image_root, source_root = _tree(tmp_path, {"a/x.py": OLD}, {})
    with pytest.raises(RuntimeError, match="shipped file missing"):
        halo_overlay.overlay([("a/x.py", halo_overlay.blob_sha(OLD))], image_root, source_root)


def test_manifest_parsing(tmp_path):
    good = tmp_path / "good.tsv"
    good.write_text(f"a/x.py\t{HELLO_SHA}\nb/new.py\t-\n", encoding="utf-8")
    assert halo_overlay.read_manifest(good) == [("a/x.py", HELLO_SHA), ("b/new.py", None)]

    bad = tmp_path / "bad.tsv"
    bad.write_text("a/x.py\tnot-a-sha\n", encoding="utf-8")
    with pytest.raises(ValueError, match="40-hex"):
        halo_overlay.read_manifest(bad)
    no_tab = tmp_path / "no_tab.tsv"
    no_tab.write_text("a/x.py\n", encoding="utf-8")
    with pytest.raises(ValueError):
        halo_overlay.read_manifest(no_tab)


def test_main_returns_nonzero_on_refusal(tmp_path):
    image_root, source_root = _tree(tmp_path, {"a/x.py": b"other\n"}, {"a/x.py": NEW})
    manifest = tmp_path / "m.tsv"
    manifest.write_text(f"a/x.py\t{halo_overlay.blob_sha(OLD)}\n", encoding="utf-8")
    rc = halo_overlay.main(
        ["--manifest", str(manifest), "--image-root", str(image_root), "--source-root", str(source_root)]
    )
    assert rc == 1
    assert (image_root / "a" / "x.py").read_bytes() == b"other\n"
