"""Download the real public datasets used by sensorbench.generator.real into data/real/raw/ (gitignored).

    python -m sensorbench.scripts.fetch_real [--root data/real] [--only bdg2,beijing,opsd,pleia]

Writes data/real/manifest.json: per file the pinned URL, size, sha256, md5 and the license (with whether it was
verified against the source page). Files already present are re-hashed, not re-downloaded. Where the source publishes
a checksum it is enforced; otherwise the first download is recorded (trust on first use) and later runs must match.
Total raw size is about 0.8 GB. No paid calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

BDG2_MEDIA = "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data"
DATASETS = {
    "bdg2": {
        "title": "Building Data Genome Project 2",
        "license": "CC BY-SA 4.0 (repo LICENSE file, read 2026-12-05). The research note said CC BY 4.0; the repo LICENSE is "
                   "ShareAlike, so derived items must stay under CC BY-SA 4.0 with attribution",
        "license_verified": "repo LICENSE read; Nature paper statement not re-read",
        "cite": "Miller et al., Sci Data 7, 368 (2020), doi:10.1038/s41597-020-00712-x",
        "files": {
            "bdg2_electricity.csv": {"url": f"{BDG2_MEDIA}/meters/cleaned/electricity_cleaned.csv"},
            "bdg2_metadata.csv": {"url": f"{BDG2_MEDIA}/metadata/metadata.csv"},
            "bdg2_weather.csv": {"url": f"{BDG2_MEDIA}/weather/weather.csv"},
        },
    },
    "pleia": {
        "title": "PLEIAData (Zenodo 7620136)",
        "license": "CC BY 4.0 (Zenodo record metadata, read via API 2026-12-05)",
        "license_verified": "yes, Zenodo API license id cc-by-4.0",
        "cite": "PLEIAData, Zenodo 10.5281/zenodo.7620136; Sci Data 10 (2023), doi:10.1038/s41597-023-02023-3",
        "files": {
            "pleia.zip": {"url": "https://zenodo.org/api/records/7620136/files/Data_Nature.zip/content",
                          "md5": "3a65b744ce960c0bced4285c7cc6d3d4"},
        },
    },
    "beijing": {
        "title": "Beijing Multi-Site Air Quality (UCI 501)",
        "license": "CC BY 4.0 (UCI dataset page, read 2026-12-05)",
        "license_verified": "yes, UCI page text 'Creative Commons Attribution 4.0 International'",
        "cite": "Zhang et al., Proc. R. Soc. A (2017), UCI dataset 501",
        "files": {
            "beijing.zip": {"url": "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"},
        },
    },
    "opsd": {
        "title": "Open Power System Data, time_series 2020-10-06 (60 min)",
        "license": "OPSD data package: CC BY 4.0 intended; datapackage.json carries no license field and the site "
                   "only states 'Text is licensed under CC-BY'. Underlying sources: ENTSO-E Transparency (+TSOs)",
        "license_verified": "NO: data license string not found in the package, confirm before redistributing",
        "cite": "Open Power System Data, Time series 2020-10-06, doi:10.25832/time_series/2020-10-06",
        "files": {
            "opsd_60min.csv": {"url": "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv",
                               "sha256": "6a7f2bc571314cbf9c321cc03437691cd4be95c3a6f075e60ff99e8035c704c8"},
        },
    },
}


def _hash(path: Path) -> tuple[str, str]:
    s, m = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            s.update(chunk)
            m.update(chunk)
    return s.hexdigest(), m.hexdigest()


def _download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "sensorbench-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(dest)


def fetch(root: Path, only: list[str] | None = None) -> dict:
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    mpath = root / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    for ds, spec in DATASETS.items():
        if only and ds not in only:
            continue
        entry = {k: spec[k] for k in ("title", "license", "license_verified", "cite")}
        entry["files"] = {}
        for name, f in spec["files"].items():
            dest = raw / name
            if not dest.exists():
                print(f"downloading {name}", file=sys.stderr)
                _download(f["url"], dest)
            sha, md5 = _hash(dest)
            old = manifest.get(ds, {}).get("files", {}).get(name, {})
            for algo, got in (("sha256", sha), ("md5", md5)):
                want = f.get(algo) or old.get(algo)
                if want and want != got:
                    raise SystemExit(f"checksum mismatch for {name}: {algo} {got} != {want}")
            entry["files"][name] = {"url": f["url"], "bytes": dest.stat().st_size, "sha256": sha, "md5": md5}
        manifest[ds] = entry
    for ds, zname, sub in (("beijing", "beijing.zip", "beijing"), ("pleia", "pleia.zip", "pleia")):
        if (only and ds not in only) or not (raw / zname).exists():
            continue
        out = raw / sub
        if not out.exists():
            with zipfile.ZipFile(raw / zname) as z:
                if ds == "pleia":  # only the small processed tables (hourly/10-min consumption, HVAC, temp, weather)
                    for i in z.infolist():
                        if "/processed_data/" in i.filename and i.file_size < 5_000_000 and i.filename.endswith(".csv"):
                            z.extract(i, out)
                else:
                    z.extractall(out)
            if ds == "beijing":  # UCI zip wraps a second zip
                for inner in out.glob("*.zip"):
                    with zipfile.ZipFile(inner) as z:
                        z.extractall(out)
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    total = sum(f["bytes"] for d in manifest.values() for f in d["files"].values())
    print(f"manifest: {mpath}  raw total {total / 1e6:.0f} MB")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/real")
    ap.add_argument("--only", default=None)
    a = ap.parse_args(argv)
    fetch(Path(a.root), a.only.split(",") if a.only else None)


if __name__ == "__main__":
    main()
