"""Download the MIMIC-IV Clinical Database Demo (v2.2, 100 patients, ~15 MB) to try the
pipeline without credentialed access.

    python -m src.data.get_demo            # -> data/raw/mimiciv-demo/2.2
    python -m src.run_all --mimic-dir data/raw/mimiciv-demo/2.2 --name demo --profile demo

Open access, Open Database License v1.0 (LICENSE.txt is downloaded next to the data). Cite:
Johnson, A., Bulgarelli, L., Pollard, T., Horng, S., Celi, L. A., & Mark, R. (2023).
MIMIC-IV Clinical Database Demo (version 2.2). PhysioNet. https://doi.org/10.13026/dp1f-ex47

Only the tables the pipeline reads are fetched; each is checked against SHA256SUMS.txt and
skipped when already present and intact. The files stay under data/ (ignored by git).
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

from src.config import REPO_ROOT
from src.data.check_raw import SMALL
from src.data.partition import TABLES

BASE_URL = "https://physionet.org/files/mimic-iv-demo/2.2/"
DEST = REPO_ROOT / "data" / "raw" / "mimiciv-demo" / "2.2"
USER_AGENT = "icu-robustness-ml demo downloader"


def table_files() -> list:
    return [f"{t}.csv.gz" for t in {**SMALL, **TABLES}]


def fetch(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
        shutil.copyfileobj(r, f)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(dest: Path = DEST) -> Path:
    dest = Path(dest)
    if not (dest / "SHA256SUMS.txt").exists():  # kept, so a re-run needs no network
        fetch(BASE_URL + "SHA256SUMS.txt", dest / "SHA256SUMS.txt")
    sums = {line.split()[1]: line.split()[0]
            for line in (dest / "SHA256SUMS.txt").read_text().splitlines() if line.strip()}
    if not (dest / "LICENSE.txt").exists():
        fetch(BASE_URL + "LICENSE.txt", dest / "LICENSE.txt")
    for name in table_files():
        if name not in sums:
            raise SystemExit(f"{name} is not listed in the demo's SHA256SUMS.txt")
        path = dest / name
        if path.exists() and _sha(path) == sums[name]:
            print(f"  ok      {name}")
            continue
        part = path.with_name(path.name + ".part")
        fetch(BASE_URL + name, part)
        if _sha(part) != sums[name]:
            part.unlink()
            raise SystemExit(f"{name}: wrong checksum after download; run again")
        part.rename(path)
        print(f"  fetched {name} ({path.stat().st_size / 1e6:.1f} MB)")
    return dest


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dest", type=Path, default=DEST)
    a = p.parse_args(argv)
    print(f"MIMIC-IV demo 2.2 -> {a.dest}")
    dest = download(a.dest)
    print(f"done. Next:\n  python -m src.run_all --mimic-dir {dest} --name demo --profile demo")


if __name__ == "__main__":
    main()
