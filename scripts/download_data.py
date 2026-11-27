#!/usr/bin/env python3
"""Descarga el dataset de Zenodo (DOI 10.5281/zenodo.7079124) a data/raw/.

Uso:
    python scripts/download_data.py --annotations-only   # ~1.1 MB, para empezar el EDA
    python scripts/download_data.py                      # todo, incluye soundscape_data.zip (~2.4 GB)

Licencia CC BY 4.0. Citar: Hopping, Kahl y Klinck (2022), DOI 10.5281/zenodo.7079124.
"""
import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://zenodo.org/records/7079124/files/{name}?download=1"
SMALL = ["annotations.csv", "species.csv", "recording_location.txt", "description.pdf"]
BIG = ["soundscape_data.zip"]


def download(name: str, out_dir: Path) -> Path:
    dst = out_dir / name
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[skip] {name} ya existe ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst
    url = BASE.format(name=name)
    print(f"[get ] {url}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r       {done / 1e6:8.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.rename(dst)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--annotations-only", action="store_true", help="solo los CSV y textos pequeños")
    ap.add_argument("--no-unzip", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for n in SMALL:
        download(n, out)
    if args.annotations_only:
        return 0
    for n in BIG:
        z = download(n, out)
        if not args.no_unzip:
            target = out / "soundscape_data"
            if target.exists() and any(target.glob("*.flac")):
                print("[skip] audio ya extraído")
            else:
                print(f"[unzip] {z} -> {target}")
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(target)
    n_flac = len(list((out / "soundscape_data").rglob("*.flac")))
    print(f"Archivos FLAC encontrados: {n_flac} (se esperan 21)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
