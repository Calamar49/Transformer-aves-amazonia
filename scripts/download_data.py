#!/usr/bin/env python3
"""Descarga el dataset de Zenodo (DOI 10.5281/zenodo.7079124) a data/raw/.

Uso:
    python scripts/download_data.py --annotations-only   # ~1.1 MB, para empezar el EDA
    python scripts/download_data.py                      # todo, incluye soundscape_data.zip (~2.4 GB)

Licencia CC BY 4.0. Citar: Hopping, Kahl y Klinck (2022), DOI 10.5281/zenodo.7079124.
"""
import argparse
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://zenodo.org/records/7079124/files/{name}?download=1"
SMALL = ["annotations.csv", "species.csv", "recording_location.txt", "description.pdf"]
BIG = ["soundscape_data.zip"]
# Sin esto, algunos servidores (Zenodo incluido, visto desde Kaggle) devuelven 500 al
# recibir el User-Agent por defecto de urllib ("Python-urllib/x.y"), que varios servidores
# tratan como trafico de bot y rechazan.
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; proyecto-aves-amazonia/1.0; +scripts/download_data.py)"}


def download(name: str, out_dir: Path, intentos: int = 4) -> Path:
    dst = out_dir / name
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[skip] {name} ya existe ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst
    url = BASE.format(name=name)
    tmp = dst.with_suffix(dst.suffix + ".part")
    ultimo_error = None
    for intento in range(1, intentos + 1):
        try:
            print(f"[get ] {url}  (intento {intento}/{intentos})")
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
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
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            ultimo_error = e
            espera = 5 * intento
            print(f"[aviso] fallo la descarga ({e}); reintentando en {espera}s...")
            time.sleep(espera)
    raise RuntimeError(f"No se pudo descargar {name} tras {intentos} intentos: {ultimo_error}")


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
