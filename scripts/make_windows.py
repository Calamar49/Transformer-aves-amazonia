#!/usr/bin/env python3
"""Corta las grabaciones en ventanas y arma el indice multietiqueta (paso 1.4 del Sprint 1).

Decisiones ya fijadas (ver DECISIONS.md, 2026-11-27):
- Particion por sitio en configs/default.yaml (splits.train_sites / val_sites / test_sites).
- Cajas largas (>60 s): se etiquetan igual que cualquier otra caja (opcion b), sin mascara.

Uso:
    python scripts/make_windows.py --config configs/default.yaml

Salida: outputs/windows/windows.parquet, con una fila por ventana:
    filename, site, split, start_s, end_s, label_<codigo_especie> (1/29), mask_<codigo_especie> (1/29)

Nota: la duracion de cada grabacion se toma de data/raw/soundscape_data/*.flac si ya existe el audio;
si no, se asume 3600.0 s (documentado en docs/DATASET.md: "21 grabaciones FLAC de 1 hora") y se avisa.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

UNKNOWN = "????"


def load_annotations(raw: Path) -> pd.DataFrame:
    df = pd.read_csv(raw / "annotations.csv")
    df.columns = ["filename", "start", "end", "low_hz", "high_hz", "code"]
    df["dur"] = df["end"] - df["start"]
    meta = df["filename"].str.extract(r"PER_(\d+)_(S\d+)_(\d{8})_")
    df["file_id"], df["site"], df["date"] = meta[0], meta[1], meta[2]
    if df["site"].isna().any():
        bad = df.loc[df["site"].isna(), "filename"].unique()[:3]
        raise ValueError(f"Nombres de archivo con formato inesperado: {bad}")
    return df


def file_durations(raw: Path, filenames: list[str]) -> dict[str, float]:
    """Duracion real de cada grabacion si el FLAC ya esta descargado; si no, 3600.0 s (asumido)."""
    audio_dir = raw / "soundscape_data"
    durs = {}
    missing = []
    for fn in filenames:
        flac = next(audio_dir.rglob(fn), None) if audio_dir.exists() else None
        if flac is not None and flac.exists():
            try:
                import soundfile as sf
                info = sf.info(str(flac))
                durs[fn] = info.frames / info.samplerate
                continue
            except Exception:
                pass
        durs[fn] = 3600.0
        missing.append(fn)
    if missing:
        print(f"[aviso] {len(missing)} grabaciones sin audio todavia: se asumio 3600.0 s "
              f"(docs/DATASET.md: '21 grabaciones FLAC de 1 hora'). Revalidar cuando este el audio completo.")
    return durs


def _positive_matrix(w_start: np.ndarray, w_end: np.ndarray, b_start: np.ndarray, b_end: np.ndarray,
                      b_dur: np.ndarray, min_overlap_s: float) -> np.ndarray:
    """Para una especie: True por ventana si solapa alguna caja >= min(min_overlap_s, 0.5*dur_caja).
    Vectorizado con broadcasting (ventanas x cajas), nada de iterrows."""
    if b_start.size == 0:
        return np.zeros(w_start.size, dtype=bool)
    overlap = np.minimum(w_end[:, None], b_end[None, :]) - np.maximum(w_start[:, None], b_start[None, :])
    thresh = np.minimum(min_overlap_s, 0.5 * b_dur)[None, :]
    ok = overlap >= thresh
    return ok.any(axis=1)


def label_windows(df: pd.DataFrame, species: list[str], durations: dict[str, float],
                   window_s: float, hop_eval_s: float, hop_train_s: float,
                   min_overlap_s: float, site_to_split: dict[str, str]) -> pd.DataFrame:
    sub = df[df["code"].isin(species)]
    file_rows = []
    label_blocks = []
    for fn, g in df.groupby("filename"):
        site = g["site"].iloc[0]
        split = site_to_split.get(site)
        if split is None:
            continue  # sitio no esta en ninguna particion elegida (no deberia pasar con 7 sitios)
        dur = durations.get(fn, 3600.0)
        hop = hop_eval_s if split in ("val", "test") else hop_train_s
        boxes = sub[sub["filename"] == fn]
        starts = np.arange(0.0, dur - window_s + 1e-9, hop)
        ends = starts + window_s
        n_w = len(starts)
        if n_w == 0:
            continue
        file_rows.append(pd.DataFrame({
            "filename": fn, "site": site, "split": split,
            "start_s": np.round(starts, 3), "end_s": np.round(ends, 3),
        }))
        labels = np.zeros((n_w, len(species)), dtype=np.int64)
        for j, sp in enumerate(species):
            sp_boxes = boxes[boxes["code"] == sp]
            labels[:, j] = _positive_matrix(
                starts, ends,
                sp_boxes["start"].to_numpy(), sp_boxes["end"].to_numpy(), sp_boxes["dur"].to_numpy(),
                min_overlap_s,
            )
        label_blocks.append(labels)

    meta = pd.concat(file_rows, ignore_index=True)
    all_labels = np.concatenate(label_blocks, axis=0)
    label_df = pd.DataFrame(all_labels, columns=[f"label_{sp}" for sp in species])
    out = pd.concat([meta, label_df], axis=1)
    # mascara de perdida: 1.0 en todas (decision opcion b, sin enmascarar; se deja la columna
    # por si en el futuro se decide enmascarar alguna especie o ventana especifica).
    for sp in species:
        out[f"mask_{sp}"] = 1.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--raw", default=None)
    ap.add_argument("--out", default="outputs/windows")
    ap.add_argument("--selected-species", default="outputs/eda/selected_species.csv")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    raw = Path(args.raw or cfg["data"]["raw_dir"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    splits = cfg["splits"]
    site_to_split = {}
    for s in splits["train_sites"]:
        site_to_split[s] = "train"
    for s in splits["val_sites"]:
        site_to_split[s] = "val"
    for s in splits["test_sites"]:
        site_to_split[s] = "test"
    if not site_to_split:
        print("[error] configs/default.yaml no tiene splits definidos todavia.", file=sys.stderr)
        return 1

    sel_path = Path(args.selected_species)
    if not sel_path.exists():
        print(f"[error] no existe {sel_path}; corre antes scripts/analyze_annotations.py --propose-splits",
              file=sys.stderr)
        return 1
    species = pd.read_csv(sel_path)["code"].tolist()

    df = load_annotations(raw)
    sites_used = set(df["site"].unique())
    sites_in_cfg = set(site_to_split)
    if sites_used != sites_in_cfg:
        print(f"[aviso] sitios en annotations.csv {sorted(sites_used)} "
              f"vs. sitios en configs/default.yaml {sorted(sites_in_cfg)}")

    durations = file_durations(raw, sorted(df["filename"].unique()))

    windows = label_windows(
        df, species, durations,
        window_s=cfg["data"]["window_s"],
        hop_eval_s=cfg["data"]["hop_eval_s"],
        hop_train_s=cfg["data"]["hop_train_s"],
        min_overlap_s=cfg["data"]["min_overlap_s"],
        site_to_split=site_to_split,
    )

    windows.to_parquet(out / "windows.parquet", index=False)
    windows.to_csv(out / "windows_preview.csv", index=False)  # mas facil de abrir a mano para revisar

    label_cols = [c for c in windows.columns if c.startswith("label_")]
    print(f"Ventanas totales: {len(windows)}")
    print(windows["split"].value_counts().to_string())
    print("\nVentanas positivas por especie (top 10):")
    print(windows[label_cols].sum().sort_values(ascending=False).head(10).to_string())
    print(f"\nEspecies sin NINGUNA ventana positiva en alguna particion:")
    for part in ("train", "val", "test"):
        sub = windows[windows["split"] == part]
        zero = [c.replace("label_", "") for c in label_cols if sub[c].sum() == 0]
        print(f"  {part}: {zero if zero else '(ninguna, todas tienen al menos 1 ventana positiva)'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
