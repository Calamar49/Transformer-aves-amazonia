#!/usr/bin/env python3
"""EDA de annotations.csv y propuesta de especies y particiones por sitio.

Uso:
    python scripts/analyze_annotations.py --raw data/raw --out outputs/eda \
        --min-calls 100 --min-sites 4 --max-box-s 60 --propose-splits

Salidas (en --out):
    species_counts.csv     una fila por especie: llamados, sitios, grabaciones
    selected_species.csv   especies que cumplen --min-calls y --min-sites
    site_counts.csv        llamados por sitio
    split_proposals.csv    mejores particiones train/val/test por sitio (si --propose-splits)
    eda_summary.json       cifras clave para el informe
"""
import argparse
import itertools
import json
import re
from pathlib import Path

import pandas as pd

UNKNOWN = "????"
HOUR_S = 3600.0


def load(raw: Path) -> pd.DataFrame:
    df = pd.read_csv(raw / "annotations.csv")
    df.columns = ["filename", "start", "end", "low_hz", "high_hz", "code"]
    df["dur"] = df["end"] - df["start"]
    meta = df["filename"].str.extract(r"PER_(\d+)_(S\d+)_(\d{8})_")
    df["file_id"], df["site"], df["date"] = meta[0], meta[1], meta[2]
    if df["site"].isna().any():
        bad = df.loc[df["site"].isna(), "filename"].unique()[:3]
        raise ValueError(f"Nombres de archivo con formato inesperado: {bad}")
    return df


def species_table(df: pd.DataFrame, names: pd.DataFrame | None) -> pd.DataFrame:
    ident = df[df["code"] != UNKNOWN]
    g = ident.groupby("code")
    t = pd.DataFrame({
        "n_calls": g.size(),
        "n_sites": g["site"].nunique(),
        "n_files": g["filename"].nunique(),
        "median_dur_s": g["dur"].median(),
    }).reset_index()
    if names is not None:
        names = names.rename(columns={
            "Species eBird Code": "code",
            "Scientific Name": "scientific_name",
            "Common Name": "common_name",
        })
        t = t.merge(names[["code", "scientific_name", "common_name"]], on="code", how="left")
    return t.sort_values("n_calls", ascending=False).reset_index(drop=True)


def propose_splits(df: pd.DataFrame, species: list[str], min_eval_calls: int = 5, top: int = 10,
                   min_train_share: float = 0.5) -> pd.DataFrame:
    """Enumera asignaciones de sitios a train/val/test y puntua cuantas especies
    quedan con >= min_eval_calls llamados en val Y en test y >=1 sitio en train."""
    sub = df[df["code"].isin(species)]
    sites = sorted(df["site"].unique())
    counts = sub.groupby(["site", "code"]).size().unstack(fill_value=0).reindex(sites, fill_value=0)
    rows = []
    n = len(sites)
    for n_val in (1, 2):
        for n_test in (1, 2):
            n_train = n - n_val - n_test
            if n_train < 3:
                continue
            for val in itertools.combinations(sites, n_val):
                rest = [s for s in sites if s not in val]
                for test in itertools.combinations(rest, n_test):
                    train = [s for s in rest if s not in test]
                    c_tr = counts.loc[train].sum()
                    c_va = counts.loc[list(val)].sum()
                    c_te = counts.loc[list(test)].sum()
                    ok = ((c_tr >= 1) & (c_va >= min_eval_calls) & (c_te >= min_eval_calls)).sum()
                    rows.append({
                        "train": "+".join(train), "val": "+".join(val), "test": "+".join(test),
                        "species_ok": int(ok), "species_total": len(species),
                        "calls_train": int(c_tr.sum()), "calls_val": int(c_va.sum()), "calls_test": int(c_te.sum()),
                        "min_val_calls": int(c_va.min()), "min_test_calls": int(c_te.min()),
                    })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    tot = out["calls_train"] + out["calls_val"] + out["calls_test"]
    out["train_share"] = out["calls_train"] / tot
    out["val_share"] = out["calls_val"] / tot
    out["test_share"] = out["calls_test"] / tot
    big = out[out["train_share"] >= min_train_share]
    if len(big):
        out = big  # se prefieren particiones con al menos la mitad de los llamados en entrenamiento
    out = out.sort_values(["species_ok", "min_test_calls", "min_val_calls"], ascending=False)
    return out.head(top).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="outputs/eda")
    ap.add_argument("--min-calls", type=int, default=100)
    ap.add_argument("--min-sites", type=int, default=4)
    ap.add_argument("--max-box-s", type=float, default=60.0)
    ap.add_argument("--propose-splits", action="store_true")
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load(raw)
    sp_path = raw / "species.csv"
    names = pd.read_csv(sp_path) if sp_path.exists() else None

    unk = df[df["code"] == UNKNOWN]
    ident = df[df["code"] != UNKNOWN]
    tab = species_table(df, names)
    sel = tab[(tab["n_calls"] >= args.min_calls) & (tab["n_sites"] >= args.min_sites)]
    long_boxes = ident[ident["dur"] > args.max_box_s]

    n_files = df["filename"].nunique()
    total_audio_s = n_files * HOUR_S
    summary = {
        "rows_total": int(len(df)),
        "rows_unknown": int(len(unk)),
        "rows_identified": int(len(ident)),
        "n_files": int(n_files),
        "n_sites": int(df["site"].nunique()),
        "n_species": int(tab.shape[0]),
        "species_ge_100_calls": int((tab["n_calls"] >= 100).sum()),
        "species_selected": int(sel.shape[0]),
        "calls_selected_species": int(sel["n_calls"].sum()),
        "long_boxes_n": int(len(long_boxes)),
        "long_boxes_total_s": float(long_boxes["dur"].sum()),
        "long_boxes_share_of_audio_if_no_overlap": float(long_boxes["dur"].sum() / total_audio_s) if total_audio_s else None,
        "box_duration_s_quantiles": {str(q): float(ident["dur"].quantile(q)) for q in (0.25, 0.5, 0.75, 0.9, 0.99)},
        "min_calls": args.min_calls, "min_sites": args.min_sites, "max_box_s": args.max_box_s,
    }
    tab.to_csv(out / "species_counts.csv", index=False)
    sel.to_csv(out / "selected_species.csv", index=False)
    df.groupby("site").size().rename("rows").reset_index().to_csv(out / "site_counts.csv", index=False)

    if args.propose_splits:
        sp = propose_splits(df[df["code"] != UNKNOWN], sel["code"].tolist())
        sp.to_csv(out / "split_proposals.csv", index=False)
        summary["best_split"] = sp.iloc[0].to_dict() if len(sp) else None

    (out / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    print(f"\nEspecies seleccionadas: {len(sel)}  ->  {out / 'selected_species.csv'}")


if __name__ == "__main__":
    main()
