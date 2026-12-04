#!/usr/bin/env python3
"""Combina outputs/results/*.csv (uno por persona/experimento) en un solo outputs/results.csv,
que es el formato que pide PLAN.md: una fila por experimento y semilla.

Uso:
    python scripts/merge_results.py
"""
import sys
from pathlib import Path

import pandas as pd

IN_DIR = Path("outputs/results")
OUT = Path("outputs/results.csv")


def main() -> int:
    archivos = sorted(IN_DIR.glob("*.csv"))
    if not archivos:
        print(f"No hay archivos en {IN_DIR}. Cada persona debe correr src/train.py primero.", file=sys.stderr)
        return 1
    filas = [pd.read_csv(f) for f in archivos]
    tabla = pd.concat(filas, ignore_index=True)
    tabla = tabla.sort_values(["experimento", "semilla"]).reset_index(drop=True)
    tabla.to_csv(OUT, index=False)
    print(f"Combinados {len(archivos)} archivos -> {OUT} ({len(tabla)} filas)")
    print(tabla[["experimento", "usuario", "semilla", "test_cmap", "test_auroc_macro",
                 "parametros_entrenables", "vram_pico_mb", "tiempo_por_epoca_s"]].to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
