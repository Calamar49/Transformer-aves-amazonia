#!/usr/bin/env python3
"""Busqueda de learning rate para E4 (EfficientNet-B0), aporte individual de Brayan.

Por que existe: el lr_backbone de configs/default.yaml (2e-5) esta pensado para el AST
(fine-tuning de un Transformer). Una CNN preentrenada en ImageNet suele pedir un lr mayor,
y la rubrica (criterio 9) pide una busqueda de hiperparametros documentada.

Que hace, sin tocar nada de lo que ya hizo el equipo:
  1. Para cada lr crea una copia de la configuracion en outputs/results/hparam_e4/ y solo cambia
     train.lr_backbone (todo lo demas, incluida la semilla, queda igual que en default.yaml).
  2. Lanza `python -m src.train --experimento e4 --usuario brayan_lr<tag> --config <copia>`.
  3. Mueve el CSV de resultados y la curva a outputs/results/hparam_e4/ (subcarpeta: asi
     scripts/merge_results.py, que lee solo outputs/results/*.csv, no mezcla estas corridas
     con la tabla principal del equipo).
  4. Escribe outputs/results/hparam_e4/resumen.csv con una fila por lr, ordenada por val_cmap.
     El lr se elige por validacion, nunca por prueba (evita fuga de datos).

Uso:
    python scripts/e4_barrido_lr.py                       # lrs por defecto: 1e-4, 3e-4, 1e-3
    python scripts/e4_barrido_lr.py --lrs 1e-4 5e-4
    python scripts/e4_barrido_lr.py --prueba-rapida       # comprueba que todo corre (1 epoca, 32 ventanas)
    python scripts/e4_barrido_lr.py --solo-resumen        # solo regenera resumen.csv
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

SALIDA = Path("outputs/results/hparam_e4")
CONFIG_BASE = Path("configs/default.yaml")
LR_BASE = 2.0e-5  # el de default.yaml; su corrida es outputs/results/e4_brayan.csv


def etiqueta(lr: float) -> str:
    """1e-4 -> 'lr1e-04', para nombres de archivo."""
    return f"lr{lr:.0e}".replace("+", "")


def correr(lr: float, prueba_rapida: bool, epocas: int | None) -> None:
    tag = etiqueta(lr)
    usuario = f"brayan_{tag}"
    with open(CONFIG_BASE, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["train"]["lr_backbone"] = lr
    ruta_cfg = SALIDA / f"config_{tag}.yaml"
    with open(ruta_cfg, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    cmd = [sys.executable, "-u", "-m", "src.train", "--experimento", "e4",
           "--usuario", usuario, "--config", str(ruta_cfg)]
    if prueba_rapida:
        cmd.append("--prueba-rapida")
    if epocas is not None:
        cmd += ["--epocas", str(epocas)]
    print(f"\n=== lr_backbone = {lr:g}  ->  {usuario} ===", flush=True)
    subprocess.run(cmd, check=True)

    # train.py escribe en outputs/results y outputs/figures; los movemos a la subcarpeta.
    res = Path(f"outputs/results/e4_{usuario}.csv")
    curva = Path(f"outputs/figures/e4_{usuario}_curva.csv")
    shutil.move(str(res), SALIDA / res.name)
    shutil.move(str(curva), SALIDA / curva.name)


def resumen() -> None:
    """Tabla comparativa. Las corridas cortas del barrido se comparan con la corrida base
    (15 epocas) en la MISMA epoca: val_cmap_epN = val_cmap de la curva en la epoca N,
    donde N es la cantidad de epocas de la corrida mas corta."""
    corridas = []  # (lr, resultados, curva)
    base = Path("outputs/results/e4_brayan.csv")
    if base.exists():
        corridas.append((LR_BASE, pd.read_csv(base), pd.read_csv("outputs/figures/e4_brayan_curva.csv")))
    for f in sorted(SALIDA.glob("e4_brayan_lr*.csv")):
        if f.name.endswith("_curva.csv"):
            continue
        tag = f.stem.split("brayan_")[1]
        cfg = yaml.safe_load(open(SALIDA / f"config_{tag}.yaml", encoding="utf-8"))
        corridas.append((cfg["train"]["lr_backbone"], pd.read_csv(f), pd.read_csv(SALIDA / f"{f.stem}_curva.csv")))
    if not corridas:
        print("No hay resultados todavia.")
        return
    n = min(len(c) for _, _, c in corridas)  # epocas comunes
    filas = []
    for lr, r, c in corridas:
        fila = r.iloc[0]
        filas.append({"lr_backbone": lr, "usuario": fila["usuario"], "epocas_corridas": fila["epocas_corridas"],
                      f"val_cmap_ep{n}": c.loc[c["epoca"] == n, "val_cmap"].iloc[0],
                      "val_cmap_mejor": c["val_cmap"].max(),
                      "test_cmap": fila["test_cmap"], "test_auroc_macro": fila["test_auroc_macro"],
                      "test_f1_macro": fila["test_f1_macro"], "test_top1": fila["test_top1"],
                      "tiempo_total_s": fila["tiempo_total_s"]})
    t = pd.DataFrame(filas).sort_values(f"val_cmap_ep{n}", ascending=False).reset_index(drop=True)
    t.to_csv(SALIDA / "resumen.csv", index=False)
    print(f"\nResumen (ordenado por val_cmap en la epoca {n}; el lr se elige por validacion, no por prueba):")
    print(t.to_string())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lrs", nargs="+", type=float, default=[1e-4, 3e-4, 1e-3])
    ap.add_argument("--epocas", type=int, default=None,
                    help="epocas por corrida (por defecto las de default.yaml). Con pocas epocas el barrido "
                         "es mas barato pero favorece a los lr altos, que convergen mas rapido")
    ap.add_argument("--prueba-rapida", action="store_true")
    ap.add_argument("--solo-resumen", action="store_true")
    args = ap.parse_args()

    SALIDA.mkdir(parents=True, exist_ok=True)
    if not args.solo_resumen:
        for lr in args.lrs:
            correr(lr, args.prueba_rapida, args.epocas)
    resumen()
    return 0


if __name__ == "__main__":
    sys.exit(main())
