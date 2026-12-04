#!/usr/bin/env python3
"""Genera las curvas de aprendizaje (perdida y cmAP, entrenamiento vs. validacion) a partir
de outputs/figures/<experimento>_<usuario>_curva.csv (lo guarda src/train.py en cada corrida).

Uso:
    python scripts/plot_curves.py e2_cuchuyrrumi
    python scripts/plot_curves.py --todos   # una figura por cada *_curva.csv que encuentre
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DIR = Path("outputs/figures")


def graficar(nombre: str) -> Path:
    csv = DIR / f"{nombre}_curva.csv"
    if not csv.exists():
        raise FileNotFoundError(f"No existe {csv}")
    df = pd.read_csv(csv)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(df["epoca"], df["train_loss"], marker="o", label="entrenamiento")
    ax1.plot(df["epoca"], df["val_loss"], marker="o", label="validacion")
    ax1.set_xlabel("epoca")
    ax1.set_ylabel("perdida (BCEWithLogitsLoss)")
    ax1.set_title(f"Perdida por epoca - {nombre}")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(df["epoca"], df["train_cmap"], marker="o", label="entrenamiento")
    ax2.plot(df["epoca"], df["val_cmap"], marker="o", label="validacion")
    ax2.set_xlabel("epoca")
    ax2.set_ylabel("cmAP")
    ax2.set_title(f"cmAP por epoca - {nombre}")
    ax2.legend()
    ax2.grid(alpha=0.3)

    # Diagnostico automatico simple: ¿la perdida de entrenamiento sigue bajando mientras la de
    # validacion sube? Eso es la firma clasica de sobreajuste.
    if len(df) >= 3:
        ultimo_tramo = df.tail(3)
        tr_baja = ultimo_tramo["train_loss"].iloc[-1] < ultimo_tramo["train_loss"].iloc[0]
        val_sube = ultimo_tramo["val_loss"].iloc[-1] > ultimo_tramo["val_loss"].iloc[0]
        if tr_baja and val_sube:
            diag = "posible sobreajuste en las ultimas epocas (perdida de entren. baja, la de val. sube)"
        elif ultimo_tramo["val_cmap"].std() < 0.01:
            diag = "val_cmap estancado: posible subajuste o que ya convergio"
        else:
            diag = "sin señal clara de sobreajuste/subajuste en las ultimas 3 epocas"
        fig.suptitle(diag, fontsize=9, color="dimgray")

    fig.tight_layout()
    out = DIR / f"{nombre}_curvas.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"Guardado: {out}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("nombre", nargs="?", help="ej. e2_cuchuyrrumi (sin '_curva.csv')")
    ap.add_argument("--todos", action="store_true")
    args = ap.parse_args()

    if args.todos:
        encontrados = sorted(DIR.glob("*_curva.csv"))
        if not encontrados:
            print("No hay archivos *_curva.csv en outputs/figures/", file=sys.stderr)
            return 1
        for f in encontrados:
            graficar(f.stem.replace("_curva", ""))
        return 0

    if not args.nombre:
        print("Falta el nombre, ej.: python scripts/plot_curves.py e2_cuchuyrrumi", file=sys.stderr)
        return 1
    graficar(args.nombre)
    return 0


if __name__ == "__main__":
    sys.exit(main())
