"""Analisis de errores (Sprint 3.1), script COMPARTIDO para E0, E1, E2 y E4.

Cada persona lo corre sobre SU PROPIO checkpoint (outputs/checkpoints/{experimento}_{usuario}_mejor.pt,
generado por src/train.py). No se sube el checkpoint a git (pesa demasiado y esta en .gitignore);
se suben solo los CSV y figuras que este script genera en outputs/results/ y outputs/figures/.

Uso:
    python scripts/error_analysis.py --experimento e0 --usuario joseph
    python scripts/error_analysis.py --experimento e2 --usuario cuchuyrrumi

Prueba rapida (sin checkpoint entrenado, solo para validar que el script corre):
    python scripts/error_analysis.py --experimento e0 --usuario joseph --prueba-rapida --sin-checkpoint

Genera, por experimento y usuario:
  outputs/results/error_e{x}_{usuario}_especies.csv       AP por especie + soporte en prueba y en entrenamiento
  outputs/results/error_e{x}_{usuario}_sitios.csv         metricas por sitio de prueba (S06, S08)
  outputs/results/error_e{x}_{usuario}_falsos_positivos.csv  coocurrencia de falsos positivos entre especies
  outputs/figures/error_e{x}_{usuario}_ap_vs_soporte.png  AP de prueba vs. numero de ejemplos de entrenamiento
  outputs/figures/error_e{x}_{usuario}_ejemplos.png       espectrogramas de aciertos y fallos reales
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import build_dataloader, build_feature_extractor, load_config
from src.models import build_model, forward_logits
from src.metrics import ap_by_species, best_threshold_f1_macro, compute_all_metrics


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predecir(experimento, model, loader, device):
    model.eval()
    probs, labels = [], []
    for batch in loader:
        x = batch["input_values"].to(device)
        logits = forward_logits(experimento, model, x)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(batch["labels"].numpy())
    return np.concatenate(labels, axis=0), np.concatenate(probs, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experimento", required=True, choices=["e0", "e1", "e2", "e4"])
    ap.add_argument("--usuario", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n-bloques", type=int, default=None, help="solo para e1, igual que en src/train.py")
    ap.add_argument("--n-ejemplos", type=int, default=6, help="cuantos aciertos y cuantos fallos mostrar")
    ap.add_argument("--prueba-rapida", action="store_true")
    ap.add_argument("--sin-checkpoint", action="store_true",
                     help="usa el modelo recien inicializado (sin cargar checkpoint); solo para probar que el script corre")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fe = build_feature_extractor(cfg)
    species_all = pd.read_parquet("outputs/windows/windows.parquet").filter(like="label_").columns
    species = [c.replace("label_", "") for c in species_all]
    num_labels = len(species)

    val_loader = build_dataloader("val", cfg, fe, shuffle=False)
    test_loader = build_dataloader("test", cfg, fe, shuffle=False)
    df_train = pd.read_parquet("outputs/windows/windows.parquet")
    df_train = df_train[df_train["split"] == "train"]
    soporte_train = {sp: int(df_train[f"label_{sp}"].sum()) for sp in species}

    if args.prueba_rapida:
        from torch.utils.data import Subset
        n_val = min(32, len(val_loader.dataset))
        n_test = min(32, len(test_loader.dataset))
        val_loader = torch.utils.data.DataLoader(Subset(val_loader.dataset, range(n_val)),
                                                  batch_size=cfg["train"]["batch_size"])
        test_loader = torch.utils.data.DataLoader(Subset(test_loader.dataset, range(n_test)),
                                                    batch_size=cfg["train"]["batch_size"])
        print(f"[prueba-rapida] usando {n_val} ventanas de val y {n_test} de prueba")

    kwargs = {"n_bloques": args.n_bloques} if args.experimento == "e1" else {}
    model, _ = build_model(args.experimento, cfg, num_labels, **kwargs)
    model.to(device)

    ruta_checkpoint = Path(f"outputs/checkpoints/{args.experimento}_{args.usuario}_mejor.pt")
    if not args.sin_checkpoint:
        if not ruta_checkpoint.exists():
            print(f"ERROR: no existe {ruta_checkpoint}. Corre primero src/train.py, o usa --sin-checkpoint "
                  f"solo para probar el script (los numeros no sirven).")
            return 1
        model.load_state_dict(torch.load(ruta_checkpoint, map_location=device))
        print(f"Checkpoint cargado: {ruta_checkpoint}")
    else:
        print("AVISO: corriendo SIN checkpoint (modelo recien inicializado). Solo para probar el script.")

    y_true_val, y_prob_val = predecir(args.experimento, model, val_loader, device)
    umbral, _ = best_threshold_f1_macro(y_true_val, y_prob_val)
    y_true_te, y_prob_te = predecir(args.experimento, model, test_loader, device)
    print(f"Umbral (elegido en validacion): {umbral:.2f}")

    Path("outputs/results").mkdir(parents=True, exist_ok=True)
    Path("outputs/figures").mkdir(parents=True, exist_ok=True)
    prefijo = f"error_{args.experimento}_{args.usuario}"

    # --- 1. AP por especie + soporte en prueba y entrenamiento ---
    aps = ap_by_species(y_true_te, y_prob_te, species)
    soporte_test = {sp: int(y_true_te[:, j].sum()) for j, sp in enumerate(species)}
    df_especies = pd.DataFrame({
        "especie": species,
        "ap_prueba": [aps[sp] for sp in species],
        "soporte_prueba": [soporte_test[sp] for sp in species],
        "soporte_entrenamiento": [soporte_train[sp] for sp in species],
    }).sort_values("ap_prueba", ascending=True, na_position="first")
    ruta_especies = Path(f"outputs/results/{prefijo}_especies.csv")
    df_especies.to_csv(ruta_especies, index=False)
    print(f"Guardado: {ruta_especies}")

    # --- 2. Metricas por sitio de prueba ---
    ds_test = test_loader.dataset
    df_test_meta = (ds_test.dataset.df if hasattr(ds_test, "dataset") else ds_test.df).reset_index(drop=True)
    filas_sitio = []
    for sitio in sorted(df_test_meta["site"].unique()):
        idx = df_test_meta.index[df_test_meta["site"] == sitio].to_numpy()
        idx = idx[idx < len(y_true_te)]
        if len(idx) == 0:
            continue
        m = compute_all_metrics(y_true_te[idx], y_prob_te[idx], umbral)
        filas_sitio.append({"sitio": sitio, "n_ventanas": len(idx), **m})
    ruta_sitios = Path(f"outputs/results/{prefijo}_sitios.csv")
    pd.DataFrame(filas_sitio).to_csv(ruta_sitios, index=False)
    print(f"Guardado: {ruta_sitios}")

    # --- 3. Coocurrencia de falsos positivos entre especies ---
    y_pred_te = (y_prob_te >= umbral).astype(int)
    fp = (y_pred_te == 1) & (y_true_te == 0)
    n_especies = len(species)
    matriz = np.zeros((n_especies, n_especies), dtype=int)
    for i in range(n_especies):
        presentes = y_true_te[:, i] == 1
        if presentes.sum() == 0:
            continue
        for j in range(n_especies):
            if i == j:
                continue
            matriz[i, j] = int((presentes & fp[:, j]).sum())
    df_matriz = pd.DataFrame(matriz, index=species, columns=species)
    ruta_matriz = Path(f"outputs/results/{prefijo}_falsos_positivos.csv")
    df_matriz.to_csv(ruta_matriz)
    print(f"Guardado: {ruta_matriz}")

    # --- 4. AP de prueba vs. soporte de entrenamiento ---
    fig, axp = plt.subplots(figsize=(6, 5))
    validas = df_especies["ap_prueba"].notna()
    axp.scatter(df_especies.loc[validas, "soporte_entrenamiento"], df_especies.loc[validas, "ap_prueba"])
    axp.set_xscale("log")
    axp.set_xlabel("ventanas positivas en entrenamiento (escala log)")
    axp.set_ylabel("AP en prueba")
    axp.set_title(f"AP vs. soporte de entrenamiento - {args.experimento}_{args.usuario}")
    plt.tight_layout()
    ruta_fig1 = Path(f"outputs/figures/{prefijo}_ap_vs_soporte.png")
    plt.savefig(ruta_fig1, dpi=110)
    plt.close(fig)
    print(f"Guardado: {ruta_fig1}")

    # --- 5. Ejemplos reales de aciertos y fallos ---
    top1_correcto = np.zeros(len(y_true_te), dtype=bool)
    tiene_positivo = y_true_te.sum(axis=1) > 0
    pred_top1 = y_prob_te.argmax(axis=1)
    top1_correcto[tiene_positivo] = y_true_te[np.arange(len(y_true_te)), pred_top1][tiene_positivo] == 1

    idx_aciertos = np.where(tiene_positivo & top1_correcto)[0]
    idx_fallos = np.where(tiene_positivo & ~top1_correcto)[0]
    rng = np.random.RandomState(cfg["seed"])
    elegidos_ok = rng.choice(idx_aciertos, size=min(args.n_ejemplos, len(idx_aciertos)), replace=False) if len(idx_aciertos) else []
    elegidos_mal = rng.choice(idx_fallos, size=min(args.n_ejemplos, len(idx_fallos)), replace=False) if len(idx_fallos) else []
    elegidos = list(elegidos_ok) + list(elegidos_mal)

    if elegidos:
        n = len(elegidos)
        ncols = min(4, n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.2 * nrows))
        axes = np.atleast_1d(axes).flatten()
        for ax, idx in zip(axes, elegidos):
            muestra = ds_test[int(idx)]
            espectro = muestra["input_values"].numpy().T
            ax.imshow(espectro, origin="lower", aspect="auto", cmap="magma")
            verdaderas = [species[j] for j in range(n_especies) if y_true_te[idx, j] == 1]
            predicha = species[pred_top1[idx]]
            correcto = "ACIERTO" if idx in elegidos_ok else "FALLO"
            fila_meta = df_test_meta.iloc[idx]
            ax.set_title(f"{correcto} | sitio {fila_meta['site']}\nverdad={verdaderas}\npred_top1={predicha}",
                         fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
        for ax in axes[len(elegidos):]:
            ax.axis("off")
        plt.tight_layout()
        ruta_fig2 = Path(f"outputs/figures/{prefijo}_ejemplos.png")
        plt.savefig(ruta_fig2, dpi=110)
        plt.close(fig)
        print(f"Guardado: {ruta_fig2}")
    else:
        print("AVISO: no hay suficientes ventanas con etiqueta positiva para generar ejemplos.")

    print("\nResumen: cmAP prueba =", round(float(np.nanmean(df_especies['ap_prueba'])), 4) if not args.sin_checkpoint else "(no valido, sin checkpoint)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
