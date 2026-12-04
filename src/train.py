"""Script de entrenamiento COMPARTIDO para E0, E1, E2 y E4 (Sprint 2).

Las 4 personas del equipo corren este MISMO script, solo cambiando --experimento.
No se escriben scripts de entrenamiento separados por persona: eso es justo lo que
rompería la comparacion (ver docs/PLAN_SPRINT2_EXPERIMENTOS.md).

Uso:
    python src/train.py --experimento e0 --usuario joseph
    python src/train.py --experimento e1 --usuario frank --n-bloques 4
    python src/train.py --experimento e2 --usuario cuchuyrrumi
    python src/train.py --experimento e4 --usuario brayan

Prueba rapida (pocas ventanas, 1 epoca, para validar que todo corre antes de entrenar en serio):
    python src/train.py --experimento e0 --usuario joseph --prueba-rapida
"""
import argparse
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import build_dataloader, build_feature_extractor, load_config
from src.models import build_model, forward_logits
from src.metrics import compute_all_metrics, best_threshold_f1_macro


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit_corto() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                        cwd=Path(__file__).resolve().parent.parent,
                                        text=True).strip()
    except Exception:
        return "desconocido"


def specaugment(input_values: torch.Tensor, time_mask: int, freq_mask: int) -> torch.Tensor:
    """Mascara de tiempo y de frecuencia (SpecAugment), aplicada solo en entrenamiento.
    input_values: (batch, max_length, num_mel_bins)."""
    x = input_values.clone()
    batch, t_len, f_len = x.shape
    for i in range(batch):
        if time_mask > 0:
            t = random.randint(0, min(time_mask, t_len - 1))
            t0 = random.randint(0, max(1, t_len - t))
            x[i, t0:t0 + t, :] = 0.0
        if freq_mask > 0:
            f = random.randint(0, min(freq_mask, f_len - 1))
            f0 = random.randint(0, max(1, f_len - f))
            x[i, :, f0:f0 + f] = 0.0
    return x


def run_epoch(experimento, model, loader, device, criterion, optimizer=None,
              specaugment_cfg=None, scaler=None, etiqueta=""):
    entrenando = optimizer is not None
    model.train() if entrenando else model.eval()
    total_loss, n_batches = 0.0, 0
    all_probs, all_labels = [], []
    total_lotes = len(loader)
    t0 = time.time()

    for i, batch in enumerate(loader):
        if i == 0 or (i + 1) % 20 == 0 or i + 1 == total_lotes:
            print(f"  [{etiqueta}] lote {i + 1}/{total_lotes}  ({time.time() - t0:.0f}s)", flush=True)
        input_values = batch["input_values"].to(device)
        labels = batch["labels"].to(device)
        mask = batch["mask"].to(device)

        if entrenando and specaugment_cfg is not None:
            input_values = specaugment(input_values, specaugment_cfg["time_mask"], specaugment_cfg["freq_mask"])

        with torch.set_grad_enabled(entrenando):
            with autocast(device_type="cuda" if device.type == "cuda" else "cpu", enabled=scaler is not None):
                logits = forward_logits(experimento, model, input_values)
                loss_elem = criterion(logits, labels)
                loss = (loss_elem * mask).sum() / mask.sum().clamp(min=1.0)

            if entrenando:
                optimizer.zero_grad()
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        total_loss += loss.item()
        n_batches += 1
        all_probs.append(torch.sigmoid(logits).detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())

    y_prob = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    return total_loss / max(n_batches, 1), y_true, y_prob


def medir_latencia_inferencia(experimento, model, loader, device, n_ventanas: int = 20) -> float:
    """Latencia promedio (ms) por ventana individual (batch=1), en la misma GPU/CPU de entrenamiento."""
    model.eval()
    tiempos = []
    it = iter(loader)
    with torch.no_grad():
        for _ in range(n_ventanas):
            try:
                batch = next(it)
            except StopIteration:
                break
            x = batch["input_values"][:1].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            forward_logits(experimento, model, x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            tiempos.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(tiempos)) if tiempos else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experimento", required=True, choices=["e0", "e1", "e2", "e4"])
    ap.add_argument("--usuario", required=True, help="tu nombre, para nombrar el archivo de resultado")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seed", type=int, default=None, help="por defecto usa el de configs/default.yaml")
    ap.add_argument("--n-bloques", type=int, default=None, help="solo para e1, sobreescribe configs/default.yaml")
    ap.add_argument("--epocas", type=int, default=None, help="sobreescribe configs/default.yaml (depuracion)")
    ap.add_argument("--prueba-rapida", action="store_true",
                     help="1 epoca, pocos lotes, para validar que el pipeline corre antes de entrenar en serio")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["seed"]
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}  |  experimento: {args.experimento}  |  semilla: {seed}")

    fe = build_feature_extractor(cfg)
    species = pd.read_parquet("outputs/windows/windows.parquet").filter(like="label_").columns
    species = [c.replace("label_", "") for c in species]
    num_labels = len(species)

    train_loader = build_dataloader("train", cfg, fe)
    val_loader = build_dataloader("val", cfg, fe, shuffle=False)
    test_loader = build_dataloader("test", cfg, fe, shuffle=False)

    if args.prueba_rapida:
        from torch.utils.data import Subset
        n = min(32, len(train_loader.dataset))
        train_loader = torch.utils.data.DataLoader(Subset(train_loader.dataset, range(n)),
                                                    batch_size=cfg["train"]["batch_size"])
        val_loader = torch.utils.data.DataLoader(Subset(val_loader.dataset, range(min(32, len(val_loader.dataset)))),
                                                  batch_size=cfg["train"]["batch_size"])
        test_loader = torch.utils.data.DataLoader(Subset(test_loader.dataset, range(min(32, len(test_loader.dataset)))),
                                                   batch_size=cfg["train"]["batch_size"])
        print(f"[prueba-rapida] usando {n} ventanas de train, "
              f"{len(val_loader.dataset)} de val, {len(test_loader.dataset)} de prueba")

    kwargs = {"n_bloques": args.n_bloques} if args.experimento == "e1" else {}
    model, param_groups = build_model(args.experimento, cfg, num_labels, **kwargs)
    model.to(device)

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg["train"]["weight_decay"])
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    scaler = GradScaler("cuda") if (cfg["train"]["mixed_precision"] and device.type == "cuda") else None

    epocas = args.epocas if args.epocas is not None else (1 if args.prueba_rapida else cfg["train"]["epochs"])
    paciencia = cfg["train"]["early_stopping_patience"]
    especaug = cfg["train"]["specaugment"]

    historial = []
    mejor_val_cmap, sin_mejora = -1.0, 0
    checkpoints_dir = Path("outputs/checkpoints")
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    ruta_mejor = checkpoints_dir / f"{args.experimento}_{args.usuario}_mejor.pt"

    vram_pico_mb = 0.0
    t_inicio_total = time.time()
    for epoca in range(1, epocas + 1):
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        train_loss, y_true_tr, y_prob_tr = run_epoch(
            args.experimento, model, train_loader, device, criterion, optimizer, especaug, scaler,
            etiqueta=f"epoca {epoca} train")
        val_loss, y_true_val, y_prob_val = run_epoch(
            args.experimento, model, val_loader, device, criterion, optimizer=None,
            etiqueta=f"epoca {epoca} val")

        if device.type == "cuda":
            vram_pico_mb = max(vram_pico_mb, torch.cuda.max_memory_allocated() / 1e6)

        umbral, _ = best_threshold_f1_macro(y_true_val, y_prob_val)
        m_tr = compute_all_metrics(y_true_tr, y_prob_tr, umbral)
        m_val = compute_all_metrics(y_true_val, y_prob_val, umbral)
        tiempo_epoca = time.time() - t0

        print(f"Epoca {epoca}/{epocas}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"train_cmap={m_tr['cmap']:.4f}  val_cmap={m_val['cmap']:.4f}  "
              f"({tiempo_epoca:.1f}s, umbral={umbral:.2f})")

        historial.append({"epoca": epoca, "train_loss": train_loss, "val_loss": val_loss,
                           "train_cmap": m_tr["cmap"], "val_cmap": m_val["cmap"],
                           "tiempo_s": tiempo_epoca})

        if m_val["cmap"] > mejor_val_cmap:
            mejor_val_cmap, sin_mejora = m_val["cmap"], 0
            torch.save(model.state_dict(), ruta_mejor)
            mejor_umbral = umbral
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                print(f"Parada temprana en la epoca {epoca} (sin mejora en val_cmap por {paciencia} epocas)")
                break

    tiempo_total = time.time() - t_inicio_total

    model.load_state_dict(torch.load(ruta_mejor))
    _, y_true_val, y_prob_val = run_epoch(args.experimento, model, val_loader, device, criterion,
                                           etiqueta="final val")
    _, y_true_te, y_prob_te = run_epoch(args.experimento, model, test_loader, device, criterion,
                                         etiqueta="final prueba")
    metricas_val = compute_all_metrics(y_true_val, y_prob_val, mejor_umbral)
    metricas_test = compute_all_metrics(y_true_te, y_prob_te, mejor_umbral)
    latencia_ms = medir_latencia_inferencia(args.experimento, model, test_loader, device)
    n_entrenables = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())

    Path("outputs/figures").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(historial).to_csv(f"outputs/figures/{args.experimento}_{args.usuario}_curva.csv", index=False)

    fila = {
        "experimento": args.experimento, "usuario": args.usuario, "semilla": seed,
        "commit": git_commit_corto(), "epocas_corridas": len(historial),
        "parametros_entrenables": n_entrenables, "parametros_totales": n_total,
        "umbral_elegido_en_validacion": mejor_umbral,
        "val_cmap": metricas_val["cmap"], "val_auroc_macro": metricas_val["auroc_macro"],
        "val_f1_macro": metricas_val["f1_macro"], "val_top1": metricas_val["top1"],
        "test_cmap": metricas_test["cmap"], "test_auroc_macro": metricas_test["auroc_macro"],
        "test_f1_macro": metricas_test["f1_macro"], "test_top1": metricas_test["top1"],
        "vram_pico_mb": round(vram_pico_mb, 1), "tiempo_total_s": round(tiempo_total, 1),
        "tiempo_por_epoca_s": round(tiempo_total / max(len(historial), 1), 1),
        "latencia_por_ventana_ms": round(latencia_ms, 2),
        "dispositivo": str(device),
    }
    Path("outputs/results").mkdir(parents=True, exist_ok=True)
    ruta_resultado = Path(f"outputs/results/{args.experimento}_{args.usuario}.csv")
    pd.DataFrame([fila]).to_csv(ruta_resultado, index=False)

    print("\nResultado final (prueba):", {k: v for k, v in fila.items() if k.startswith("test_")})
    print(f"Guardado en: {ruta_resultado}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
