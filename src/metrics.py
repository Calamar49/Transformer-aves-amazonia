"""Metricas compartidas para los 4 experimentos (E0, E1, E2, E4).

Todas las personas del equipo deben usar este modulo para calcular metricas, no
reimplementarlas: es la unica forma de que los 4 resultados sean comparables entre si.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score


def cmap_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """cmAP: media de AP (average precision) por clase. Ignora clases sin ningun positivo
    en y_true (no se puede calcular AP sin positivos; se excluyen del promedio, no se ponen en 0)."""
    aps = []
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() == 0:
            continue
        aps.append(average_precision_score(y_true[:, j], y_prob[:, j]))
    return float(np.mean(aps)) if aps else float("nan")


def auroc_macro_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    aucs = []
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() == 0 or y_true[:, j].sum() == y_true.shape[0]:
            continue  # AUROC no esta definido con una sola clase presente
        aucs.append(roc_auc_score(y_true[:, j], y_prob[:, j]))
    return float(np.mean(aucs)) if aucs else float("nan")


def best_threshold_f1_macro(y_true_val: np.ndarray, y_prob_val: np.ndarray,
                             thresholds=np.arange(0.05, 0.95, 0.05)) -> tuple[float, float]:
    """Elige el umbral (uno solo, global) que maximiza el F1 macro EN VALIDACION.
    Nunca se elige con datos de prueba (regla 8 de CLAUDE.md: no elegir umbrales con prueba)."""
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        f1 = f1_score(y_true_val, (y_prob_val >= t).astype(int), average="macro", zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t, best_f1


def f1_macro_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> float:
    return float(f1_score(y_true, (y_prob >= threshold).astype(int), average="macro", zero_division=0))


def top1_accuracy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Top-1: la especie con mayor probabilidad predicha es una de las especies realmente
    positivas en esa ventana. Ventanas sin ninguna especie positiva se excluyen (no hay acierto
    posible que medir)."""
    has_positive = y_true.sum(axis=1) > 0
    if not has_positive.any():
        return float("nan")
    yt, yp = y_true[has_positive], y_prob[has_positive]
    pred_top1 = yp.argmax(axis=1)
    correct = yt[np.arange(len(yt)), pred_top1] == 1
    return float(correct.mean())


def ap_by_species(y_true: np.ndarray, y_prob: np.ndarray, species: list[str]) -> dict:
    out = {}
    for j, sp in enumerate(species):
        if y_true[:, j].sum() == 0:
            out[sp] = None
            continue
        out[sp] = float(average_precision_score(y_true[:, j], y_prob[:, j]))
    return out


def compute_all_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Paquete completo de metricas sobre una particion ya evaluada (val o prueba)."""
    return {
        "cmap": cmap_score(y_true, y_prob),
        "auroc_macro": auroc_macro_score(y_true, y_prob),
        "f1_macro": f1_macro_at_threshold(y_true, y_prob, threshold),
        "top1": top1_accuracy(y_true, y_prob),
    }
