"""Construccion de modelos para E0, E1, E2 y E4, con la misma interfaz para los 4:
build_model(experimento, num_labels, cfg) -> (model, param_groups, forward_fn)

- model: nn.Module
- param_groups: lista de dicts para el optimizador (cada uno con su propio lr)
- forward_fn(model, input_values) -> logits (batch, num_labels), para que E4 (que recibe el
  espectrograma distinto a E0/E1/E2) use la misma firma en el bucle de entrenamiento.
"""
import torch
import torch.nn as nn
from transformers import ASTConfig, ASTForAudioClassification


def _ast_model(cfg: dict, num_labels: int) -> ASTForAudioClassification:
    checkpoint = cfg["model"]["ast_checkpoint"]
    ast_cfg = ASTConfig.from_pretrained(checkpoint, num_labels=num_labels,
                                        problem_type="multi_label_classification")
    return ASTForAudioClassification.from_pretrained(checkpoint, config=ast_cfg,
                                                      ignore_mismatched_sizes=True)


def _ast_param_groups(model: ASTForAudioClassification, lr_backbone: float, lr_head: float):
    head_params = list(model.classifier.parameters())
    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("classifier.")]
    return [
        {"params": [p for p in backbone_params if p.requires_grad], "lr": lr_backbone},
        {"params": head_params, "lr": lr_head},
    ]


def build_e0(cfg: dict, num_labels: int):
    """Baseline: backbone congelado, solo se entrena la cabeza nueva (linear probing)."""
    model = _ast_model(cfg, num_labels)
    for name, p in model.named_parameters():
        if not name.startswith("classifier."):
            p.requires_grad = False
    param_groups = _ast_param_groups(model, lr_backbone=0.0, lr_head=cfg["train"]["lr_head"])
    # con lr_backbone=0 y requires_grad=False en el backbone, ese grupo queda vacio: se filtra
    param_groups = [g for g in param_groups if len(g["params"]) > 0]
    return model, param_groups


def build_e1(cfg: dict, num_labels: int, n_bloques: int | None = None):
    """Fine-tuning parcial: cabeza + ultimos N bloques del backbone (configs/default.yaml,
    experimentos.e1.n_bloques_descongelados por defecto)."""
    model = _ast_model(cfg, num_labels)
    n = n_bloques if n_bloques is not None else cfg["experimentos"]["e1"]["n_bloques_descongelados"]
    total_bloques = len(model.audio_spectrogram_transformer.layers)
    descongelar_desde = total_bloques - n
    for name, p in model.named_parameters():
        if name.startswith("classifier."):
            continue
        if name.startswith("audio_spectrogram_transformer.layers."):
            idx = int(name.split(".")[2])
            p.requires_grad = idx >= descongelar_desde
        else:
            p.requires_grad = False  # embeddings y layernorm final quedan congelados
    param_groups = _ast_param_groups(model, cfg["train"]["lr_backbone"], cfg["train"]["lr_head"])
    param_groups = [g for g in param_groups if len(g["params"]) > 0]
    return model, param_groups


def build_e2(cfg: dict, num_labels: int):
    """Fine-tuning completo: todo el backbone + la cabeza, con lr baja en el backbone."""
    model = _ast_model(cfg, num_labels)
    for p in model.parameters():
        p.requires_grad = True
    param_groups = _ast_param_groups(model, cfg["train"]["lr_backbone"], cfg["train"]["lr_head"])
    return model, param_groups


class EfficientNetB0Multietiqueta(nn.Module):
    """E4: arquitectura alternativa (CNN, no Transformer). Recibe el mismo espectrograma
    log-mel (batch, max_length, num_mel_bins) que los modelos AST, lo duplica a 3 canales
    (DECISIONS.md, 2026-11-27) y lo pasa por EfficientNet-B0 preentrenado en ImageNet."""

    def __init__(self, num_labels: int, pesos: str = "IMAGENET1K_V1"):
        super().__init__()
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        weights = EfficientNet_B0_Weights[pesos] if pesos else None
        self.backbone = efficientnet_b0(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier[1] = nn.Linear(in_features, num_labels)

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        # (batch, max_length, num_mel_bins) -> (batch, 1, max_length, num_mel_bins) -> 3 canales
        x = input_values.unsqueeze(1).repeat(1, 3, 1, 1)
        return self.backbone(x)


def build_e4(cfg: dict, num_labels: int):
    pesos = cfg["model"]["cnn_alternativo"]["pesos"]
    model = EfficientNetB0Multietiqueta(num_labels, pesos=pesos)
    # una sola tasa de aprendizaje: no hay backbone "congelado" separado en E4 (ver PLAN_SPRINT2_EXPERIMENTOS.md)
    param_groups = [{"params": model.parameters(), "lr": cfg["train"]["lr_backbone"]}]
    return model, param_groups


BUILDERS = {"e0": build_e0, "e1": build_e1, "e2": build_e2, "e4": build_e4}


def build_model(experimento: str, cfg: dict, num_labels: int, **kwargs):
    if experimento not in BUILDERS:
        raise ValueError(f"experimento desconocido: {experimento!r} (usar e0, e1, e2 o e4)")
    return BUILDERS[experimento](cfg, num_labels, **kwargs) if experimento == "e1" \
        else BUILDERS[experimento](cfg, num_labels)


def forward_logits(experimento: str, model: nn.Module, input_values: torch.Tensor) -> torch.Tensor:
    """Firma unica para el bucle de entrenamiento, sin importar si el modelo es AST o la CNN."""
    if experimento == "e4":
        return model(input_values)
    return model(input_values=input_values).logits
