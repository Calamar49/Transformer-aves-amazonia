"""Exporta un checkpoint entrenado (E0/E1/E2/E4) a ONNX, para la demo estatica en
web_demo/ (ver web_demo/README.md). Requiere onnx y onnxscript o el exportador clasico
de torch (dynamo=False, usado aqui para no depender de onnxscript).

Uso:
    python scripts/export_onnx.py --experimento e2 --usuario cuchuyrrumi
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load_config
from src.models import build_model


class _Wrapper(torch.nn.Module):
    def __init__(self, modelo):
        super().__init__()
        self.modelo = modelo

    def forward(self, input_values):
        return self.modelo(input_values=input_values).logits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experimento", required=True, choices=["e0", "e1", "e2", "e4"])
    ap.add_argument("--usuario", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n-bloques", type=int, default=None)
    ap.add_argument("--salida", default=None, help="por defecto outputs/onnx/{experimento}_{usuario}.onnx")
    args = ap.parse_args()

    cfg = load_config(args.config)
    import pandas as pd
    num_labels = len(pd.read_csv("outputs/eda/selected_species.csv"))

    kwargs = {"n_bloques": args.n_bloques} if args.experimento == "e1" else {}
    modelo, _ = build_model(args.experimento, cfg, num_labels, **kwargs)
    ruta_checkpoint = Path(f"outputs/checkpoints/{args.experimento}_{args.usuario}_mejor.pt")
    modelo.load_state_dict(torch.load(ruta_checkpoint, map_location="cpu"))
    modelo.eval()

    envuelto = _Wrapper(modelo)
    dummy = torch.randn(1, 1024, 128, dtype=torch.float32)

    salida = Path(args.salida) if args.salida else Path(f"outputs/onnx/{args.experimento}_{args.usuario}.onnx")
    salida.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        envuelto, dummy, str(salida),
        input_names=["input_values"], output_names=["logits"],
        dynamic_axes={"input_values": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    print(f"Exportado a {salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
