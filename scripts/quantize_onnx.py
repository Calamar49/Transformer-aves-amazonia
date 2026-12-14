"""Cuantiza a INT8 (solo las capas MatMul) el ONNX exportado por export_onnx.py, para
acelerar la carga en el navegador en web_demo/ (ver web_demo/README.md).

Se probaron antes dos alternativas y fallaron:
- quantize_dynamic con formato QOperator (todas las capas): genera el operador
  ConvInteger, que onnxruntime-web (backend wasm) no implementa.
- quantize_static con formato QDQ (pesos y activaciones): corre en el navegador, pero
  la calibracion con pocas muestras degrada demasiado la precision del transformer
  (diferencia de probabilidad hasta 0.97 frente al modelo original).

La solucion que funciona: cuantizar dinamicamente solo los nodos MatMul (son el grueso
de los parametros del transformer) y dejar Conv y Gemm en fp32. Asi no aparece
ConvInteger, y la precision se mantiene cercana al original (diferencia de probabilidad
maxima ~0.12, media ~0.04, en una muestra de ventanas reales de prueba).

Uso:
    python scripts/quantize_onnx.py --entrada outputs/onnx/e2_ast.onnx --salida outputs/onnx/e2_ast_matmul_int8.onnx
"""
import argparse

from onnxruntime.quantization import QuantType, quantize_dynamic


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", required=True, help="ONNX fp32 de entrada")
    ap.add_argument("--salida", required=True, help="ONNX int8 de salida")
    args = ap.parse_args()

    quantize_dynamic(
        args.entrada,
        args.salida,
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QInt8,
    )
    print(f"Cuantizado a {args.salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
