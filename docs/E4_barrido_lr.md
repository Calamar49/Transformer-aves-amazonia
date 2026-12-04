# E4: búsqueda de learning rate (aporte de Brayan)

Script: `scripts/e4_barrido_lr.py`. Resultados: `outputs/results/hparam_e4/`. Decisión y limitaciones: ver la entrada del 2026-12-04 en `DECISIONS.md`.

## Para qué sirve

El `lr_backbone` de `configs/default.yaml` (2e-5) está pensado para el AST. E4 usa EfficientNet-B0, una CNN preentrenada en ImageNet, que suele necesitar un learning rate mayor. El script prueba otros valores sin tocar la configuración compartida ni los resultados del equipo.

## Qué hace

1. Por cada learning rate crea una copia de `configs/default.yaml` en `outputs/results/hparam_e4/config_lr<valor>.yaml` y cambia solo `train.lr_backbone`.
2. Lanza `python -m src.train --experimento e4 --usuario brayan_lr<valor> --config <copia>`.
3. Mueve el CSV de resultados y el de la curva a `outputs/results/hparam_e4/`. Es una subcarpeta para que `scripts/merge_results.py` (que lee solo `outputs/results/*.csv`) no las mezcle con la tabla principal.
4. Escribe `resumen.csv` comparando todas las corridas, incluida la base (2e-5), en la misma época. Ordena por `val_cmap`: el learning rate se elige por validación, nunca por prueba.

## Cómo reproducirlo

Requisitos: haber generado `outputs/windows/windows.parquet` (ver el README) y tener el entorno con torch CUDA.

```bash
python scripts/e4_barrido_lr.py --lrs 3e-4 1e-3 --epocas 3   # el barrido que se corrió (unos 27 min en una RTX 3050 de 6 GB)
python scripts/e4_barrido_lr.py --lrs 1e-4 3e-4 1e-3         # versión completa (15 épocas por valor, unas 3.3 h)
python scripts/e4_barrido_lr.py --prueba-rapida              # solo comprueba que corre (1 época, 32 ventanas)
python scripts/e4_barrido_lr.py --solo-resumen               # regenera resumen.csv sin entrenar
```

Después de una corrida con `--prueba-rapida` hay que borrar sus archivos de `outputs/results/hparam_e4/`, porque dejan un resultado de 1 época que distorsiona la comparación.

## Resultado

Ver la tabla de `DECISIONS.md`. En resumen, con 3 épocas, 3e-4 supera en validación y en prueba a la corrida base de 15 épocas con 2e-5.

## Limitaciones

Una sola semilla, solo dos valores y 3 épocas por corrida; la comparación a la misma época favorece a los learning rates altos. Un siguiente paso sería una corrida completa de 15 épocas con el mejor valor.
