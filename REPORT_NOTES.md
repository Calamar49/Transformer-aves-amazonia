# REPORT_NOTES.md

Notas con cifras reales para redactar el informe final. Cada párrafo cita de dónde sale el número (script, archivo en `outputs/`, commit). No se escribe ningún número que no esté medido.

## Sprint 1 — Entorno y cómputo (paso 1.1)

Medido el 27/11/2026 en la máquina de desarrollo del equipo:

- GPU: NVIDIA GeForce RTX 4050 Laptop, 6,141 MiB de VRAM total (driver 610.78, CUDA 13.3). La misma GPU usada en el proyecto anterior del equipo (tumores cerebrales).
- RAM: 15.7 GB totales (1.6 GB libres al momento de medir, por otras aplicaciones abiertas; no es un límite duro).
- Disco: 136 GB libres en la unidad del proyecto (el dataset pesa 2.4 GB, más espacio para checkpoints y espectrogramas cacheados).
- Entorno: `.venv` local con PyTorch + CUDA (cu128), instalado el 27/11/2026.

Con 6 GB de VRAM, AST (86.6 M parámetros) debería entrenar con lotes de 16 y precisión mixta sin problema para E0 y E1; para E2 (fine-tuning completo) medir el pico real de VRAM apenas se corra, y si no alcanza, pasar a Colab/Kaggle o reducir el lote (ver riesgo en `PLAN.md`).

## Pendiente

- EDA (paso 1.2): pendiente de ejecutar `scripts/download_data.py` y `scripts/analyze_annotations.py --propose-splits`.
- Selección de especies y partición (paso 1.3): pendiente.
- Ventanas y espectrogramas (pasos 1.4 y 1.5): pendiente.
