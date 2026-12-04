# REPORT_NOTES.md

Notas con cifras reales para redactar el informe final. Cada párrafo cita de dónde sale el número (script, archivo en `outputs/`, commit). No se escribe ningún número que no esté medido.

## Sprint 1 — Comprensión del negocio

**Problema:** identificar especies de aves de la Amazonía peruana (reserva Inkaterra Amazónica, Madre de Dios) a partir de grabaciones de audio de selva, para apoyar el monitoreo de biodiversidad sin depender de observación humana en campo.

**Objetivo general:** construir un prototipo de sistema inteligente que clasifique ventanas de audio de 5 s en las especies de aves presentes (problema multietiqueta, varias especies pueden cantar a la vez), ajustando por transfer learning un Audio Spectrogram Transformer (AST) preentrenado en AudioSet.

**Objetivos específicos:**
1. Preparar un dataset curado (≥1,000 muestras, partición por sitio) a partir de grabaciones públicas ya anotadas.
2. Comparar cuantitativamente el AST ajustado (fine-tuning parcial y completo) contra el mismo AST sin ajustar (linear probing, backbone congelado) y contra una arquitectura alternativa (EfficientNet-B0, una CNN).
3. Entregar una demo funcional (Gradio) y un análisis honesto de limitaciones (sesgos, privacidad, costo computacional).

**Hipótesis (confirmada con el equipo el 27/11/2026, antes "a confirmar" en `PLAN.md`):** el fine-tuning de un AST preentrenado en AudioSet supera al baseline con backbone congelado (E0) y a una CNN alternativa (E4), medido por cmAP en sitios de prueba no vistos, a costa de mayor VRAM y tiempo de entrenamiento.

**Partes interesadas:** en este contexto académico, el curso (docente, rúbrica EPIS-SIS070) y el equipo; en un escenario real, investigadores de biodiversidad y reservas naturales de Madre de Dios (vínculo con ODS 15, vida de ecosistemas terrestres).

**Restricciones del negocio:** dataset público ya fijo (no se puede pedir más datos ni otras especies), 3.5 semanas de plazo (27/11 al 21/12/2026), GPU de 6 GB VRAM, datos de un solo anotador y un solo sitio/época del año (ver limitaciones en `docs/DATASET.md`).

**Criterio de éxito:** las 3 metas de la rúbrica (accuracy/cmAP, recall por clase, IoU no aplica aquí porque no hay segmentación; en este proyecto se reemplaza por cmAP, AUROC y F1 macro, ver `PLAN.md`) y que E2 (fine-tuning completo) supere claramente a E0 y E4 en la partición de prueba.

## Sprint 1 — Entorno y cómputo (paso 1.1)

Medido el 27/11/2026 en la máquina de desarrollo del equipo:

- GPU: NVIDIA GeForce RTX 4050 Laptop, 6,141 MiB de VRAM total (driver 610.78, CUDA 13.3). La misma GPU usada en el proyecto anterior del equipo (tumores cerebrales).
- RAM: 15.7 GB totales (1.6 GB libres al momento de medir, por otras aplicaciones abiertas; no es un límite duro).
- Disco: 136 GB libres en la unidad del proyecto (el dataset pesa 2.4 GB, más espacio para checkpoints y espectrogramas cacheados).
- Entorno: Python global del equipo (sin entorno virtual, por preferencia explícita del equipo) con PyTorch + CUDA (cu128), instalado el 27/11/2026.

Con 6 GB de VRAM, AST (86.6 M parámetros) debería entrenar con lotes de 16 y precisión mixta sin problema para E0 y E1; para E2 (fine-tuning completo) medir el pico real de VRAM apenas se corra, y si no alcanza, pasar a Colab/Kaggle o reducir el lote (ver riesgo en `PLAN.md`).

Entorno final verificado: `torch` 2.11.0+cu128, `transformers` 5.24.1, `torch.cuda.is_available()` = True, GPU detectada correctamente (NVIDIA GeForce RTX 4050 Laptop GPU).

## Sprint 1 — EDA (paso 1.2)

Ejecutado `scripts/download_data.py --annotations-only` y `scripts/analyze_annotations.py --propose-splits` el 27/11/2026. Las cifras coinciden exactamente con `docs/DATASET.md`: 16,482 filas totales, 14,798 identificadas, 1,684 sin identificar, 21 grabaciones, 7 sitios, 132 especies, 36 con ≥100 llamados, 29 seleccionadas (≥100 llamados y ≥4 sitios).

Cajas largas (>60 s): 299 cajas, 56,610 s en total. Como cota superior sin descontar solapes entre especies, eso equivale al 74.9% de las 21 horas de audio; el porcentaje real de segundos únicos cubiertos es menor porque varias especies cantan a la vez, pero sigue siendo una fracción grande. Decisión pendiente de confirmar con el equipo (ver pregunta en la conversación): etiquetar como positivas todas las ventanas que solapan estas cajas (opción b de `PLAN.md`), en vez de descartarlas o enmascararlas, porque son rachas reales de cantos fusionados (pausas < 5 s), no una sola nota sostenida.

## Sprint 1 — Selección de especies y partición (paso 1.3)

29 especies seleccionadas. Partición por sitio elegida: entrenamiento = S01+S04+S05+S10 (5,819 llamados, 57.1%), validación = S02 (1,681 llamados, 16.5%), prueba = S06+S08 (2,686 llamados, 26.4%). De las 29 especies, 26 tienen llamados en las tres particiones; 3 (Dusky-throated Antshrike, Gray-fronted Dove, Rufous-fronted Antthrush) no tienen llamados en el sitio de validación con ninguna partición candidata probada (límite real del dataset con solo 7 sitios), aunque sí en entrenamiento y en prueba. Detalle completo en `DECISIONS.md` (2026-11-27).

## Sprint 1 — Ventanas y etiquetas (paso 1.4)

Ejecutado `scripts/make_windows.py` el 27/11/2026 (decisión de cajas largas = opción b, confirmada con el usuario). Resultado: **23,748 ventanas** en total (train 17,268 con solape de 2.5 s, validación 2,160, prueba 4,320, sin solape). Las 3 especies sin llamados en validación (`dutant2`, `grfdov1`, `rufant3`) coinciden exactamente con lo anticipado en la decisión de partición (ver `DECISIONS.md`).

Nota: la duración de cada grabación se asumió en 3,600.0 s (documentado en `docs/DATASET.md`, "21 grabaciones FLAC de 1 hora") porque el audio completo todavía se estaba descargando; falta revalidar con la duración real de cada FLAC una vez descargado (puede haber pequeñas variaciones).

**Verificación de calidad:** se comparó el resultado contra una implementación de referencia (bucle explícito, no vectorizado) sobre un archivo completo: 1,439 ventanas × 29 especies = 41,731 combinaciones, **0 diferencias**. Pendiente todavía la revisión auditiva/visual de 10 ventanas con el audio real (parte del "terminado cuando" de este paso), una vez termine la descarga del audio completo.

**Verificación con audio real (una vez terminada la descarga):** las 21 grabaciones miden exactamente 3,600.0 s a 32,000 Hz (coincide con el supuesto usado en `make_windows.py`, no hizo falta regenerar las ventanas). Se revisaron visualmente 10 ventanas de muestra (espectrogramas en `outputs/windows/verificacion_manual/`): una positiva simple muestra bandas tonales claras y repetidas (llamado de `hauthr1`), una positiva con 4 especies muestra varias bandas simultáneas superpuestas (coro del amanecer), y las negativas muestran solo ruido de fondo sin estructura tonal clara (consistente con la limitación ya documentada de llamados débiles sin etiquetar). Validación cruzada adicional: 0 diferencias en 41,731 combinaciones ventana×especie contra una implementación de referencia.

## Sprint 1 — Espectrogramas y dataset (paso 1.5)

`src/data.py`: `VentanasAudioDataset` + `build_dataloader`, usando `ASTFeatureExtractor` de `MIT/ast-finetuned-audioset-10-10-0.4593` (128 bins mel, `max_length` 1024, normalización con media -4.2677393 y desviación 4.5689974 de AudioSet, confirmado contra la configuración real descargada del checkpoint). Prueba con un lote de validación: `input_values` (16, 1024, 128), `labels`/`mask` (16, 29). El espectrograma de ejemplo confirma visualmente que una ventana de 5 s ocupa solo los primeros ~500 fotogramas de los 1024 disponibles; el resto es relleno constante, como anticipaba `PLAN.md`.

## Sprint 1: cerrado (27/11/2026)

Los 5 pasos (1.1 a 1.5) están terminados según los criterios de `PLAN.md`. Ningún modelo se entrenó en este sprint (decisión tomada el 27/11, ver `DECISIONS.md`); el modelado arranca en el Sprint 2 con E0.

## Sprint 2 — E2 (fine-tuning completo), progreso parcial del entrenamiento en Kaggle (GPU T4)

Entrenamiento lanzado el 03/12/2026 (`src/train.py --experimento e2 --usuario cuchuyrrumi`). Velocidad real medida: ~1.3-1.4 s/lote (frente a 15.4 s/lote en la GPU local), ~29 minutos por época. Registro de las primeras épocas (actualizar al terminar):

| Época | train_loss | val_loss | train_cmap | val_cmap | tiempo |
|---|---|---|---|---|---|
| 1 | 0.0928 | 0.2775 | 0.5572 | 0.4012 | 1752.2 s |
| 2 | 0.0590 | 0.2728 | 0.7564 | 0.4226 | 1742.3 s |

`val_cmap` mejora época a época hasta ahora (sin activarse la parada temprana todavía). Pendiente: completar el entrenamiento, correr `scripts/plot_curves.py`, y subir `outputs/results/e2_cuchuyrrumi.csv` + la figura de la curva.

## Pendiente (Sprint 2)

- E0 (baseline, backbone congelado) como primer paso.
- Verificar el multietiqueta en AST con una prueba pequeña antes de entrenar (riesgo ya anotado en `PLAN.md`).
- Probar `pos_weight` o muestreo balanceado por el desbalance de clases.
