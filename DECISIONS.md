# DECISIONS.md

Registro de decisiones del proyecto: qué se decidió, por qué, qué alternativas se consideraron y cuándo. Una entrada nueva por decisión, no se borran las anteriores.

## 2026-12-03: E2 entrenado en Kaggle (GPU Tesla T4), velocidad y VRAM medidas

**Qué:** se lanzó el mismo `src/train.py --experimento e2 --usuario cuchuyrrumi` en un notebook de Kaggle (GPU Tesla T4, cuenta verificada con teléfono para habilitar el acelerador). El dataset y `windows.parquet` se regeneraron en Kaggle y se verificaron idénticos a los locales comparando el contenido (suma de cada columna `label_*`/`mask_*` y la primera fila; el hash del archivo difería solo por la versión de pandas/pyarrow, no por los datos).
**Velocidad medida:** ~1.2-1.3 s/lote (lote 1 a los 15s, lote 20 a los 40s, lote 100 a los 145s), frente a 15.4 s/lote en la RTX 4050 Laptop local: **~12 veces más rápido**.
**VRAM:** 8.8 GiB usados de 15 GiB disponibles (~59%), frente al 92% de VRAM usada en la GPU local de 6 GB. Confirma que el cuello de botella local era la memoria, no solo el cómputo.
**Evidencia:** capturas en `docs/evidencia_sprint2/e2_kaggle/` (GPU confirmada, entrenamiento avanzando por lotes, panel de la sesión de Kaggle con 99% de uso de GPU).
**Quién:** Cuchuyrrumi, 03/12/2026.

## 2026-12-03: Entrenamiento local de E2 descartado por costo computacional, se mueve a la nube

**Qué:** se lanzó `python -m src.train --experimento e2 --usuario cuchuyrrumi` en la máquina de desarrollo del equipo (GPU RTX 4050 Laptop, 6 GB VRAM), con la configuración fija de `configs/default.yaml` (lote 16, AdamW, precisión mixta, SpecAugment). Se midió el tiempo real de los primeros lotes: lote 1 a los 2 s, lote 20 a los 295 s (19 lotes en 293 s, **15.4 s por lote** en promedio). Memoria usada: 5,639 MiB de los 6,141 MiB disponibles (92%).
**Cálculo:** 1,079 lotes de entrenamiento por época × 15.4 s ≈ **4.6 horas solo para la fase de entrenamiento de UNA época** (sin contar validación). Con hasta 15 épocas posibles (parada temprana con paciencia 3), el entrenamiento completo habría tardado entre 1 y 3 días en esta GPU. Se detuvo el entrenamiento antes de la época 1 para no desperdiciar más tiempo.
**Por qué pasa esto:** a diferencia de E0 (solo entrena la cabeza, pocos parámetros) y E4 (EfficientNet-B0 es mucho más chico, ~4M parámetros), E2 hace retropropagación completa por los 86.2M parámetros del AST (12 bloques de atención), con una GPU de laptop de 6 GB que ya usa el 92% de su VRAM disponible en ese proceso.
**Decisión:** mover el entrenamiento de E2 a la nube (GPU gratuita), tal como ya preveía el riesgo "Sin GPU suficiente" de `PLAN.md`. Se evaluaron Colab y Kaggle; se eligió **Kaggle** porque su modo "Save & Run All" corre el notebook como trabajo en segundo plano en los servidores de Kaggle, sin depender de mantener el navegador abierto (Colab gratuito se desconecta con la pestaña inactiva). El mismo `src/train.py` se usa sin cambios, solo corre en otra máquina.
**Nota para el informe:** esta medición en sí misma es evidencia real y aprovechable para el criterio AG-C083 (requerimientos computacionales): demuestra concretamente por qué el fine-tuning completo de un Transformer de 86M de parámetros excede lo que permite una GPU de laptop de 6 GB, justificando el uso de Kaggle para este experimento específico.
**Quién:** Cuchuyrrumi, 03/12/2026.

## 2026-12-03: Multietiqueta en AST confirmado, no hace falta pérdida propia

**Qué:** se verificó que `ASTForAudioClassification` con `config.problem_type = "multi_label_classification"` calcula la pérdida como `BCEWithLogitsLoss()(logits, labels)` (confirmado leyendo el código fuente de `ForSequenceClassificationLoss` en la librería `transformers`, y con una prueba sintética: logits (4, 29), loss = 0.7142, no es NaN, coincide exactamente con `BCEWithLogitsLoss` calculado a mano por fuera).
**Por qué importa:** `PLAN.md` anotaba este punto como riesgo ("la documentación de HF no detalla el multietiqueta en AST: verifícalo con una prueba pequeña"). Queda resuelto: no se necesita escribir una función de pérdida propia.
**Nota sobre la máscara:** como la decisión de cajas largas (27/11/2026) fue etiquetar siempre, la columna `mask_*` de `windows.parquet` es todo 1.0 por ahora, así que `BCEWithLogitsLoss` simple (sin ponderar) es exactamente equivalente a una versión con máscara. Si en el futuro se decide enmascarar alguna especie/ventana, ahí sí habría que reemplazar esto por `BCEWithLogitsLoss(reduction="none")` multiplicado por la máscara.
**Quién:** verificado el 03/12/2026, antes de que el equipo empiece a entrenar E0/E1/E2/E4.

## 2026-11-27: E0 se mueve al Sprint 2

**Qué:** el baseline E0 (AST con backbone congelado, linear probing) se entrena como primer paso del Sprint 2, no del Sprint 1.
**Por qué:** mantener el Sprint 1 limpio como "comprensión del negocio y de los datos + preparación de los datos" (CRISP-ML(Q)), sin ningún modelo entrenado todavía, igual que el proyecto anterior del equipo (tumores cerebrales).
**Alternativas consideradas:** dejar E0 en el Sprint 1 como estaba en el plan original (es barato de entrenar, backbone congelado). Se descartó por consistencia metodológica entre proyectos del equipo.
**Quién:** definido con el usuario en sesión de planificación.

## 2026-11-27: Arquitectura para E4 (arquitectura alternativa)

**Qué:** EfficientNet-B0 preentrenado en ImageNet (`torchvision.models.efficientnet_b0`, pesos `IMAGENET1K_V1`), sobre el espectrograma log-mel duplicado a 3 canales (para reusar los pesos preentrenados sin modificar la primera capa).
**Por qué:** (1) conexión directa con la literatura ya citada (BirdSet compara EfficientNet, ConvNext y AST sobre este mismo dataset como prueba "PER"); (2) implementación simple con `torchvision`, sin dependencias nuevas; (3) mantiene "transfer learning" como punto en común con E0/E1/E2, aislando la arquitectura (Transformer vs. CNN) como la única variable que cambia frente a E2.
**Alternativas consideradas:** PANNs CNN14 (preentrenado en AudioSet, no en ImageNet) sería metodológicamente más limpio (mismo dominio de preentrenamiento), pero requiere un paquete externo (`panns-inference`) fuera de Hugging Face, más riesgo de tiempo en 3.5 semanas. Se deja como posible trabajo futuro o extra si sobra tiempo en el Sprint 2.
**Quién:** definido con el usuario en sesión de planificación.

## 2026-11-27: Manejo de cajas largas (>60 s)

**Qué:** opción (b) de `PLAN.md`: las ventanas que solapan una caja larga (>60 s) se etiquetan como positivas igual que con cualquier otra caja, con la misma regla de solape (>= min(1.0 s, 0.5 × duración de la caja)). No se enmascaran ni se descartan.
**Por qué:** las 299 cajas largas suman 56,610 s, hasta 74.9% de las 21 horas de audio como cota superior sin descontar solapes entre especies (real medible menor, por el canto simultáneo de varias especies). Descartar esas ventanas (opción c) habría eliminado una fracción enorme del dataset. Enmascararlas (opción a) habría reducido mucho la señal de entrenamiento justo para las especies con rachas de canto largas. Según `docs/DATASET.md`, estas cajas son llamados consecutivos de la misma especie fusionados cuando las pausas eran < 5 s, es decir, rachas reales de canto, no una sola nota sostenida con silencio alrededor: el ruido de etiqueta que introduce la opción (b) es leve.
**Quién:** confirmado con el usuario el 27/11/2026.

## 2026-11-27: Partición por sitio elegida

**Qué:** train = S01+S04+S05+S10, validación = S02, prueba = S06+S08. Fijado en `configs/default.yaml` y `outputs/eda/splits.json`.
**Por qué:** de las particiones candidatas en `outputs/eda/split_proposals.csv` (generadas con `scripts/analyze_annotations.py --propose-splits`), es la que más especies cubre en las tres particiones (26 de 29) y da una proporción razonable (57.1% / 16.5% / 26.4%).
**Limitación aceptada:** 3 de las 29 especies seleccionadas (`dutant2` Dusky-throated Antshrike, `grfdov1` Gray-fronted Dove, `rufant3` Rufous-fronted Antthrush) no tienen llamados en el sitio de validación con esta partición, aunque sí en entrenamiento y en prueba. Con solo 7 sitios disponibles, ninguna partición candidata logra cubrir las 29 especies en las tres particiones a la vez (es un límite real del dataset, no un error del script: se verificó explícitamente probando el umbral más laxo posible, 1 solo llamado por partición). Estas 3 especies solo se podrán evaluar en el conjunto de prueba, no en validación; se declara como limitación en el informe (ya anticipado en `docs/DATASET.md`, punto 6).
**Alternativas consideradas:** particiones con más sitios en test para mejorar su cobertura, a costa de menos sitios en entrenamiento; se descartaron porque el entrenamiento ya es el conjunto más pequeño en número de sitios (7 en total) y reducirlo más arriesga el aprendizaje de las especies menos frecuentes.
**Quién:** decisión técnica tomada en la ejecución del Sprint 1 (paso 1.3), documentada para que el equipo la revise.

## 2026-11-27: Entorno de cómputo

**Qué:** instalación directa en el Python global del equipo (sin entorno virtual), con PyTorch + CUDA (cu128).
**Por qué:** hay GPU disponible (NVIDIA RTX 4050 Laptop, 6 GB VRAM), ver `REPORT_NOTES.md` para el detalle de hardware medido. Se probó primero con un `.venv` local, pero el usuario pidió explícitamente eliminarlo y trabajar con el Python global, igual que en el proyecto anterior del equipo, para que todo el avance sea visible directamente sin necesitar activar un entorno.
**Problema encontrado y resuelto:** instalar el resto de `requirements.txt` (transformers, accelerate, etc.) después de torch hizo que pip reinstalara una versión CPU-only de PyTorch, sobrescribiendo la de CUDA. Se resolvió reinstalando torch/torchaudio con `--index-url .../cu128` al final (ver nota en `CLAUDE.md`, regla 7).
**Alternativas consideradas:** Colab/Kaggle si la VRAM de 6 GB no alcanza para AST con lotes de 16-32 y precisión mixta; se decidirá al medir el pico real de VRAM en el Sprint 2 (E0).
**Quién:** definido con el usuario en sesión de planificación.
