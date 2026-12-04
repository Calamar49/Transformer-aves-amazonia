# DECISIONS.md

Registro de decisiones del proyecto: qué se decidió, por qué, qué alternativas se consideraron y cuándo. Una entrada nueva por decisión, no se borran las anteriores.

## 2026-12-04: Búsqueda de learning rate para E4 (corridas cortas de 3 épocas), el lr de AST es demasiado bajo para EfficientNet-B0

**Qué:** el `lr_backbone` de `configs/default.yaml` (2e-5) está pensado para fine-tuning del AST. Se probaron dos valores mayores con `python scripts/e4_barrido_lr.py --lrs 3e-4 1e-3 --epocas 3`. Cada corrida usa una copia de la configuración que solo cambia `train.lr_backbone` (misma semilla 42, mismos datos y partición). Los resultados están en `outputs/results/hparam_e4/` (subcarpeta, para que `scripts/merge_results.py` no los mezcle con la tabla principal): `resumen.csv`, un CSV de resultados y uno de curva por learning rate. Documentación del script en `docs/E4_barrido_lr.md`.
**Resultados medidos (una semilla, 3 épocas; la fila base es la corrida de 15 épocas):**

| lr_backbone | Épocas | val_cmap en época 3 | val_cmap mejor | test cmAP | test AUROC | test F1 | test top-1 |
|---|---|---|---|---|---|---|---|
| 2e-5 (base) | 15 | 0.187 | 0.292 | 0.244 | 0.737 | 0.235 | 0.684 |
| **3e-4** | 3 | **0.358** | 0.358 | 0.284 | 0.765 | 0.260 | 0.723 |
| 1e-3 | 3 | 0.346 | 0.346 | 0.272 | 0.774 | 0.254 | 0.714 |

**Decisión:** el mejor learning rate por validación en la época 3 es 3e-4. Se elige por `val_cmap`, no por prueba. Con solo 3 épocas, 3e-4 ya supera en validación y en prueba a la corrida base de 15 épocas (val 0.358 frente a 0.292; test cmAP 0.284 frente a 0.244). El 1e-3 queda cerca en validación y tiene el mayor AUROC de prueba (0.774).
**Costo medido:** igual que la corrida base: VRAM pico 2,002 MB, unos 259 a 264 s por época y 10.7 a 11.3 ms por ventana. Las dos corridas del barrido costaron 776 s y 791 s (unos 13 min cada una).
**Limitaciones:**
- Una sola semilla (42) y solo 3 épocas por corrida. La comparación a la misma época favorece a los learning rates altos, que convergen más rápido; no se sabe cómo terminarían a 15 épocas ni si el early stopping los detendría antes por sobreajuste (en 3e-4 el cmAP de entrenamiento ya llega a 0.655 en la época 3).
- Solo dos valores nuevos (3e-4 y 1e-3), no una malla completa. No se probó 1e-4 ni 5e-5.
- El resultado oficial de E4 en la tabla comparativa sigue siendo la corrida base de 15 épocas con la configuración del equipo (`outputs/results/e4_brayan.csv`, lr 2e-5). Una corrida completa de 15 épocas con 3e-4 sería el siguiente paso para actualizarlo (unos 66 min).
- La columna `commit` de los CSV del barrido dice `47d141a`, el hash de un repositorio git local de Brayan que no existe en GitHub. No sirve para reproducir; la referencia válida es esta entrada y los archivos de configuración del barrido (la corrida usa `configs/default.yaml` con solo `lr_backbone` cambiado).
- Se descartó el diseño inicial del barrido (tres valores de 15 épocas, unas 3.3 h) por costo de tiempo.
**Quién:** Brayan, 04/12/2026.

## 2026-12-04: E4 (EfficientNet-B0 preentrenada en ImageNet) entrenado localmente por Brayan, resultados y condiciones de la corrida

**Qué:** `python -m src.train --experimento e4 --usuario brayan` con `configs/default.yaml` sin cambios (semilla 42, lote 16, precisión mixta, `lr_backbone` 2e-5, que está pensado para AST). El log-mel (1024x128) se duplica a 3 canales y se entrena toda la red (fine-tuning completo) con cabeza lineal de 29 salidas. Corrió las 15 épocas completas: la parada temprana (paciencia 3 sobre `val_cmap`) nunca se activó. Resultados en `outputs/results/e4_brayan.csv`, curva en `outputs/figures/e4_brayan_curva.csv`.
**Resultados medidos (una sola semilla):**

| | cmAP | AUROC macro | F1 macro | Top-1 |
|---|---|---|---|---|
| Validación | 0.292 | 0.783 | 0.192 | 0.690 |
| Prueba | 0.244 | 0.737 | 0.235 | 0.684 |

Umbral elegido en validación: 0.25. Parámetros entrenables: 4,044,697 (todos).
**Curva de aprendizaje:** `val_cmap` sube de 0.152 (época 1) a 0.292 (época 15) y todavía no se estabiliza, así que el tope de 15 épocas puede estar limitando el resultado. El cmAP de entrenamiento llega a 0.635, claramente por encima del de validación, y la pérdida de validación no baja desde la época 2 (0.269 a 0.298): señal de sobreajuste a los sitios de entrenamiento o de diferencia entre sitios; esta corrida sola no permite separar las dos causas.
**Costo computacional medido (GPU local, RTX 3050 Laptop, 6 GB):** VRAM pico 2,002 MB, 265.5 s por época en promedio, 3,982 s en total (unos 66 min), latencia de inferencia 10.9 ms por ventana de 5 s. Comparación de E0 (mismo `train.py`, otra GPU): 43.2 ms por ventana y 1,090 MB, pero E0 entrena solo 23,837 parámetros.
**Comparación con E0 (misma partición, una semilla cada uno):** cmAP de prueba 0.244 frente a 0.199; AUROC macro 0.737 frente a 0.739 (equivalentes); F1 macro 0.235 frente a 0.189. La comparación con AST entrenado completo (E2) queda pendiente de sus resultados.
**Verificación de datos:** `outputs/windows/windows.parquet` regenerado localmente con `scripts/make_windows.py` y la partición de `configs/default.yaml` (train S01, S04, S05, S10 con 17,268 ventanas; val S02 con 2,160; prueba S06 y S08 con 4,320). SHA-256 `a9433ef16bcd11dda6ca2e4d188a9fb635e0e10b0f9700fe0d8a07c8e81c6d16`, generado con pandas 2.3.3 y pyarrow 25.0.1; difiere del hash de Joseph (pandas 3.1.2, pyarrow 26.0.1), lo esperado entre versiones. Comprobación por contenido: 29 columnas `label_*` con 38,930 etiquetas positivas en total y 688,692 entradas activas en las 29 columnas `mask_*`. Falta compararlas con las de los demás integrantes.
**Entorno:** Python 3.10.11 (no 3.12 como el lock de E0), torch 2.11.0+cu128, transformers 5.20.2 (el lock indica 5.26.0). No se probó que estas diferencias de versión cambien los resultados.
**Limitaciones conocidas de esta corrida:**
- Una sola semilla (42); no se corrieron 43 y 44.
- No se probó ningún otro learning rate: 2e-5 viene de AST y puede no ser el adecuado para EfficientNet-B0. Es el candidato natural para la búsqueda de hiperparámetros que pide la rúbrica.
- En validación, tres especies (`grfdov1`, `rufant3`, `dutant2`) no tienen ninguna ventana positiva, lo que afecta el cmAP de validación.
- Los cmAP de validación y de prueba (0.292 y 0.244) se calculan sobre sitios distintos, así que su diferencia no es por sí sola una medida de sobreajuste.
- La columna `commit` del CSV dice `desconocido` porque la corrida se hizo desde una copia descargada como ZIP, sin `.git`.
**Quién:** Brayan, 04/12/2026.

## 2026-12-04: E0 (baseline, backbone congelado) entrenado localmente por Joseph, resultados y condiciones de la corrida

**Qué:** `python -m src.train --experimento e0 --usuario joseph` con `configs/default.yaml` sin cambios (semilla 42, lote 16, precisión mixta). Parada temprana en la época 7: la mejor `val_cmap` fue la de la época 4 y las épocas 5, 6 y 7 no la superaron. Resultados en `outputs/results/e0_joseph.csv`, curva en `outputs/figures/e0_joseph_curva.csv` y gráfico en `outputs/figures/e0_joseph_curvas.png`.
**Resultados medidos (una sola semilla):**

| | cmAP | AUROC macro | F1 macro | Top-1 |
|---|---|---|---|---|
| Validación | 0.245 | 0.751 | 0.159 | 0.582 |
| Prueba | 0.199 | 0.739 | 0.189 | 0.555 |

Umbral elegido en validación: 0.10. Parámetros entrenables: 23,837 de 86,211,101 (solo la cabeza).
**Curva de aprendizaje:** el cmAP de entrenamiento sube de 0.306 a 0.547 en 7 épocas, mientras el de validación se estanca alrededor de 0.24 desde la época 2 y la pérdida de validación no baja (0.299 a 0.311). Es la señal de sobreajuste de la cabeza a los sitios de entrenamiento, o de diferencia entre sitios; esta corrida sola no permite separar las dos causas.
**Costo computacional medido (GPU local, RTX 5060 Laptop, 8 GB):** VRAM pico 1,090 MB, 539 s por época en promedio, 3,774 s en total (unos 63 min), latencia de inferencia 43.2 ms por ventana de 5 s.
**Verificación de datos:** el hash SHA-256 de `outputs/windows/windows.parquet` local es `bf9636415adedd5188f46c1bed126632d786f37b3bb2e8f226b89959e0591e21`, generado con pandas 3.1.2 y pyarrow 26.0.1 (ver `requirements.lock.txt`). Según el aviso de la entrada anterior, el hash puede variar entre versiones de esas librerías aunque los datos sean iguales; no se ha comparado todavía contra el de los demás integrantes.
**Limitaciones conocidas de esta corrida:**
- Una sola semilla. La configuración prevé tres (42, 43, 44) y no se corrieron.
- En validación, tres especies (`grfdov1`, `rufant3`, `dutant2`) no tienen ninguna ventana positiva por la partición por sitio, lo que afecta el cmAP de validación.
- Los cmAP de validación y de prueba (0.245 y 0.199) se calculan sobre sitios distintos, así que su diferencia no es por sí sola una medida de sobreajuste.

**Incidente de hardware durante la corrida (causa no confirmada):** los dos primeros intentos de entrenar se interrumpieron por reinicios bruscos de la laptop (Windows registró Kernel-Power evento 41 a las 00:33 y 00:43 del 04/12/2026, sin pantallazo azul, sin errores WHEA y sin fallos del driver de NVIDIA). El tercer intento, con el plan de energía de Windows en "Equilibrado" en lugar de "Turbo", terminó sin cortes. La GPU llegó a unos 90 °C al 100% de uso (muestreada cada 2 minutos con `nvidia-smi`). La causa de los reinicios no se identificó; cambiar el plan de energía fue lo único que se modificó entre el fallo y el éxito, pero no se probó que sea la causa. `src/train.py` no reanuda: un corte obliga a empezar de cero.
**Reproducibilidad:** se agrega `requirements.lock.txt` (`pip freeze` del entorno usado, Python 3.12, torch 2.11.0+cu128, transformers 5.26.0), como pedía `CLAUDE.md` tras la primera corrida buena. Nota: el entorno se creó instalando `requirements.txt` y reinstalando después torch, torchaudio y torchvision con el índice cu128, porque si no pip deja la versión CPU.
**Quién:** Joseph, 04/12/2026.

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
