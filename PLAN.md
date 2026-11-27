# PLAN.md: del 27/11/2026 al 21/12/2026

Marco: CRISP-ML(Q) (entender el negocio y los datos → preparar datos → modelar → evaluar → desplegar → monitorear). Cada sprint termina con una demostración al docente (confirma con el equipo las fechas reales de revisión, de la feria y de la sustentación).

## Calendario

| Sprint | Fechas | Objetivo | Entrega al cerrar |
|---|---|---|---|
| 1 | vie 27/11 – vie 04/12 | Entender negocio y datos, preparar el pipeline | EDA, especies y partición decididas, ventanas y espectrogramas generados. Ningún modelo entrenado todavía |
| 2 | sáb 05/12 – vie 11/12 | Modelar | E0 (baseline), E1, E2 y E4 entrenados; curvas de aprendizaje; tabla comparativa |
| 3 | sáb 12/12 – vie 18/12 | Evaluar y desplegar | Análisis de errores, limitaciones, demo Gradio, borrador del informe y del póster, fichas de papers |
| Cierre | sáb 19/12 – lun 21/12 | Pulir y entregar | Informe final, póster en inglés, repo limpio, ensayo de sustentación |

Regla de recorte: si el sprint 2 se atrasa, se eliminan E3 y los extras opcionales; **no** se recorta la demo, el informe ni la comparación contra la CNN.

## Sprint 1: Datos y pipeline (27/11 – 04/12)

**1.1 Entorno y cómputo.** Crear el entorno, instalar `requirements.txt`, revisar GPU/RAM/disco. Crear `DECISIONS.md` y `REPORT_NOTES.md`.
*Terminado cuando:* `python -c "import torch, transformers"` funciona y se documenta qué GPU hay (o se decide usar Colab/Kaggle).

**1.2 Descarga y EDA.** Ejecutar `scripts/download_data.py` y `scripts/analyze_annotations.py --propose-splits`. Con `eda_summary.json` y `species_counts.csv`, comprobar que coinciden con `docs/DATASET.md` (16,482 filas; 14,798 identificadas; 132 especies; 21 grabaciones). Si no coinciden, **para y avisa** al equipo.
Medir además cuánto audio cubren las cajas > 60 s (el script da una estimación en `long_boxes_total_s`) y decidir qué hacer con ellas. Opciones: (a) excluir esas cajas del etiquetado y enmascarar esa especie en las ventanas solapadas dentro de la pérdida; (b) etiquetar positivo todas las ventanas solapadas (ruido de etiqueta); (c) descartar las ventanas. Documentar la decisión y su motivo.
*Terminado cuando:* hay `outputs/eda/` completo y un párrafo en `REPORT_NOTES.md` con las cifras reales.

**1.3 Selección de especies y partición.** Regla inicial: especies con ≥ 100 llamados identificados y presentes en ≥ 4 sitios (con los datos revisados son 29 de las 36 con ≥ 100). Partición por sitio con `split_proposals.csv`; fijar la elegida en `configs/default.yaml` y justificar. Extra opcional: validación cruzada dejando un sitio fuera.
*Terminado cuando:* cada especie elegida tiene llamados en entrenamiento, validación y prueba; hay un `splits.json` con los sitios de cada partición.

**1.4 Ventanas y etiquetas (`scripts/make_windows.py`).** Cortar cada grabación en ventanas de 5 s (sin solape para validación y prueba; en entrenamiento se permite solape de 2.5 s). Etiqueta multietiqueta: una especie es positiva en una ventana si su caja la solapa ≥ min(1.0 s, 0.5 × duración de la caja). Guardar un índice (`windows.parquet` o CSV) con archivo, inicio, sitio, partición, vector de etiquetas y máscara de pérdida. Total esperado sin solape: 21 h × 720 = 15,120 ventanas.
*Terminado cuando:* se imprime el número de ventanas por partición y por especie, y se revisan a mano 10 ventanas escuchando el audio o viendo el espectrograma.

**1.5 Espectrogramas y dataset (`src/data.py`).** Cargar audio con `soundfile`/`librosa`, remuestrear a 16 kHz y usar `ASTFeatureExtractor` de Hugging Face (128 bins mel, `max_length` 1024 por defecto, normalización con estadísticas de AudioSet; los documentos de HF recomiendan calcular estadísticas propias al ajustar con datos propios: evalúa ambas). Con ventanas de 5 s el extractor rellena hasta 1024 fotogramas: es lo más simple y compatible con el checkpoint. Opcional si hay tiempo: recortar los embeddings de posición a 512 fotogramas para reducir el cómputo (verifica en la documentación cómo hacerlo sin reinicializarlos). Cachear los espectrogramas en disco si el cómputo lo pide.
*Terminado cuando:* un `DataLoader` entrega lotes `(input_values, labels, mask)` y se grafica un espectrograma de ejemplo con su etiqueta, sin haber entrenado ningún modelo todavía (eso arranca en el Sprint 2 con E0).

## Sprint 2: Modelar (05/12 – 11/12)

**2.0 Baseline E0 (primer paso del sprint).** Checkpoint `MIT/ast-finetuned-audioset-10-10-0.4593` (BSD-3-Clause, 86.6 M parámetros), **backbone congelado**, cabeza nueva con `problem_type="multi_label_classification"` (o `BCEWithLogitsLoss` propia con máscara; la documentación de HF no detalla el multietiqueta en AST, así que **verifícalo con una prueba pequeña**). Es el baseline preentrenado: el checkpoint sin ajustar no puede predecir nuestras especies, así que el baseline es *linear probing*.

Matriz de experimentos (mismos datos, misma partición, mismas métricas):

| ID | Modelo | Qué se entrena | Rol | Prioridad |
|---|---|---|---|---|
| E0 | AST preentrenado | Solo la cabeza (backbone congelado) | Baseline preentrenado | Obligatorio |
| E1 | AST preentrenado | Cabeza + últimos N bloques (N = 2 y 4) | Fine-tuning parcial | Alta |
| E2 | AST preentrenado | Todo, con tasa de aprendizaje baja | Fine-tuning completo | Obligatorio |
| E4 | EfficientNet-B0 preentrenado en ImageNet, sobre log-mel (3 canales) | Todo | Arquitectura alternativa | Obligatorio |
| E3 | AST sin preentrenamiento | Todo | Aísla el aporte del transfer learning | Opcional |
| E2b | AST preentrenado + LoRA (PEFT) | Adaptadores | Comparar costo/rendimiento | Opcional |

Configuración inicial sugerida (ajustable, documenta los cambios): AdamW, tasa de aprendizaje 1e-5 a 5e-5 en el backbone y 1e-3 en la cabeza, lotes de 16 a 32 con precisión mixta, 10 a 20 épocas con parada temprana sobre el cmAP de validación, `BCEWithLogitsLoss` con la máscara (probar `pos_weight` o muestreo balanceado por el desbalance), SpecAugment (máscaras de tiempo y frecuencia) y, opcional, mezcla de ventanas. Tres semillas para E0, E2 y E4 si el cómputo lo permite; si no, una semilla y se declara.

**Búsqueda de hiperparámetros (obligatoria para el criterio AG-C101 "Excelente" de la rúbrica).** Sobre la mejor configuración de E2 (fine-tuning completo), probar al menos 2 o 3 variaciones de tasa de aprendizaje del backbone (p. ej. 1e-5, 2e-5, 5e-5) y, si el tiempo lo permite, de tamaño de lote (16 vs. 32). Registrar cada corrida en `outputs/results.csv` igual que los demás experimentos y elegir la configuración final por cmAP de validación, documentando el motivo en `DECISIONS.md`. No usar la prueba para elegir.

**Métricas (en validación y prueba):** cmAP (media de AP por clase), AUROC macro, F1 macro con umbral elegido en validación, top-1; y AP por especie y por sitio. **Costo:** parámetros entrenables, VRAM pico, tiempo por época, latencia por ventana de 5 s (CPU y GPU).

**Curvas de aprendizaje:** pérdida y cmAP de entrenamiento y validación por época para cada experimento; diagnóstico escrito de sobreajuste/subajuste.

*Terminado cuando:* existe `outputs/results.csv` con una fila por experimento y semilla, y las curvas en `outputs/figures/`.

## Sprint 3: Evaluar, desplegar, redactar (12/12 – 18/12)

**3.1 Análisis de errores.** Matriz de coocurrencia de falsos positivos, especies con peor AP, efecto del sitio (rendimiento por sitio de prueba), ejemplos concretos de aciertos y fallos con espectrograma. Relación entre número de ejemplos de entrenamiento y AP por especie.

**3.2 Limitaciones.** Redactar con cifras medidas: desbalance, un solo anotador y llamados débiles sin etiqueta, cobertura de solo el amanecer, un único lugar, cajas largas, VRAM y latencia. Comparar de forma honesta con la literatura: BirdSet reporta para este mismo dataset (llamado PER) un cmAP de 0.18 y AUROC de 0.72 con AST, **pero entrenado con grabaciones focales de Xeno-canto y sin datos de este sitio**; nuestro entrenamiento es dentro del dominio, así que **no son comparables directamente** (explícalo en el informe).

**3.3 Demo Gradio (`app.py`).** Subir un clip (≥ 5 s), remuestrear, partir en ventanas de 5 s, mostrar el espectrograma y una tabla con las especies más probables (nombre común y científico desde `species.csv`) y un umbral ajustable. Debe funcionar sin GPU. Incluir ejemplos de prueba y aviso de limitaciones (solo 29 especies, hábitat de Madre de Dios).
*Terminado cuando:* corre en local con un clip de ejemplo y se puede lanzar en Colab.

**3.4 Ética y ODS.** Sesgo de muestreo (un sitio, una hora del día, un anotador), privacidad (Ley 29733: audio de selva sin datos personales, verificar que no haya voces humanas en los clips usados en la demo), impacto (ODS 15, monitoreo de biodiversidad ante la deforestación en Madre de Dios), UNESCO 2021.

**3.5 Papers.** El equipo lee y completa **≥ 5 fichas** (plantilla en `docs/fichas_papers/`); tres artículos ya están verificados en `docs/PAPERS.md`. Cada integrante debe poder defender al menos una ficha.

**3.6 Borrador del informe y del póster.** Usar `REPORT_NOTES.md` como fuente. Tablas y figuras generadas por scripts desde `outputs/`. Incluir una subsección corta de fundamento matemático (requisito del criterio AG-C071 "Excelente"): atención como producto punto y softmax, descenso de gradiente con AdamW, y la pérdida `BCEWithLogitsLoss` como verosimilitud para el problema multietiqueta. Aclarar también, en la sección de métricas, que cmAP/AUROC/F1 macro/top-1 son el equivalente de audio a los ejemplos de NLP de la rúbrica (F1, BLEU, ROUGE, BERTScore), y que la extracción de espectrogramas con `ASTFeatureExtractor` es el equivalente de la "tokenización" que pide la rúbrica.

## Cierre (19/12 – 21/12)

Congelar resultados, regenerar tablas y figuras, completar el informe final con la estructura institucional (EPIS-AG-PF-001), terminar el póster en inglés, limpiar el repositorio (README, comandos para reproducir, `requirements.lock.txt`), probar la demo desde cero en un entorno limpio y ensayar la sustentación.

## Entregables y rúbrica

| Entregable | Criterios de la rúbrica que cubre |
|---|---|
| Estado del arte y justificación de AST (Encoder-only) | AG-C061 tendencias y justificación de la arquitectura |
| Fichas de ≥ 5 papers | AG-C062 aprendizaje autónomo |
| Análisis de sesgos, privacidad, ODS | AG-C063 pensamiento crítico |
| Formulación multietiqueta, pérdida con máscara, representación log-mel | AG-C071 abstracción y modelado |
| Código en GitHub y demo | AG-C072 conocimientos especializados |
| Planteamiento, objetivos e hipótesis | AG-C081 formulación del problema |
| EDA y revisión de literatura | AG-C082 análisis del problema |
| VRAM, tiempo, latencia y compromisos | AG-C083 requerimientos computacionales |
| Diseño experimental, baseline, comparación E0/E2/E4 | AG-C101 experimentos |
| Interpretación de métricas, errores, conclusiones, ODS | AG-C102 análisis y conclusiones |

Hipótesis sugerida para el informe (a confirmar con el equipo): el fine-tuning de un AST preentrenado supera al baseline con backbone congelado y a una CNN, medido por cmAP en sitios de prueba no vistos, a costa de mayor VRAM y tiempo de entrenamiento.

## Riesgos y respuestas

| Riesgo | Respuesta |
|---|---|
| Poco tiempo (3.5 semanas) | Prioridad estricta: E0, E2, E4, demo e informe; E1, E3, E2b son opcionales |
| Sin GPU suficiente | Colab/Kaggle, ventanas cacheadas, precisión mixta, lotes pequeños, LoRA |
| Pocas muestras por especie | Restringir a las 29 especies de ≥ 100 llamados en ≥ 4 sitios; reportar AP por especie |
| Cajas largas y llamados «????» | Decisión explícita y documentada (paso 1.2) |
| Pocos sitios para la prueba | Reportar variación por sitio; validación cruzada por sitio si hay tiempo |
| Multietiqueta en AST de HF sin verificar | Prueba pequeña antes de entrenar; si falla, pérdida propia con `BCEWithLogitsLoss` |
| Resultados malos | Es un resultado válido si se analiza bien: informar limitaciones con evidencia |
