# REPORT_NOTES.md

Notas con cifras reales para redactar el informe final. Cada párrafo cita de dónde sale el número (script, archivo en `outputs/`, commit). No se escribe ningún número que no esté medido.

## Sprint 1: Comprensión del negocio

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

## Sprint 1: Entorno y cómputo (paso 1.1)

Medido el 27/11/2026 en la máquina de desarrollo del equipo:

- GPU: NVIDIA GeForce RTX 4050 Laptop, 6,141 MiB de VRAM total (driver 610.78, CUDA 13.3). La misma GPU usada en el proyecto anterior del equipo (tumores cerebrales).
- RAM: 15.7 GB totales (1.6 GB libres al momento de medir, por otras aplicaciones abiertas; no es un límite duro).
- Disco: 136 GB libres en la unidad del proyecto (el dataset pesa 2.4 GB, más espacio para checkpoints y espectrogramas cacheados).
- Entorno: Python global del equipo (sin entorno virtual, por preferencia explícita del equipo) con PyTorch + CUDA (cu128), instalado el 27/11/2026.

Con 6 GB de VRAM, AST (86.6 M parámetros) debería entrenar con lotes de 16 y precisión mixta sin problema para E0 y E1; para E2 (fine-tuning completo) medir el pico real de VRAM apenas se corra, y si no alcanza, pasar a Colab/Kaggle o reducir el lote (ver riesgo en `PLAN.md`).

Entorno final verificado: `torch` 2.11.0+cu128, `transformers` 5.24.1, `torch.cuda.is_available()` = True, GPU detectada correctamente (NVIDIA GeForce RTX 4050 Laptop GPU).

## Sprint 1: EDA (paso 1.2)

Ejecutado `scripts/download_data.py --annotations-only` y `scripts/analyze_annotations.py --propose-splits` el 27/11/2026. Las cifras coinciden exactamente con `docs/DATASET.md`: 16,482 filas totales, 14,798 identificadas, 1,684 sin identificar, 21 grabaciones, 7 sitios, 132 especies, 36 con ≥100 llamados, 29 seleccionadas (≥100 llamados y ≥4 sitios).

Cajas largas (>60 s): 299 cajas, 56,610 s en total. Como cota superior sin descontar solapes entre especies, eso equivale al 74.9% de las 21 horas de audio; el porcentaje real de segundos únicos cubiertos es menor porque varias especies cantan a la vez, pero sigue siendo una fracción grande. Decisión pendiente de confirmar con el equipo (ver pregunta en la conversación): etiquetar como positivas todas las ventanas que solapan estas cajas (opción b de `PLAN.md`), en vez de descartarlas o enmascararlas, porque son rachas reales de cantos fusionados (pausas < 5 s), no una sola nota sostenida.

## Sprint 1: Selección de especies y partición (paso 1.3)

29 especies seleccionadas. Partición por sitio elegida: entrenamiento = S01+S04+S05+S10 (5,819 llamados, 57.1%), validación = S02 (1,681 llamados, 16.5%), prueba = S06+S08 (2,686 llamados, 26.4%). De las 29 especies, 26 tienen llamados en las tres particiones; 3 (Dusky-throated Antshrike, Gray-fronted Dove, Rufous-fronted Antthrush) no tienen llamados en el sitio de validación con ninguna partición candidata probada (límite real del dataset con solo 7 sitios), aunque sí en entrenamiento y en prueba. Detalle completo en `DECISIONS.md` (2026-11-27).

## Sprint 1: Ventanas y etiquetas (paso 1.4)

Ejecutado `scripts/make_windows.py` el 27/11/2026 (decisión de cajas largas = opción b, confirmada con el usuario). Resultado: **23,748 ventanas** en total (train 17,268 con solape de 2.5 s, validación 2,160, prueba 4,320, sin solape). Las 3 especies sin llamados en validación (`dutant2`, `grfdov1`, `rufant3`) coinciden exactamente con lo anticipado en la decisión de partición (ver `DECISIONS.md`).

Nota: la duración de cada grabación se asumió en 3,600.0 s (documentado en `docs/DATASET.md`, "21 grabaciones FLAC de 1 hora") porque el audio completo todavía se estaba descargando; falta revalidar con la duración real de cada FLAC una vez descargado (puede haber pequeñas variaciones).

**Verificación de calidad:** se comparó el resultado contra una implementación de referencia (bucle explícito, no vectorizado) sobre un archivo completo: 1,439 ventanas × 29 especies = 41,731 combinaciones, **0 diferencias**. Pendiente todavía la revisión auditiva/visual de 10 ventanas con el audio real (parte del "terminado cuando" de este paso), una vez termine la descarga del audio completo.

**Verificación con audio real (una vez terminada la descarga):** las 21 grabaciones miden exactamente 3,600.0 s a 32,000 Hz (coincide con el supuesto usado en `make_windows.py`, no hizo falta regenerar las ventanas). Se revisaron visualmente 10 ventanas de muestra (espectrogramas en `outputs/windows/verificacion_manual/`): una positiva simple muestra bandas tonales claras y repetidas (llamado de `hauthr1`), una positiva con 4 especies muestra varias bandas simultáneas superpuestas (coro del amanecer), y las negativas muestran solo ruido de fondo sin estructura tonal clara (consistente con la limitación ya documentada de llamados débiles sin etiquetar). Validación cruzada adicional: 0 diferencias en 41,731 combinaciones ventana×especie contra una implementación de referencia.

## Sprint 1: Espectrogramas y dataset (paso 1.5)

`src/data.py`: `VentanasAudioDataset` + `build_dataloader`, usando `ASTFeatureExtractor` de `MIT/ast-finetuned-audioset-10-10-0.4593` (128 bins mel, `max_length` 1024, normalización con media -4.2677393 y desviación 4.5689974 de AudioSet, confirmado contra la configuración real descargada del checkpoint). Prueba con un lote de validación: `input_values` (16, 1024, 128), `labels`/`mask` (16, 29). El espectrograma de ejemplo confirma visualmente que una ventana de 5 s ocupa solo los primeros ~500 fotogramas de los 1024 disponibles; el resto es relleno constante, como anticipaba `PLAN.md`.

## Sprint 1: cerrado (27/11/2026)

Los 5 pasos (1.1 a 1.5) están terminados según los criterios de `PLAN.md`. Ningún modelo se entrenó en este sprint (decisión tomada el 27/11, ver `DECISIONS.md`); el modelado arranca en el Sprint 2 con E0.

## Sprint 2: cerrado (11/12/2026)

Los 4 experimentos obligatorios (E0, E1, E2, E4) se entrenaron bajo el protocolo compartido de `docs/PLAN_SPRINT2_EXPERIMENTOS.md`, cada uno por una persona distinta, y quedaron en `outputs/results.csv`:

| Experimento | Quién | cmAP prueba | AUROC macro prueba | F1 macro prueba | Top-1 prueba | VRAM pico | Tiempo total |
|---|---|---|---|---|---|---|---|
| E0 (baseline, backbone congelado) | Joseph | 0.1988 | 0.7385 | 0.1890 | 0.5549 | 1,090 MB | 3,773.5 s (local) |
| E1 (fine-tuning parcial, 4 bloques) | Frank | 0.2939 | 0.7878 | 0.2510 | 0.6951 | 3,363.5 MB | 6,324.7 s (local) |
| E2 (fine-tuning completo) | Cuchuyrrumi | **0.3469** | 0.8076 | 0.3001 | 0.7406 | 8,928.1 MB | 4,179.4 s (Kaggle T4, 3 épocas) |
| E4 (EfficientNet-B0, alternativa) | Brayan | 0.2438 | 0.7371 | 0.2346 | 0.6836 | 2,001.8 MB | 3,982.2 s (local) |

Confirma la hipótesis del proyecto (declarada el 27/11/2026): E2 (fine-tuning completo) > E1 (parcial) > E4 (CNN alternativa) > E0 (baseline congelado), con un costo de cómputo claramente mayor en E2. Detalle completo, incidentes y limitaciones de cada experimento en `docs/Informe_Sprint2.docx`.

**Incidente documentado y resuelto:** el checkpoint de E2 y su CSV de resultados originales (6 épocas) se perdieron el 03/12/2026 cuando la sesión interactiva de Kaggle se reinició sola después de terminar el entrenamiento (ver `DECISIONS.md`, 2026-12-04). Se reconstruyeron `outputs/results/e2_cuchuyrrumi.csv` y la curva a partir del registro de consola, dejando 3 métricas de validación, el VRAM pico exacto y la latencia marcadas como `no_disponible` en vez de inventadas. El 11/12/2026 se reentrenó E2 desde cero, pero limitando a **3 épocas** (en vez de 15): el checkpoint que `src/train.py` guarda como "mejor" ya correspondía a la época 3 en la corrida original (la de mejor `val_cmap`, antes de que empezara el sobreajuste), así que repetir solo esas 3 épocas reproduce el mismo punto óptimo con la mitad del tiempo. Resultado: `test_cmap` prácticamente idéntico (0.346856 vs. 0.346876 de la reconstrucción), y esta vez **todas** las métricas completas, incluyendo las que se habían perdido (`val_auroc_macro` 0.8598, `val_f1_macro` 0.2954, `val_top1` 0.80, VRAM pico real 8,928.1 MB, latencia real 69.81 ms/ventana, commit exacto `80833b7`). El checkpoint `e2_cuchuyrrumi_mejor.pt` ya existe de nuevo (en la sesión de Kaggle), disponible para el análisis de errores (Sprint 3.1) y para conectar la demo (3.3) una vez se descargue o se suba a un lugar accesible.

## Sprint 3: Limitaciones (paso 3.2)

Limitaciones del dataset (Hopping, Kahl y Klinck, 2022, DOI 10.5281/zenodo.7079124, CC BY 4.0), medidas en `docs/DATASET.md`:
- **Un solo anotador** (Raven Pro) marcó los llamados e ignoró explícitamente los muy débiles: algunas ventanas etiquetadas como "negativas" probablemente contienen aves cantando que no quedaron anotadas. Esto es ruido de etiqueta sistemático, no aleatorio.
- **Cobertura temporal mínima:** solo la hora del amanecer (05:00-06:00 hora de Perú), en 3 fechas al azar, de 7 de los 10 sitios disponibles. El modelo no tiene ninguna evidencia de cómo cantan estas especies a otras horas del día.
- **Un solo lugar:** las 21 grabaciones vienen de una sola reserva (Madre de Dios, Perú). La generalización a otras zonas de la Amazonía, con otra composición de especies o otro ruido de fondo, no está garantizada ni fue probada.
- **Pocas unidades independientes:** 7 sitios en total repartidos en entrenamiento (4), validación (1) y prueba (2); la partición por sitio evita la fuga de datos (regla 8 de `CLAUDE.md`), pero el número de sitios de prueba es demasiado pequeño para generalizar el margen de error reportado.
- **3 de las 29 especies** (`dutant2`, `grfdov1`, `rufant3`) no tienen ningún llamado en el sitio de validación (ver `DECISIONS.md`, 2026-11-27): su umbral de decisión y su comportamiento durante el entrenamiento no se pudieron vigilar, solo evaluar al final en prueba.

Limitaciones propias de los 4 modelos entrenados:
- **Una sola semilla por experimento** (no las 3 previstas en `configs/default.yaml`, por el costo de tiempo del equipo en 3.5 semanas): no hay forma de distinguir, con lo que tenemos, cuánta de la diferencia entre E0/E1/E2/E4 es la arquitectura/estrategia y cuánta es variación de semilla.
- **La búsqueda de hiperparámetros se hizo sobre E4** (el barrido de learning rate de Brayan, ver `DECISIONS.md`), no sobre E2 como proponía originalmente `PLAN.md`; E4 corrió con una tasa de aprendizaje pensada para AST (2e-5), no optimizada para una CNN, así que su resultado oficial (cmAP 0.244) probablemente subestima lo que EfficientNet-B0 puede lograr (el barrido encontró 0.358 en validación con lr=3e-4, a solo 3 épocas).
- **E1 solo se entrenó con N=4 bloques descongelados**, falta la variante N=2 prevista en la matriz de experimentos de `PLAN.md`.
- **A E2 le faltan 3 métricas de validación de la mejor época** (val_auroc_macro, val_f1_macro, val_top1), perdidas con el reinicio de Kaggle.
- **Costo computacional real medido:** E2 (fine-tuning completo) es el más caro, ~29 min/época en GPU T4 de Kaggle y ~9.2 GB de VRAM (aproximado); E4 es el más barato, 4.4 min/época y solo 2 GB de VRAM, con la latencia de inferencia más baja (10.9 ms/ventana). Ver tabla completa arriba y en `outputs/results.csv`.
- **Comparación con la literatura (no es una comparación justa, hay que explicarlo así en el informe):** BirdSet (Rauch et al., 2025) reporta cmAP 0.18 con AST en este mismo dataset como conjunto de prueba PER, pero entrenado con grabaciones focales de Xeno-canto, **sin usar datos de este sitio**. Nuestro E2 (cmAP 0.3469) entrena dentro del dominio (otros sitios de la misma reserva), así que el número más alto no demuestra un mejor modelo, demuestra una tarea más fácil por el dominio compartido.
- **E3 (AST sin preentrenar) y E2b (LoRA) no se corrieron**, por ser opcionales y por el límite de tiempo (regla de recorte de `PLAN.md`): no hay forma de medir, con datos propios, cuánto aporta específicamente el preentrenamiento en AudioSet frente a entrenar la misma arquitectura desde cero.

## Sprint 3: Ética y ODS (paso 3.4)

**Sesgo de muestreo:** el dataset solo representa el amanecer de una reserva de Madre de Dios, anotado por una sola persona que ignoró los llamados débiles. Un sistema entrenado así puede subestimar sistemáticamente especies de canto suave o nocturnas, y no debe usarse para inferir presencia/ausencia de una especie en otro lugar, hora o estación sin volver a validar.

**Privacidad (Ley N.° 29733, Protección de Datos Personales, Perú):** el dataset son grabaciones de sonido ambiente de selva (CC BY 4.0), sin micrófonos dirigidos a personas; el riesgo de datos personales es bajo. Verificación pendiente antes de usar cualquier clip en la demo pública: escuchar que no haya voces humanas identificables de el equipo de campo que instaló los grabadores (parte del "terminado cuando" de la demo, 3.3).

**Impacto social y ODS:** vinculado a **ODS 15 (Vida de ecosistemas terrestres)**. El monitoreo acústico automático de aves es una herramienta real de conservación: permite vigilar biodiversidad en zonas de difícil acceso de la Amazonía sin presencia humana constante, relevante frente a la deforestación en Madre de Dios. El prototipo del equipo es una demostración académica a pequeña escala (29 especies, 7 sitios, 3 fechas), no un sistema listo para monitoreo operativo: ese es precisamente el límite que hay que declarar con honestidad en el informe (ver limitaciones arriba), siguiendo la Recomendación sobre la Ética de la Inteligencia Artificial de la UNESCO (2021) en cuanto a no sobrerrepresentar las capacidades reales del sistema.

**Sesgo de las predicciones (no solo del dataset):** como ninguna semilla se repitió 3 veces, no se puede separar qué parte del desempeño por especie (tabla de AP por especie, Sprint 3.1) es una limitación real del modelo y qué parte es ruido de una sola corrida; esto se declara explícitamente al interpretar los resultados por especie, para no sacar conclusiones más fuertes de las que el experimento permite.
