# CLAUDE.md: Proyecto SIS070, identificación de aves de la Amazonía peruana por audio (AST + transfer learning)

Lee este archivo completo antes de tocar nada. Luego lee `PLAN.md` (qué hacer y cuándo), `docs/DATASET.md` (datos) y `docs/PAPERS.md` (artículos). Los requisitos oficiales están en `docs/actividad_SIS070_2026-II.docx`.

## Qué es el proyecto

Trabajo final de Inteligencia Artificial (SIS070, ciclo X, 2026-II, Universidad Andina del Cusco, EPIS). Grupo de 4 a 5 estudiantes. Título:

> Sistema inteligente para la identificación de aves de la Amazonía peruana (Madre de Dios) por medio de audios con espectrogramas usando transfer learning

Se ajusta (fine-tuning) un **Audio Spectrogram Transformer (AST)** preentrenado en AudioSet para clasificar especies de aves en grabaciones de selva (clasificación **multietiqueta** por ventanas de 5 s). Se compara contra un baseline preentrenado y contra una CNN alternativa, y se entrega con una demo en Gradio.

**Fecha límite del curso: lunes 21/12/2026.** Hoy es 27/11/2026: quedan unas 3.5 semanas. Prioriza lo que da nota (ver «Definición de terminado»). La fecha exacta de la feria y de la sustentación no la sé: pregúntala al equipo.

## Requisitos duros de la actividad (no negociables)

- Arquitectura Transformer con transfer learning / fine-tuning (PyTorch + Hugging Face Transformers).
- Dataset curado con **≥ 1,000 muestras**, particionado en entrenamiento, validación y prueba.
- Métricas documentadas propias de la tarea, **curvas de aprendizaje** para diagnosticar sobreajuste y subajuste.
- Comparación cuantitativa contra el **baseline preentrenado** y contra **al menos una variante o arquitectura alternativa**.
- Declarar limitaciones: calidad de datos, generalización, **VRAM y latencia**, costo de entrenamiento e inferencia.
- Repositorio documentado en GitHub: código limpio, `requirements.txt`, **semillas fijas**, reproducible.
- **Interfaz mínima funcional** (Gradio) para demo en vivo.
- Ética: sesgos del dataset y de las predicciones, privacidad (Ley N.° 29733; aquí el riesgo es bajo porque es audio de selva), impacto social, **al menos un ODS** (ODS 15), Recomendación UNESCO 2021.
- Marco CRISP-ML(Q). Citas en APA 7.ª ed.
- Entregables: informe final (estructura institucional EPIS-AG-PF-001, ver `docs/actividad_SIS070_2026-II.docx` sección 11: Portada, Resumen Ejecutivo con máx. 5 palabras clave, Índice, Introducción, Metodología, Desarrollo, Resultados, Conclusiones, Recomendaciones, Referencias, Anexos), repositorio, **fichas de ≥ 5 papers en inglés**, **póster técnico en inglés**, demo.
- La rúbrica oficial completa (10 criterios AG-Cxxx) está en `docs/actividad_SIS070_2026-II.docx`. **Los criterios 2 (AG-C062, papers) y 5 (AG-C072, código) se califican con evidencia individual: commits propios de cada integrante en GitHub**, no basta con que el repositorio funcione. Cada quien debe commitear su propia ficha de paper y su propio aporte de código.
- Para "Excelente" en el criterio 9 (AG-C101) la rúbrica exige explícitamente una **búsqueda de hiperparámetros** documentada, no solo una configuración fija por experimento (ver Sprint 2 en `PLAN.md`).
- Para "Excelente" en el criterio 4 (AG-C071) el informe debe fundamentar el modelo con álgebra lineal, cálculo (descenso de gradiente) y probabilidad/estadística: dedicar una subsección corta a esto.
- Pendiente de averiguar con el docente o la escuela: la "línea de investigación de la EPIS" (la pide la portada) y qué va en el campo "Herramientas obligatorias" de la actividad oficial (aparece vacío en el documento).
- La rúbrica da ejemplos de métricas de NLP (F1, BLEU, ROUGE, BERTScore, perplejidad) y habla de "tokenización": en el informe, aclarar explícitamente que el equivalente para audio es cmAP/AUROC/F1 macro/top-1 y el pipeline de extracción de espectrogramas, para que quien evalúe no piense que falta algo.

## Reglas de trabajo

1. **Nunca inventes cifras.** Todo número del informe sale de una corrida registrada en `outputs/` (con semilla, configuración y commit). Lo que no esté medido se marca como pendiente.
2. **Verifica antes de citar.** Los artículos de `docs/PAPERS.md` marcados «verificado» ya se leyeron; los «candidatos» hay que abrirlos y leerlos antes de citarlos. No fabriques referencias.
3. **El equipo tiene que poder defender todo** en una sustentación individual. Escribe código simple y comentado donde importa, y registra cada decisión con su motivo en `DECISIONS.md` (qué, por qué, alternativas, fecha). Explica al equipo lo que haces cuando te lo pida.
4. **Los humanos hacen:** leer los papers y escribir sus fichas con análisis propio (tú puedes dar la plantilla y revisar), correr en GPU cuando tú no tengas, decidir alcance, ensayar la sustentación. **Tú haces:** código, EDA, scripts de experimentos, gráficos, borradores técnicos del informe y del póster, la demo.
5. **Reproducibilidad:** una sola función `set_seed()` (Python, NumPy, PyTorch), semillas en la configuración, `requirements.txt` y, tras la primera corrida buena, `pip freeze > requirements.lock.txt`. Guarda la configuración usada junto a cada resultado.
6. **Datos:** `data/raw/` y `outputs/` no se suben a git (ver `.gitignore`). El audio pesa 2.4 GB. Cita siempre: Hopping, Kahl y Klinck (2022), DOI 10.5281/zenodo.7079124, CC BY 4.0.
7. **Cómputo:** primero ejecuta `nvidia-smi` y revisa la RAM y el disco. Si no hay GPU, deja todo listo para correr en Colab o Kaggle (scripts por línea de comandos, checkpoints a disco, reanudables). Mide VRAM pico, tiempo por época y latencia de inferencia desde el principio.
   **Problema conocido:** instalar `torch`/`torchaudio` con `--index-url https://download.pytorch.org/whl/cu128` y luego instalar el resto de `requirements.txt` (`transformers`, `accelerate`, etc.) puede hacer que pip reinstale una versión CPU-only de PyTorch (ya pasó en el proyecto anterior del equipo y en este). **Siempre reinstala torch/torchaudio con `--index-url .../cu128` al final**, después de todo lo demás, y verifica con `python -c "import torch; print(torch.cuda.is_available())"` antes de dar por bueno el entorno.
8. **Evita fuga de datos:** la partición es **por sitio de grabación**, nunca por llamado ni por ventana al azar. No normalices ni elijas umbrales con datos de prueba.
9. **Alcance:** haz primero lo mínimo que cumple la rúbrica (E0, E2, E4 y la demo) y solo después lo opcional. Si algo se atrasa, recorta experimentos opcionales, no el informe ni la demo.
10. Idioma: documentos en español; identificadores de código, comentarios técnicos y el póster en inglés (el póster es obligatorio en inglés).

## Comandos (los iremos completando)

```bash
pip install -r requirements.txt
python scripts/download_data.py --annotations-only      # CSV (~1.1 MB), para empezar el EDA
python scripts/analyze_annotations.py --propose-splits  # EDA, especies y particiones por sitio
python scripts/download_data.py                          # audio completo (~2.4 GB)
```

El resto (`make_windows.py`, `train.py`, `evaluate.py`, `app.py`) está especificado en `PLAN.md`; créalos en `src/` y `scripts/` y añade aquí cómo se ejecutan.

## Estructura del repositorio

```
CLAUDE.md  PLAN.md  README.md  DECISIONS.md (crear)  REPORT_NOTES.md (crear)
configs/default.yaml        parámetros únicos de todo el pipeline
docs/                       requisitos, ficha del dataset, papers, plantilla de fichas
scripts/                    descarga y EDA (ya probados con datos sintéticos)
src/                        módulos del pipeline (data, models, train, eval, demo)
data/raw/                   audio y CSV originales (no versionar)
outputs/                    EDA, ventanas, checkpoints, métricas, figuras (no versionar)
notebooks/                  solo exploración; la lógica va en src/
```

## Definición de terminado

1. EDA documentado y lista final de especies + partición por sitio decididas (con motivo).
2. Pipeline reproducible: audio → ventanas de 5 s → espectrogramas → entrenamiento → evaluación.
3. Experimentos E0, E1/E2 y E4 completos (ver `PLAN.md`) con curvas de aprendizaje y tabla comparativa.
4. Análisis de errores (por especie, por sitio) y de limitaciones, con VRAM, latencia y costo.
5. Demo Gradio funcionando: sube un clip → especies probables con probabilidad.
6. Informe final, póster en inglés, fichas de ≥ 5 papers, repositorio limpio con README.
