# Artículos y recursos

La rúbrica pide análisis documentado de **≥ 5 papers en inglés** de alto impacto (Scopus, IEEE Xplore o arXiv) para el nivel «Excelente», con fichas de análisis. Citas en APA 7.ª ed. **El equipo debe leer los papers y escribir sus fichas con análisis propio**: aquí solo hay datos verificados para orientarse.

Estado: **verificado** = se abrió la página/PDF y se extrajeron los datos que aparecen abajo. **candidato** = apareció en una búsqueda, **no** se leyó; ábrelo y confirma autores, año y contenido antes de citarlo.

## Verificados

### 1. AST: Audio Spectrogram Transformer (verificado)

Gong, Y., Chung, Y.-A., & Glass, J. (2021). AST: Audio Spectrogram Transformer. *Proc. Interspeech 2021*. arXiv:2104.01778.
https://arxiv.org/abs/2104.01778 · https://www.isca-archive.org/interspeech_2021/gong21b_interspeech.html

- Propone el primer modelo de clasificación de audio **sin convoluciones, solo atención**, aplicado sobre espectrogramas.
- Resultados que reporta: 0.485 mAP en AudioSet, 95.6% de exactitud en ESC-50 y 98.1% en Speech Commands V2.
- Uso en el proyecto: justifica la arquitectura (Encoder-only tipo ViT para audio) y el checkpoint de partida. *No confirmado en esta revisión:* los detalles del preentrenamiento con ImageNet; lee el paper completo.

### 2. BirdSet (verificado)

Rauch, L., Schwinger, R., Wirth, M., Heinrich, R., Huseljic, D., Herde, M., Lange, J., Kahl, S., Sick, B., Tomforde, S., & Scholz, C. (2025). BirdSet: A large-scale dataset for audio classification in avian bioacoustics. *ICLR 2025*. arXiv:2403.10380.
https://arxiv.org/pdf/2403.10380

- Colección de referencia para clasificación de sonidos de aves: entrenamiento con grabaciones focales de Xeno-canto (> 6,800 horas, casi 10,000 clases) y evaluación con soundscapes de 8 sitios (> 400 horas, ~170,000 vocalizaciones anotadas).
- Métricas: cmAP, AUROC y top-1. Compara AST, EfficientNet, ConvNext, EAT, W2V2 y Perch.
- Hallazgos que reporta: el entrenamiento a gran escala suele superar al ajuste fino sobre subconjuntos; los modelos basados en espectrograma como AST y ConvNext suelen superar a EfficientNet.
- **Incluye nuestro dataset** como conjunto de prueba «PER» (21 h, 132 clases, 15,120 segmentos de 5 s). Resultados en PER (entrenamiento con Xeno-canto, media de semillas): AST cmAP 0.18, AUROC 0.72, top-1 0.40; ConvNext 0.19 / 0.72 / 0.36; EfficientNet 0.17 / 0.71 / 0.38; Perch 0.18 / 0.70 / 0.48. Lo describe como uno de los conjuntos más difíciles por vocalizaciones solapadas y ruido de fondo propio del lugar.

### 3. Overview of BirdCLEF 2020 (verificado)

Kahl, S., Clapp, M., Hopping, W., Goëau, H., Glotin, H., Planqué, R., … Joly, A. (2020). Overview of BirdCLEF 2020: Bird sound recognition in complex acoustic environments. *CLEF 2020 Working Notes*.
https://www.imageclef.org/system/files/LifeCLEF_2020_BirdCLEF_Overview.pdf · https://ir.webis.de/anthology/2020.clef_conference-2020w.125/

- Tarea: entrenar con grabaciones focales y detectar especies en soundscapes por intervalos de 5 s. Prueba con 153 soundscapes de 10 minutos (25.5 h) en 4 sitios, entre ellos Inkaterra Reserva (Perú).
- Mejor cmAP por sitio: 0.33 (High Sierra Nevada, EE. UU.), 0.21 (Hesse, Alemania), 0.18 (Ithaca, EE. UU.) y 0.07 (Inkaterra, Perú, con 2.05 especies por intervalo de 5 s). El sitio peruano fue el más difícil.
- Concluye que los resultados dejan margen considerable de mejora.
- *Nota:* la lista de autores sale de la cita incluida en la descripción oficial del dataset (con «…» donde esa cita abrevia); **completa la lista de autores desde el PDF** antes de la cita final en APA.

### 4. Descripción del dataset (verificado)

Hopping, W. A., Kahl, S., & Klinck, H. (2022). *A collection of fully-annotated soundscape recordings from the Southwestern Amazon Basin* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.7079124. Es un recurso de datos, no un paper revisado por pares; úsalo como fuente del dataset y para la sección de datos, y **no lo cuentes entre los 5 papers**.

### 5. Checkpoint y documentación de Hugging Face (verificado)

`MIT/ast-finetuned-audioset-10-10-0.4593` (licencia BSD-3-Clause, 86.6 M parámetros). https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593
Documentación de `ASTFeatureExtractor` / `ASTForAudioClassification`: https://huggingface.co/docs/transformers/model_doc/audio-spectrogram-transformer
Valores por defecto del extractor: 16 kHz, 128 bins mel, `max_length` 1024, normalización con media −4.2677393 y desviación 4.5689974 (AudioSet). La documentación recomienda calcular estadísticas propias al ajustar con datos propios y no detalla el multietiqueta en AST: verifícalo con una prueba.

## Candidatos (aparecieron en búsquedas; **no leídos**)

| Título tal como apareció | Enlace | Por qué podría servir |
|---|---|---|
| Recognizing bird species in diverse soundscapes under weak supervision | https://arxiv.org/pdf/2107.07728 | Enfoque ganador de BirdCLEF con supervisión débil; posible fuente de ideas para etiquetas débiles |
| Recognizing Birds from Sound – The 2018 BirdCLEF Baseline System | https://arxiv.org/pdf/1804.07177 | Baseline CNN clásico para comparar con nuestra CNN (E4) |

Para completar los 5 papers puedes buscar (y verificar) además: el artículo de SpecAugment (aumento de datos sobre espectrogramas), el de Vision Transformer (arquitectura en la que se inspira AST) y trabajos de bioacústica con Transformers de 2023–2026. No cites nada que no hayas abierto.

## Plantilla de fichas

`docs/fichas_papers/TEMPLATE.md`. Una ficha por paper, escrita por un integrante del equipo con su propio análisis crítico.
