# Ficha de análisis de paper

**Integrante responsable:** Brayan  **Fecha de lectura:** 04/12/2026

> BORRADOR: las secciones 1 a 6 se armaron con el texto del paper (versión HTML v6 de arXiv) y solo con cifras que aparecen en él. La sección 7 se redactó con apoyo de Claude a partir de los resultados propios de E4; léela y ajústala con tus palabras. La sección 8 son propuestas.

## Referencia (APA 7.ª ed.)

Rauch, L., Schwinger, R., Wirth, M., Heinrich, R., Huseljic, D., Herde, M., Lange, J., Kahl, S., Sick, B., Tomforde, S., & Scholz, C. (2025). BirdSet: A large-scale dataset for audio classification in avian bioacoustics. *The Thirteenth International Conference on Learning Representations (ICLR 2025)*. arXiv:2403.10380. https://arxiv.org/abs/2403.10380

## Datos de verificación

- Fuente donde se consultó: arXiv (versión v6, 18/05/2025). El comentario de arXiv indica «accepted as spotlight @ICLR2025».
- Enlace abierto y leído completo: sí, el texto principal; **el apéndice no se pudo leer** (ahí están los hiperparámetros).
- Idioma: inglés

## 1. Problema que resuelve

En bioacústica de aves no hay un benchmark estándar y de acceso libre: cada estudio arma sus propios datos de entrenamiento y prueba, así que los resultados no se pueden comparar. BirdSet propone una colección grande de datos y un protocolo común de clasificación multietiqueta.

## 2. Método / arquitectura

No propone un modelo nuevo: propone el conjunto de datos y el protocolo, y compara modelos existentes.
- Datos de entrenamiento: grabaciones focales de Xeno-Canto (más de 6,800 horas, casi 10,000 clases). Datos de prueba: ocho conjuntos de soundscapes con etiquetas fuertes (más de 400 horas, unas 170,000 vocalizaciones anotadas).
- Modelos comparados: EfficientNet y ConvNext (CNN sobre espectrogramas), AST (ViT sobre espectrogramas), EAT y W2V2 (transformers sobre forma de onda), y Perch solo en inferencia. AST y EAT parten de pesos preentrenados en AudioSet.
- Tres escenarios de entrenamiento: grande (lt, sobre XCL), medio (mt, sobre XCM) y dedicado (dt, ajuste fino con subconjuntos de cada conjunto de prueba).

## 3. Datos y protocolo de evaluación

- Los soundscapes se dividen en segmentos de 5 s; una vocalización cuenta si dura más de 0.5 s dentro del segmento.
- Métricas independientes del umbral: cmAP, AUROC y T1-Acc (top-1).
- Aumentos de datos del protocolo: desplazamiento temporal, ruido de fondo, multi-label mixup y segmentos sin canto (VOX).
- Validación en POW para lt y mt; en dt se reserva el 20 % del entrenamiento. Se guarda un checkpoint por época y se elige el de menor pérdida de validación.
- Semillas: tres para mt y lt, cinco para dt; se reporta la media.

## 4. Resultados principales (cifras del paper)

Conjunto PER (el más relacionado con nuestro dataset), Tabla 3 del paper:

| Modelo | cmAP | AUROC | T1-Acc |
|---|---|---|---|
| EfficientNet | 0.17 | 0.71 | 0.38 |
| ConvNext | 0.19 | 0.72 | 0.36 |

Medias en el escenario lt (todos los conjuntos de prueba): EfficientNet cmAP 0.32, AUROC 0.84, T1-Acc 0.53; ConvNext cmAP 0.36, AUROC 0.85, T1-Acc 0.51.
Afirmaciones del texto: modelos complejos como AST o ConvNext rinden mejor que EfficientNet en lt; ajustar AST y W2V2 en dt es menos efectivo que usar modelos entrenados en lt o mt; PER y UHH son difíciles por solapamiento de vocalizaciones y ruido de fondo propio del sitio.
**Pendiente de verificar:** las cifras de AST y los datos del conjunto PER (horas, número de clases, país). Aparecen en `docs/PAPERS.md`, pero no se pudieron confirmar en el texto leído.

## 5. Limitaciones y supuestos

Declaradas por los autores: no analizan qué características del dataset afectan el rendimiento (por ejemplo, la robustez de los modelos); no incluyen los transformers de audio más recientes ni investigan a fondo el efecto del preentrenamiento; el trabajo futuro es ampliar el benchmark con aprendizaje autosupervisado. El apéndice con los hiperparámetros no se leyó.
Las que detectas tú: _(completa tras leer)_.

## 6. Relación con nuestro proyecto

- Es el paper más cercano a E4: compara EfficientNet contra modelos de espectrograma basados en Transformer en un dataset que incluye soundscapes de la Amazonía.
- Su protocolo coincide con el nuestro en lo esencial: segmentos de 5 s, multietiqueta y métricas cmAP, AUROC y top-1.
- Nuestros resultados de E4 (test cmAP 0.244, AUROC 0.737, top-1 0.684) **no son comparables directamente** con los de PER: ellos entrenan con Xeno-Canto (grabaciones focales) y nosotros con soundscapes del propio dataset por partición de sitios. Sirven como orden de magnitud, no como comparación de igual a igual.
- Tomamos: las métricas y el criterio de evaluación por segmentos de 5 s. Descartamos: el entrenamiento con Xeno-Canto, que está fuera de nuestro alcance.

## 7. Crítica personal

Lo que me convenció: BirdSet resuelve un problema real de este campo, que cada estudio evalúa con sus propios datos y no se pueden comparar. Fija un protocolo común (segmentos de 5 s, multietiqueta, métricas que no dependen del umbral) y lo publica con código abierto. Además incluye soundscapes de la Amazonía, y es el mismo tipo de evaluación que usamos nosotros, así que me sirve como referencia.

Lo que no me convenció del todo: el texto principal dice que modelos como AST o ConvNext rinden mejor que EfficientNet, pero no indica el learning rate, el optimizador ni las épocas usadas para cada modelo; los remite al apéndice y al repositorio, que yo no pude leer. Mi propia experiencia en E4 me hace desconfiar de esa comparación sin ver esos datos: con el learning rate de configuración (2e-5, pensado para AST), EfficientNet-B0 llegó a un cmAP de validación de 0.292 tras 15 épocas, mientras que con 3e-4 llegó a 0.358 en solo 3 épocas. Es decir, el learning rate cambió el resultado más que el número de épocas, y si cada arquitectura no se ajusta por separado, la diferencia entre ellas puede ser en parte un efecto del ajuste. No digo que sus conclusiones sean falsas; digo que con lo que leí no puedo comprobar si el ajuste fue justo para todos.

Otra diferencia importante: ellos entrenan con grabaciones focales de Xeno-Canto y evalúan en soundscapes (cambio de dominio), y nosotros entrenamos y evaluamos con soundscapes del mismo dataset, separados por sitio. Por eso sus cifras sirven como orden de magnitud, no como comparación directa con las nuestras.

Qué cambiaría: ajustar el learning rate por arquitectura antes de compararlas, reportar la variación entre semillas (ellos promedian tres o cinco; yo solo corrí una) y aislar el efecto del preentrenamiento, que los propios autores reconocen que no investigan a fondo.

## 8. Tres preguntas que podrían hacerte en la sustentación

_Propuestas; ensaya tus respuestas._
1. ¿Por qué usaron EfficientNet-B0 como arquitectura alternativa y no otra CNN?
2. ¿Por qué sus cifras de BirdSet no se pueden comparar directamente con las de ustedes?
3. ¿Qué indica que el cmAP de entrenamiento (0.63) sea mucho mayor que el de validación (0.29) en E4?
