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

De BirdSet, lo que más me sirvió fue tener una cancha pareja para comparar: ventanas de 5 segundos, clasificación multietiqueta y métricas que no dependen de un umbral fijo. Gracias a eso pude contrastar mis resultados con una referencia externa. También suma mucho que incluya soundscapes de la Amazonía, porque es justo el tipo de audio que manejamos nosotros.

Donde sí tengo mis reservas es en cómo comparan las arquitecturas. En el artículo principal afirman que AST y ConvNeXt superan a EfficientNet, pero no dicen con qué learning rate, optimizador ni cuántas épocas entrenaron cada modelo; mandan todo eso a un apéndice que no pude revisar. Lo que vi en mi experimento E4 me hace ruido: dejando el learning rate de la configuración base (2e-5, pensado para AST), EfficientNet-B0 llegó a un cmAP de validación de 0.292 tras 15 épocas. En cambio, subiéndolo a 3e-4, saltó a 0.358 en apenas 3 épocas. Como probé con una sola semilla, lo tomo como una pista y no como algo definitivo, pero deja claro que tunear el learning rate puede pesar tanto como cambiar de arquitectura.

Además, sus números no se pueden comparar directo con los nuestros. Ellos entrenan usando grabaciones focales de Xeno-Canto y recién evalúan en soundscapes; nosotros entrenamos y evaluamos directo sobre soundscapes del mismo dataset, separando por sitio. Por eso, sus cifras me sirven solo para tener una idea del orden de magnitud.

Si estuviera en mis manos cambiar el experimento, ajustaría el learning rate por separado para cada arquitectura antes de compararlas, mediría la variación usando varias semillas (yo solo corrí una) y buscaría aislar cuánto aporta realmente el preentrenamiento.

## 8. Tres preguntas que podrían hacerte en la sustentación

**1. ¿Por qué usaron EfficientNet-B0 como arquitectura alternativa y no otra CNN?**

Por tres motivos prácticos. Primero, BirdSet ya la evalúa frente a AST en este dataset, lo que ancla nuestra prueba a la literatura. Segundo, pesa unos 4 millones de parámetros y cabe fácil en mi GPU de 6 GB usando apenas 2 GB de VRAM. Tercero, viene preentrenada (en ImageNet) igual que AST (en AudioSet) en E0–E2; así aislamos el cambio de arquitectura (Transformer vs. CNN) manteniendo el mismo esquema de transfer learning. Evaluamos usar PANNs CNN14 —más adecuada por estar preentrenada en audio—, pero requería dependencias externas y no nos daba el tiempo.

**2. ¿Por qué sus cifras de BirdSet no se pueden comparar directamente con las de ustedes?**

Porque el planteamiento experimental es otro. Ellos entrenan con audios focales de Xeno-Canto y evalúan en soundscapes, metiendo un salto de dominio. Nosotros entrenamos y evaluamos dentro de soundscapes del mismo dataset, divididos por sitio. Por eso sus métricas (como un cmAP de 0.18) son solo una referencia de magnitud: tener puntajes más altos no implica un modelo superior, sino una tarea distinta.

**3. ¿Qué indica que el cmAP de entrenamiento (0.63) sea mucho mayor que el de validación (0.29) en E4?**

Apunta a sobreajuste hacia los sitios de entrenamiento o a diferencias acústicas reales entre ubicaciones; con una sola corrida no puedo aislar qué pesa más. Lo concreto es que la pérdida de validación se estanca desde la época 2 mientras el entrenamiento sigue subiendo. Como validación y prueba usan sitios distintos, esa brecha por sí sola no prueba sobreajuste, pero el análisis de errores confirma que el desempeño varía por ubicación (0.216 en S06 frente a 0.255 en S08).

**Otras preguntas posibles**

**¿Por qué elegiste 3e-4 como learning rate?**

Por el cmAP de validación en la época 3: marcó 0.358 frente a 0.346 con 1e-3. Lo decidí mirando solo validación para no contaminar el conjunto de prueba. Al ser una semilla y 3 épocas, no afirmo que sea el valor óptimo, pero sí supera claramente al 2e-5 inicial.

**¿Qué harías con más tiempo?**

Correría E4 completo usando 3e-4 y tres semillas distintas para confirmar si la mejora es estable y medir su varianza. Mi resultado oficial sigue siendo el de 2e-5 a 15 épocas, y ese número subestima lo que realmente rinde EfficientNet-B0.
