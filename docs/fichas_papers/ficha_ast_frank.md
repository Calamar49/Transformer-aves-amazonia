# Ficha de análisis de paper

**Integrante responsable:** Frank  **Fecha de lectura:** 11/12/2026

## Referencia (APA 7.ª ed.)

Gong, Y., Chung, Y.-A., & Glass, J. (2021). AST: Audio spectrogram transformer. En *Proceedings of Interspeech 2021* (pp. 571–575). International Speech Communication Association. https://doi.org/10.21437/Interspeech.2021-698

## Datos de verificación

- Fuente donde se consultó (Scopus / IEEE Xplore / arXiv): arXiv, [versión 3](https://arxiv.org/abs/2104.01778).
- Enlace abierto y leído completo: [pendiente de Frank]. [PDF de arXiv](https://arxiv.org/pdf/2104.01778)
- Idioma: inglés

## 1. Problema que resuelve (2–3 líneas)

¿Puede un Transformer clasificar audio directamente a partir de un espectrograma sin depender de una red convolucional para extraer características? El artículo prueba esa idea en tareas de eventos sonoros, sonidos ambientales y comandos de voz. [Artículo, §1](https://arxiv.org/pdf/2104.01778#page=1)

## 2. Método / arquitectura (qué propone y en qué se diferencia)

AST divide un espectrograma log-mel de 128 bandas en parches de 16 × 16 con un solapamiento de 6 posiciones por eje. Proyecta los parches a vectores de 768 dimensiones, añade representaciones posicionales aprendibles y aplica autoatención desde el primer bloque de un codificador de 12 bloques y 12 cabezas de atención. La salida del token `[CLS]` alimenta el clasificador.

Para transferir pesos de DeiT preentrenado en ImageNet, los autores promedian los pesos de entrada de los canales RGB, recortan e interpolan las representaciones posicionales y reinicializan el clasificador. [Artículo, §2](https://arxiv.org/pdf/2104.01778#page=2)

## 3. Datos y protocolo de evaluación (dataset, tamaño, particiones, métricas)

- **AudioSet.** Clips multietiqueta de 10 s con 527 clases. Se comparan los conjuntos oficiales de entrenamiento balanceado (aprox. 22 000 clips) y completo (aprox. 2 millones), ambos sobre la misma partición de evaluación (aprox. 20 000). La métrica principal es mAP. [Artículo, §3.1](https://arxiv.org/pdf/2104.01778#page=3)
- **ESC-50.** 2 000 grabaciones ambientales de 5 s en 50 clases. Se usa exactitud con validación cruzada de 5 particiones.
- **Speech Commands V2.** 105 829 grabaciones de 1 s en 35 clases, con 84 843 para entrenamiento, 9 981 para validación y 11 005 para prueba. Se selecciona el modelo en validación y se reporta la exactitud en prueba. Los autores repiten los experimentos con tres semillas. [Artículo, §3.2](https://arxiv.org/pdf/2104.01778#page=4)

## 4. Resultados principales (con cifras del paper)

- **AudioSet.** Con el conjunto completo, un AST individual con pesos promediados obtuvo 0,459 mAP frente a 0,444 de PSLA individual. El ensamble AST de seis modelos llegó a 0,485. En el conjunto balanceado, la inicialización con ImageNet obtuvo 0,347 mAP frente a 0,148 con inicialización aleatoria. [Artículo, tablas 1 y 2](https://arxiv.org/pdf/2104.01778#page=3)
- **ESC-50 y Speech Commands V2.** En ESC-50, la exactitud fue de 88,7 ± 0,7 % con inicialización de ImageNet y de 95,6 ± 0,4 % al incorporar AudioSet. En Speech Commands V2, esas configuraciones obtuvieron 98,11 ± 0,05 % y 97,88 ± 0,03 %, respectivamente. [Artículo, tabla 7](https://arxiv.org/pdf/2104.01778#page=4)

## 5. Limitaciones y supuestos (los que declaran los autores y los que detectas tú)

Los autores señalan que el solapamiento alarga la secuencia y que el costo de la atención crece cuadráticamente con su longitud. En AudioSet completo, pasar de parches sin solapamiento a la configuración elegida elevó la secuencia de 512 a 1 212 parches y el mAP de 0,451 a 0,459. La elección de parches cuadrados también depende de la disponibilidad de pesos compatibles de ImageNet. [Artículo, tablas 5 y 6](https://arxiv.org/pdf/2104.01778#page=4)

El protocolo mide clasificación por clip. Para estimar la generalización a sitios de grabación no vistos o la detección de especies con pocas ventanas positivas, hace falta una evaluación específica como la de nuestro proyecto. El artículo tampoco compara cuántos bloques conviene descongelar durante el ajuste fino. [Artículo, §3](https://arxiv.org/pdf/2104.01778#page=3)

## 6. Relación con nuestro proyecto (qué tomamos, qué descartamos y por qué)

- **Qué tomamos.** E1 parte del AST ajustado en AudioSet, reemplaza la cabeza por una de 29 especies y entrena esa cabeza junto con los últimos 4 bloques. Actualiza 28 375 325 de 86 211 101 parámetros. Esto permite adaptar parte de la representación a los paisajes sonoros amazónicos con menos parámetros entrenables que un ajuste completo. Usamos ventanas multietiqueta de 5 s y separamos por sitio para evaluar en ubicaciones que quedaron fuera del entrenamiento. Fuentes: `configs/default.yaml`, `src/models.py` y `outputs/results/e1_frank.csv`.
- **Qué descartamos.** E1 usa un solo modelo y el protocolo local. Los resultados de AudioSet y el 0,485 mAP del ensamble sirven como contexto de la arquitectura. Una comparación directa con nuestro cmAP mezclaría tareas, clases y particiones diferentes.
- **Resultado local.** Con la semilla 42 y 6 épocas, E1 obtuvo 0,378 cmAP en validación y 0,294 en prueba. En prueba obtuvo además 0,788 de AUROC macro, 0,251 de F1 macro con el umbral de 0,10 elegido en validación y 0,695 de top-1. El cmAP de prueba fue 0,199 en E0, que entrenó solo la cabeza, y 0,347 en E2, que ajustó todo el modelo. Son resultados de una semilla por variante. La variación entre semillas queda [verificar]. Fuentes: `outputs/results/e1_frank.csv`, `outputs/results/e0_joseph.csv` y `outputs/results/e2_cuchuyrrumi.csv`.

### cmAP: por qué es nuestra métrica principal

El cmAP (*class-wise mean Average Precision*) se calcula en dos pasos: (1) para cada especie se ordenan las ventanas por probabilidad y se obtiene su Average Precision (AP); (2) se promedian las AP de las especies. En nuestro código (`src/metrics.py`, `cmap_score`) las especies sin ningún positivo en el conjunto evaluado se excluyen del promedio.

- **Equilibrado:** cada especie pesa lo mismo, tenga muchas o pocas ventanas, así que acertar solo las especies frecuentes no basta.
- **Estricto:** cada falsa alarma colocada por encima de una detección real baja la AP, y una especie mal reconocida baja el promedio aunque las demás vayan bien.
- **Sin umbral:** evalúa el orden de las probabilidades, por lo que no depende del corte elegido (a diferencia del F1).
- **Adecuado a la tarea:** funciona con clasificación multietiqueta y clases desbalanceadas, y permite comparar E0, E1, E2 y E4 con el mismo criterio. BirdSet, referencia en bioacústica de aves, también lo usa.

**Su límite:** una especie con muy pocos positivos en prueba (como `plupig2`, con una sola ventana) hace que su AP sea inestable y pese tanto como las demás. Por eso se reporta junto con AUROC, F1 macro, top-1 y el AP por especie con su soporte.

| Experimento (prueba) | cmAP |
|---|---|
| E0 (solo cabeza) | 0,199 |
| E4 (EfficientNet-B0) | 0,244 |
| **E1 (últimos 4 bloques)** | **0,294** |
| E2 (modelo completo) | 0,347 |

## 7. Crítica personal

La ablación de ImageNet me parece la evidencia más convincente porque compara el mismo AST con dos inicializaciones y muestra dónde pesa más el preentrenamiento. Para E1, la mejora frente a E0 justifica estudiar el ajuste parcial, aunque el promedio oculta resultados muy distintos por especie. Por ejemplo, `plupig2` tuvo AP de 0,003 y una sola ventana positiva en prueba, frente a 764 ventanas positivas de entrenamiento. Ese soporte de prueba es demasiado bajo para sacar una conclusión estable sobre esa especie. Fuente: `outputs/results/error_e1_frank_especies.csv`.

Compararía la cabeza sola, el ajuste de los últimos dos y cuatro bloques y el ajuste completo con las mismas semillas, particiones y GPU. Reportaría la dispersión del cmAP, el AP por especie junto con su soporte y la memoria de entrenamiento. Así podría juzgar si el rendimiento de cuatro bloques compensa su costo y si la mejora se sostiene en los sitios de prueba.

## 8. Tres preguntas que podrían hacerte en la sustentación

1. ¿Qué demuestra la ablación de ImageNet y qué evidencia adicional haría falta para justificar descongelar cuatro bloques?
2. ¿Por qué el 0,485 mAP de AudioSet y el 0,294 cmAP de prueba de E1 no se pueden interpretar como una diferencia de rendimiento entre modelos?
3. ¿Cómo comprobarías si la mejora de E1 frente a E0 se sostiene entre semillas, sitios y especies con poco soporte?