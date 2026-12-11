# Ficha de análisis de paper

**Integrante responsable:** Brayan  **Fecha de lectura:** 11/12/2026

## Referencia (APA 7.ª ed.)

Kahl, S., Wilhelm-Stein, T., Klinck, H., Kowerko, D., & Eibl, M. (2018). *Recognizing birds from sound: The 2018 BirdCLEF baseline system*. arXiv:1804.07177. https://arxiv.org/abs/1804.07177

## Datos de verificación

- Fuente donde se consultó: arXiv (versión HTML en ar5iv)
- Enlace abierto y leído completo: sí
- Idioma: inglés

## 1. Problema que resuelve

Identificar especies de aves en grabaciones de audio con redes neuronales, como apoyo al monitoreo de biodiversidad. Los autores publican un sistema de referencia (baseline) con CNN y su código, para que los participantes del reto BirdCLEF 2018 partan de un punto común.

## 2. Método / arquitectura

Trata la clasificación de audio como un problema de imágenes: extrae espectrogramas log-mel de fragmentos de 1 segundo (con filtros pasa-altos y pasa-bajos de 300 Hz y 15 kHz) y descarta con una regla de relación señal-ruido los fragmentos sin canto probable. La red es una CNN clásica de 7 capas con pesos, totalmente convolucional (11,454,236 parámetros), con normalización por lotes, ReLU, convolución 1x1 y pooling global, y salida softmax de 1500 clases. Se entrena con Adam y una tasa de aprendizaje cosenoidal desde 0.001. En prueba se agregan las predicciones de los fragmentos de una grabación con un pooling exponencial medio.

## 3. Datos y protocolo de evaluación

Entrenamiento: 36,493 grabaciones monofónicas de Sudamérica (1500 especies) de xeno-canto, con gran desbalance de clases; se extraen 521,873 espectrogramas. Prueba del reto: 12,347 grabaciones de xeno-canto y 6.5 h de soundscapes anotados de Colombia y Perú. Los autores validan localmente con el 10 % de los datos de entrenamiento (4,399 archivos, las 1500 especies) y usan un subconjunto de 250 clases y 500 archivos para buscar hiperparámetros. Métrica: Mean Label Ranking Average Precision (MLRAP).

## 4. Resultados principales (con cifras del paper)

- Modelo simple: MLRAP 0.451 en el subconjunto 250/500.
- Con normalización por lotes: 0.474; con aumento de datos: 0.679 (el mayor salto); con el doble de filtros: 0.695; con max pooling: 0.720; con post-pooling: 0.731.
- Mejor modelo único en la validación completa (1500 clases): MLRAP 0.535 tras 70 épocas. Mejor ensamble de 7 instantáneas del entrenamiento: 0.564.
- El aumento de datos (desplazamiento vertical del 10 % y mezcla de fragmentos de ruido) actúa como un regularizador muy eficaz; el dropout no mejoró.

## 5. Limitaciones y supuestos

- Declaradas por los autores: es una línea base; proponen redes más profundas (DenseNet, WideResNet), ajustar la extracción del espectrograma (p. ej. PCEN en vez de log-amplitud) y usar metadatos (hábitat, época del año). Reconocen que el pooling exponencial puede no servir en soundscapes, donde el intervalo de predicción es de solo 5 s.
- Detectadas por mí: la validación local sale del mismo conjunto de xeno-canto, no de soundscapes, así que no mide el cambio de dominio; la métrica (MLRAP) no es el cmAP que usamos nosotros, por lo que las cifras no son comparables; el código usa Theano y Lasagne, librerías hoy descontinuadas.

## 6. Relación con nuestro proyecto

- Tomamos: la idea de convertir el audio en espectrogramas log-mel y tratarlo como imagen (lo que hacen nuestro E4 y el AST), y la importancia del aumento de datos (aquí fue lo que más mejoró el resultado).
- Descartamos: los fragmentos de 1 s (usamos ventanas de 5 s con etiquetas multietiqueta) y la métrica MLRAP (usamos cmAP, AUROC, F1 macro y top-1).
- Sirve como referencia histórica de una CNN para aves; nuestro E4 (EfficientNet-B0) es una CNN más moderna con transfer learning de ImageNet.

## 7. Crítica personal

Lo que me convenció es que el paper deja a la vista el proceso: la tabla de búsqueda de hiperparámetros muestra qué aportó cada cambio, y el aumento de datos fue el salto más grande (MLRAP de 0.474 a 0.679). Me sirve porque en E4 también vi que un ajuste (el learning rate) movía el resultado más que otras decisiones.

Lo que no me convenció es la validación: sale del mismo conjunto de xeno-canto, no de soundscapes, así que no mide el cambio de dominio que es lo difícil de este problema. Además trabajan con fragmentos de 1 segundo y una métrica distinta (MLRAP), por lo que sus cifras no se pueden comparar con nuestro cmAP. En mi análisis de errores de E4 vi que el rendimiento cambia según el sitio (cmAP 0.216 en S06 y 0.255 en S08), algo que una validación mezclada no habría mostrado.

Yo validaría siempre con sitios separados, como hacemos nosotros, y lo usaría solo como referencia histórica de una CNN para aves.

## 8. Tres preguntas que podrían hacerte en la sustentación

_Propuestas; ensaya tus respuestas._
1. ¿Qué aporta este baseline frente a nuestro E4, si ambos son CNN sobre espectrogramas?
2. ¿Por qué el aumento de datos fue lo que más mejoró el resultado en este paper?
3. ¿Por qué no podemos comparar su MLRAP de 0.535 con nuestro cmAP?
