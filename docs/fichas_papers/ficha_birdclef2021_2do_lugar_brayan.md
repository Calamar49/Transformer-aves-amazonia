# Ficha de análisis de paper

**Integrante responsable:** Brayan  **Fecha de lectura:** 11/12/2026

## Referencia (APA 7.ª ed.)

Henkel, C., Pfeiffer, P., & Singer, P. (2021). Recognizing bird species in diverse soundscapes under weak supervision. *CLEF 2021: Conference and Labs of the Evaluation Forum*. arXiv:2107.07728. https://arxiv.org/abs/2107.07728

## Datos de verificación

- Fuente donde se consultó: arXiv (versión HTML en ar5iv)
- Enlace abierto y leído completo: sí
- Idioma: inglés

## 1. Problema que resuelve

Reconocer especies de aves en soundscapes largos usando para entrenar solo grabaciones cortas de xeno-canto con etiquetas débiles (sin tiempos). La dificultad es generalizar de datos de aficionados, con etiquetas ruidosas, a grabaciones de grabadoras autónomas evaluadas por ventanas de 5 s. Es la solución de segundo lugar en BirdCLEF 2021.

## 2. Método / arquitectura

Ensamble de CNN con backbones preentrenados en ImageNet (ResNet, EfficientNetV2 y NFNet de `timm`) sobre espectrogramas mel. Cada muestra es un recorte aleatorio de 30 s, que se divide en seis partes de 5 s para el mixup (entre grabaciones y dentro de una grabación); luego se vuelve a unir y se aplica pooling de media generalizada (GeM) antes de una cabeza lineal de 397 clases. Entrenan con entropía cruzada binaria (multietiqueta, la unión de etiquetas primarias y secundarias) y Adam con coseno. Para el ruido de etiquetas: ponderan cada muestra por su calificación de calidad, usan suavizado de etiquetas unilateral (0.01 a 0.025) y mezclan ruido de fondo sin aves. Añaden un clasificador binario de presencia de aves y un umbral basado en percentil, más posprocesamiento con metadatos de lugar y fecha.

## 3. Datos y protocolo de evaluación

Entrenamiento: unas 63,000 grabaciones cortas de xeno-canto (397 especies). Prueba: unos 80 soundscapes de 10 min de cuatro sitios (Colombia, Costa Rica, Sierra Nevada y Sapsucker Woods), con predicción por ventana de 5 s. Para validar usan 20 soundscapes de dos sitios, quitan 3 sin cantos (CV-3) y aplican remuestreo bootstrap. Métrica del reto: F1 micro por fila.

## 4. Resultados principales (con cifras del paper)

- Ensamble final (9 modelos, cada uno con 6 semillas): CV 0.8000, tabla pública 0.7998, tabla privada 0.6893, segundo lugar (el primero obtuvo 0.6932).
- Mejores modelos individuales: `ch-12-v25g` (EfficientNetV2-S) con CV 0.7975 y privada 0.6845; `ps-12-v21` (NFNet) con privada 0.6846.
- Bootstrap de validación: media 0.800, desviación estándar 0.0365, mínimo 0.706 y máximo 0.906.
- Umbral por percentil: 0.9987 en validación y 0.9981 en la prueba.

## 5. Limitaciones y supuestos

- Declaradas por los autores: la validación local no generalizó bien, porque la puntuación privada (0.689) quedó muy por debajo de la validación (0.800), incluso del límite inferior del bootstrap; no pueden juzgar bien la presencia de aves en dos de los sitios de prueba; no saben cómo se dividieron público y privado.
- Detectadas por mí: el ensamble es muy costoso (9 modelos por 6 semillas) y poco práctico para un proyecto con GPU limitada; usan metadatos de lugar y fecha, que no tenemos; ajustaron el percentil con la tabla pública (de 0.9987 a 0.9981), una forma de ajustar sobre datos de prueba; la métrica es F1 micro por umbral duro y no cmAP, así que sus cifras no se comparan con las nuestras.

## 6. Relación con nuestro proyecto

- Tomamos: el uso de un backbone de `timm` preentrenado en ImageNet con entropía cruzada binaria multietiqueta, igual que nuestro E4 con EfficientNet-B0; el suavizado de etiquetas y el mixup como ideas de regularización; y la advertencia de que una buena validación local no garantiza buen resultado en sitios nuevos, que justifica nuestra partición por sitio.
- Descartamos: el ensamble grande, los metadatos de lugar y fecha, el clasificador binario auxiliar y el posprocesamiento específico de la competencia, por costo y alcance.
- Respalda lo que vimos en E4: que un solo número de validación no basta, y que el rendimiento cambia por sitio.

## 7. Crítica personal

Lo que más me convenció es la honestidad con la validación: los autores reconocen que su puntuación privada (0.689) quedó por debajo incluso del mínimo de su bootstrap (0.706), es decir, que la validación local no predijo bien el sitio nuevo. Eso respalda nuestra decisión de partir por sitio y de reportar la variación entre sitios, y se parece a lo que vi en E4 con S06 y S08.

Lo que no me convenció es que el resultado dependa de un ensamble enorme (9 modelos con 6 semillas cada uno), que con una GPU de 6 GB no sería viable, y de metadatos de lugar y fecha que nosotros no usamos. También ajustaron el percentil de decisión mirando la tabla pública, que es una forma de afinar con datos de prueba, algo que nosotros evitamos al elegir el umbral solo con validación.

De este paper tomaría las ideas baratas: usar un backbone preentrenado en ImageNet con pérdida binaria multietiqueta (lo que ya hace mi E4), el suavizado de etiquetas y el mixup. El ensamble y el posprocesamiento con metadatos los dejaría fuera.

## 8. Tres preguntas que podrían hacerte en la sustentación

_Propuestas; ensaya tus respuestas._
1. ¿Por qué la puntuación privada fue mucho menor que la de validación y qué nos enseña para nuestra partición por sitio?
2. ¿Qué técnicas usaron para manejar las etiquetas ruidosas y cuál usaríamos nosotros?
3. ¿Por qué no usamos un ensamble como ellos?
