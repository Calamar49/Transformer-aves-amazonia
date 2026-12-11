# Ficha de análisis de paper

**Integrante responsable:** Brayan  **Fecha de lectura:** 11/12/2026

## Referencia (APA 7.ª ed.)

Park, D. S., Chan, W., Zhang, Y., Chiu, C.-C., Zoph, B., Cubuk, E. D., & Le, Q. V. (2019). SpecAugment: A simple data augmentation method for automatic speech recognition. arXiv:1904.08779. https://arxiv.org/abs/1904.08779 (el paper se presentó en Interspeech 2019; confirmar la referencia final antes de citar)

## Datos de verificación

- Fuente donde se consultó: arXiv (versión HTML en ar5iv)
- Enlace abierto y leído completo: sí (las referencias bibliográficas quedaron cortadas en la lectura, pero el cuerpo del paper se leyó completo)
- Idioma: inglés

## 1. Problema que resuelve

Los modelos de reconocimiento de voz se sobreajustan con facilidad y necesitan muchos datos. El paper propone un aumento de datos simple que se aplica directamente al espectrograma log-mel, sin audio adicional, para entrenar mejor redes de extremo a extremo.

## 2. Método / arquitectura

SpecAugment aplica tres deformaciones al espectrograma log-mel, tratándolo como imagen: deformación temporal (time warping), enmascaramiento de bloques de canales de frecuencia y enmascaramiento de bloques de pasos de tiempo. Es barato y se aplica en línea durante el entrenamiento. Los autores lo prueban con redes Listen, Attend and Spell (LAS), con políticas manuales (LB, LD, SM y SS) y programas de tasa de aprendizaje largos, y añaden suavizado de etiquetas y un modelo de lenguaje por fusión superficial.

## 3. Datos y protocolo de evaluación

LibriSpeech 960 h y Switchboard 300 h (voz, en inglés). Métrica: tasa de error de palabras (WER). Se compara contra sistemas híbridos y de extremo a extremo previos.

## 4. Resultados principales (con cifras del paper)

- LibriSpeech, sin modelo de lenguaje: WER 4.1 / 12.5 (test-clean / test-other) sin aumento y 2.8 / 6.8 con SpecAugment; con modelo de lenguaje, 2.5 / 5.8.
- Switchboard, sin modelo de lenguaje: 11.2 / 21.6 sin aumento y 7.2 / 14.6 con SpecAugment (SM).
- Ablación (LAS-4-1024): quitar el enmascaramiento de frecuencia empeora de 10.0 a 11.0 en test-other, y quitar el de tiempo, a 10.9; quitar la deformación temporal casi no cambia (10.1).
- Con aumento, la red pasa de sobreajustar a subajustar, y se mejora con redes más grandes y entrenamientos más largos.

## 5. Limitaciones y supuestos

- Declaradas por los autores: el suavizado de etiquetas introduce inestabilidad en el entrenamiento; la deformación temporal es la más costosa y la menos influyente.
- Detectadas por mí: solo se evalúa en voz (ASR), no en sonidos de aves ni en audio multietiqueta; el costo de cómputo es enorme (32 TPU durante días, hasta unos 24 días para el mejor modelo), lejos de nuestros recursos; en audio de selva con llamados solapados, enmascarar bloques podría borrar un llamado que sí tiene etiqueta, algo que el paper no analiza (es una hipótesis mía, no un resultado).

## 6. Relación con nuestro proyecto

- Tomamos: la idea de enmascarar frecuencia y tiempo sobre el espectrograma como regularización barata. Nuestra configuración por defecto ya usa SpecAugment en el entrenamiento.
- Descartamos: la deformación temporal (poco útil y costosa, según el propio paper), los programas de entrenamiento muy largos y el modelo de lenguaje.
- Conecta con lo que vimos en E4 y E0: ambos sobreajustaron (cmAP de entrenamiento muy por encima del de validación), y el paper muestra que un aumento más fuerte puede ayudar.

## 7. Crítica personal

Lo que me convenció es lo simple y barato que es: enmascarar bloques de frecuencia y de tiempo sobre el espectrograma no necesita datos extra, y la ablación del paper muestra que el enmascaramiento de frecuencia y de tiempo aportan más que la deformación temporal, que es la parte más cara. Además explica algo que vi en mis experimentos: la brecha entre el cmAP de entrenamiento (0.63) y el de validación (0.29) en E4 es típica de sobreajuste, y el paper muestra que un aumento fuerte convierte el sobreajuste en subajuste.

Lo que no me convenció es que solo se prueba en voz (LibriSpeech y Switchboard), no en audio de aves, y con un cómputo enorme (32 TPU durante días) que no se parece a mi caso. Mi duda, que es una hipótesis mía y no un resultado del paper, es si en soundscapes con llamados cortos y solapados el enmascaramiento podría tapar un llamado que sí tiene etiqueta.

Yo mediría su efecto en nuestros datos, entrenando E4 con y sin SpecAugment y comparando el cmAP de validación y de prueba, antes de afirmar que ayuda en este problema.

## 8. Tres preguntas que podrían hacerte en la sustentación

_Propuestas; ensaya tus respuestas._
1. ¿Qué hace SpecAugment y por qué ayuda contra el sobreajuste?
2. ¿Qué parte de SpecAugment aporta más según el paper y cuál podríamos omitir?
3. ¿Qué riesgo tiene enmascarar el espectrograma cuando el audio es de aves con llamados cortos?
