# Plan: paper académico y póster técnico en inglés

El docente pidió, además del informe final, un **paper académico en inglés** y el **póster
técnico en inglés** (este último ya era obligatorio, ver `CLAUDE.md` punto 10). Ninguno de los
dos está hecho todavía. Este documento es el plan para que cualquier integrante del equipo los
redacte sin tener que investigar nada nuevo: **todo el contenido real (cifras, tablas,
hallazgos) ya existe**, el trabajo es traducir y reorganizar, no generar datos nuevos.

**Regla de siempre:** no inventar ningún número. Todo lo que necesitas ya esta en los archivos
que se citan abajo. Si algo no esta, se marca `[PENDIENTE]`, no se inventa.

**Fuente unica de contenido real:** `docs/Informe_final.docx` (el informe final institucional,
en español, ya redactado con los datos y tablas reales del proyecto). El paper y el póster son
traducciones/condensaciones de ese documento, no investigaciones nuevas.

## 1. Paper académico en inglés

### 1.1 Formato

Formato de paper de conferencia (2 columnas, estilo IEEE), 4 a 6 páginas. Si no tienes una
plantilla de Word/LaTeX de IEEE a mano, usa la plantilla oficial gratuita:
https://www.ieee.org/conferences/publishing/templates.html (busca "US Letter" o "A4",
Word o LaTeX, lo que te resulte mas facil).

### 1.2 Secciones y de donde sacar el contenido

Cada seccion del paper se arma a partir de la seccion correspondiente del
`Informe_final.docx`. Traduce y condensa (el paper es mucho mas corto que el informe), no
agregues nada nuevo.

| Seccion del paper (ingles) | De donde sale (seccion del Informe_final.docx) |
|---|---|
| **Abstract** (150-250 palabras) | Resumen Ejecutivo. Debe incluir: el problema, el metodo (AST + transfer learning), el resultado principal (E2 cmAP 0.347, orden E2>E1>E4>E0) y el hallazgo del sesgo de `rufant3`. |
| **Keywords** | Las mismas 5 del informe: Audio Spectrogram Transformer, transfer learning, multi-label classification, bioacoustics, Amazonian birds |
| **I. Introduction** | Introduccion (ODS 15, dificultad del problema, cita a BirdCLEF 2020 y BirdSet) |
| **II. Related Work** | Tabla 1 del informe (los 5 papers analizados: Gong/AST, Rauch/BirdSet, Kahl 2018/baseline, Henkel 2021/BirdCLEF 2do lugar, Park/SpecAugment). Un parrafo corto por cada uno, que diga que aporta. |
| **III. Methodology** | Metodologia + Desarrollo: CRISP-ML(Q), el dataset (Hopping et al. 2022, 23,748 ventanas, particion por sitio), los 4 experimentos (Tabla 2), la configuracion compartida, las metricas (cmAP, AUROC, F1, top-1), el fundamento matematico (atencion, BCE, AdamW) resumido en 1 parrafo corto, no hace falta repetir las formulas completas si no caben. |
| **IV. Experiments and Results** | Resultados: Tabla 4 (comparacion final), Figura 1 (curva de E2), Tabla 5 (costo computacional). Usa las mismas cifras, no las redondees de forma distinta a como estan en el informe. |
| **V. Error Analysis** | Seccion "Analisis de errores" del informe: Tabla 6 (por sitio), Tabla 7 (sesgo de rufant3, el hallazgo mas importante: 13-20% de los falsos positivos en los 4 modelos), y el caso concreto de la demo (fallo en detectar `meapar`). Esta es la seccion que mas vale la pena destacar, es el hallazgo mas original del proyecto. |
| **VI. Limitations** | Limitaciones del informe (una sola semilla, un solo sitio/hora, rufant3 sin validacion, etc.) |
| **VII. Conclusion** | Conclusiones del informe, condensadas a un parrafo |
| **References** | Las referencias del informe en formato IEEE (numeradas [1], [2]... en vez de APA; mismo contenido, solo cambia el formato de la cita). Usa `docs/BIBLIOGRAFIA_VERIFICADA.md` para la lista verificada. |

### 1.3 Lo que SI puedes resumir/cortar frente al informe

- No hace falta repetir las formulas matematicas completas (ecuaciones de atencion y de la
  perdida BCE) si el espacio no alcanza; un parrafo que las mencione por nombre basta.
  Si entra, mejor dejarlas (ver Desarrollo > Fundamento matematico del informe).
- No hace falta la seccion de Etica/ODS completa, un parrafo corto en la Introduccion o
  Limitations basta (ya esta resumido ahi tambien).
- Las figuras 1 (curva de E2) y 2 (curva de E4) ya estan generadas como imagenes en
  `outputs/figures/e2_cuchuyrrumi_curvas.png` y `outputs/figures/e4_brayan_curvas.png`:
  reusalas directo, no las rehagas.

### 1.4 Terminado cuando

- El paper tiene las 7 secciones de la tabla de arriba, en ingles, 4-6 paginas, formato de
  2 columnas.
- Cada cifra del paper coincide exactamente con la misma cifra en `Informe_final.docx` (si no
  coincide, es un error, no una "nueva version").
- Las referencias usan los mismos 5 papers + las citas de apoyo (Vaswani, Loshchilov, Gemmeke,
  UNESCO, ONU, Ley 29733) que ya estan verificadas.
- Se sube a `docs/Paper_final.docx` (o `.pdf`) del repositorio, con su propio commit.

## 2. Poster tecnico en inglés

### 2.1 Formato

Poster academico tipo feria de ciencias, tamaño A0 o A1 (vertical u horizontal, el que pida
el docente o la feria; si no se sabe, usar A0 vertical, es lo mas comun). Herramienta sugerida:
PowerPoint (una sola diapositiva de tamaño de poster) o Canva (tiene plantillas de poster
academico gratis). No hace falta LaTeX para esto.

### 2.2 Secciones y contenido (todo en ingles)

| Bloque del poster | Contenido (traducido/condensado del Informe_final.docx) |
|---|---|
| **Titulo + autores** | "Audio-based identification of Peruvian Amazon bird species via transfer learning on an Audio Spectrogram Transformer". Nombres del equipo, SIS070, Universidad Andina del Cusco, 2026-II. |
| **Problem / Motivation** | 2-3 lineas: monitoreo de biodiversidad en Madre de Dios, ODS 15, por que es dificil (llamados solapados, ruido, BirdCLEF 2020 tuvo el peor cmAP justo en el sitio peruano: 0.07). |
| **Methodology** | Diagrama simple: audio -> espectrograma log-mel -> AST -> clasificacion multietiqueta (29 especies). Mencionar los 4 experimentos (E0-E4) en una tabla chica. Dataset: Hopping et al. (2022), 23,748 ventanas, particion por sitio. |
| **Results** | La Tabla 4 del informe (cmAP/AUROC/F1/top-1 de los 4 experimentos), mas la curva de aprendizaje de E2 (imagen ya existente, ver abajo). Destacar: E2 (full fine-tuning) cmAP 0.347, el mejor. |
| **Key finding: the rufant3 bias** | Seccion propia, es el hallazgo mas fuerte y visual: la Tabla 7 (13-20% de los falsos positivos en los 4 modelos son `rufant3`), con el ejemplo concreto de la demo (el modelo no detecto `meapar` y disparo `rufant3` con 98.9% de confianza). Vale la pena un grafico o cuadro llamativo para esto. |
| **Limitations** | 3-4 bullets cortos: una sola semilla, un solo sitio/hora del dia, 3 especies sin validacion (origen del sesgo de rufant3). |
| **Demo + code** | QR code o texto con el link del repositorio (https://github.com/Calamar49/Transformer-aves-amazonia) y el de la demo (ver nota abajo). |
| **References** | 3-4 referencias clave nomas (Gong/AST, Rauch/BirdSet, Hopping/dataset), no hace falta la lista completa como en el paper. |

### 2.3 Imagenes ya disponibles para usar directo (no rehacer)

- `outputs/figures/e2_cuchuyrrumi_curvas.png` (curva de aprendizaje de E2)
- `outputs/figures/comparacion_e0_e1_e2_e4.png` (comparacion de barras de los 4 experimentos)
- `outputs/figures/error_e2_cuchuyrrumi_ejemplos.png` (ejemplos reales de aciertos/fallos)
- Generar un QR del link de la demo con cualquier generador gratis (ej. qr-code-generator.com)

### 2.4 Nota sobre el link de la demo para el poster

El link actual (`https://aves-amazonia-sis070.loca.lt`) solo funciona mientras la laptop de
Cuchuyrrumi este prendida corriendo la demo. Antes de imprimir el poster, confirmar con el
equipo si:
(a) se usa ese link igual (con el riesgo de que no funcione si revisan el poster despues), o
(b) para entonces ya existe un link permanente (ver pendiente de despliegue en Hugging
Face/Render, documentado en `DECISIONS.md`).
Decision pendiente, no asumir ninguna de las dos sin confirmar con el equipo.

### 2.5 Terminado cuando

- El poster tiene los 7 bloques de la tabla de arriba, completo en ingles.
- Las cifras coinciden exactamente con `Informe_final.docx` y con las figuras reales listadas
  arriba (no se generan graficos nuevos con numeros distintos).
- Se sube a `docs/Poster_final.pdf` (o `.pptx`) del repositorio, con su propio commit.

## 3. Quien hace que (a decidir con el equipo)

Este documento no asigna responsables todavia. Sugerencia: una persona el paper, otra el
poster, en paralelo (no dependen una de la otra, ambas se arman desde el mismo
`Informe_final.docx` ya terminado).
