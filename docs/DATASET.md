# Dataset: Soundscapes anotados del suroeste de la Amazonía (Madre de Dios, Perú)

**Fuente:** Hopping, W. A., Kahl, S., & Klinck, H. (2022). *A collection of fully-annotated soundscape recordings from the Southwestern Amazon Basin* (Versión 1) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.7079124
**Página:** https://zenodo.org/records/7079124 · **Licencia:** CC BY 4.0 (citar siempre) · **Descripción oficial:** `docs/dataset_description_zenodo.pdf`

Todas las cifras de esta página se calcularon sobre `annotations.csv` y `species.csv` el 18/11/2026, salvo las marcadas «(ficha)», que vienen de la descripción oficial. **Cuando bajes los datos, repite el cálculo con `scripts/analyze_annotations.py` y compara; si algo no coincide, avisa al equipo.**

## Archivos (≈ 2.4 GB)

| Archivo | Tamaño | Contenido |
|---|---|---|
| `soundscape_data.zip` | 2.4 GB | 21 grabaciones FLAC de 1 hora |
| `annotations.csv` | 1.1 MB | `Filename, Start Time (s), End Time (s), Low Freq (Hz), High Freq (Hz), Species eBird Code` |
| `species.csv` | 6.5 kB | `Species eBird Code, Scientific Name, Common Name` |
| `recording_location.txt` | < 1 kB | ubicación aproximada y hábitat de cada sitio |
| `description.pdf` | 162 kB | descripción oficial |

Descarga: `python scripts/download_data.py` (o `--annotations-only`). Zenodo puede estar bloqueado en algunos entornos restringidos; en una PC normal o en Colab funciona.

## Cómo se grabó y anotó (ficha)

- Reserva Inkaterra Amazónica, Madre de Dios, a unos 20 km al este de Puerto Maldonado; bosque de tierras bajas de 2 km². Del 14/01/2019 al 02/02/2019, época de lluvias.
- 10 grabadoras SWIFT a ~1.5 m de altura, ≥ 450 m del río, en borde, bosque degradado y bosque intacto. Se grabó en WAV a 48 kHz y, para esta colección, se remuestreó a **32 kHz y se convirtió a FLAC**.
- Se anotó la **hora del amanecer (05:00–06:00 hora de Perú)** de **7 de los 10 sitios** en **3 fechas elegidas al azar** = **21 grabaciones**.
- **Un solo anotador** (Raven Pro) marcó cada llamado que pudo identificar e **ignoró los muy débiles**. Podía **fusionar llamados consecutivos de una especie en una sola caja si las pausas eran < 5 s**. Etiquetas = códigos eBird (taxonomía Clements 2021). Los llamados no identificables van como `????` y **sí están incluidos** en `annotations.csv`.
- Nombre de archivo: `PER_001_S01_20190116_100007Z.flac` → ID 001, sitio S01, 16/01/2019, 10:00:07 UTC. Los sitios anotados son S01, S02, S04, S05, S06, S08 y S10.
- Parte de estos datos se usó como prueba en BirdCLEF 2020 (ficha).

## Cifras verificadas

| Medida | Valor |
|---|---|
| Filas de `annotations.csv` | 16,482 |
| Identificadas (la cifra «14,798 etiquetas» de la ficha) | 14,798 |
| Sin identificar (`????`) | 1,684 |
| Grabaciones / sitios / especies | 21 / 7 / 132 |
| Especies con ≥ 100 llamados identificados | 36 (12,563 llamados) |
| Especies con ≥ 50 / ≥ 20 llamados | 52 / 74 |
| Especies con ≤ 5 llamados (con 1 solo) | 29 (12) |
| Cobertura de las especies más frecuentes | 10: 47%; 20: 68%; 30: 80%; 40: 87% |
| De las 36 con ≥ 100 llamados: en 7 sitios / 6 / 5 / 4 / 3 / 2 / 1 sitio | 14 / 2 / 5 / 8 / 3 / 1 / 3 |
| → presentes en ≥ 4 sitios | 29 |
| Filas por sitio (incluye `????`) | S01 2,209 · S02 2,641 · S04 2,371 · S05 2,465 · S06 2,681 · S08 1,670 · S10 2,445 |
| Filas por grabación | de 371 a 1,313 |

Especies más frecuentes: Black-faced Antthrush `blfant1` (1,694), Thrush-like Wren `thlwre1` (943), Hauxwell's Thrush `hauthr1` (764), Buff-throated Woodcreeper `butwoo1` (602), Gray Antbird `gryant2` (583).

**Duración de las cajas:** mediana 2.5 s; 75% < 4.8 s; 90% < 11.2 s (sobre todas las filas). Entre las identificadas: 1,751 cajas > 10 s, 624 > 30 s, **299 > 60 s**; la más larga ronda los 1,665 s (≈ 28 min; `pirfly1` en la grabación PER_016). Hay 4 cajas de duración ≈ 0. Las cajas largas son consecuencia de la regla de fusión < 5 s.

## Problemas conocidos (declararlos como limitaciones)

1. **Desbalance fuerte** entre especies; muchas tienen muy pocos ejemplos.
2. **Solo el amanecer** y **un solo lugar**: la generalización a otras horas y zonas no está garantizada.
3. **Etiquetado de un solo anotador**; los llamados débiles quedan sin etiquetar, por lo que algunas ventanas «negativas» contienen aves.
4. **Cajas largas** (llamados fusionados) = etiqueta débil: no todos los segundos de la caja contienen el llamado.
5. **Solo 21 grabaciones / 7 sitios**: pocas unidades independientes para partir. Reportar la variación entre sitios.
6. De las 36 especies con ≥ 100 llamados, **3 aparecen en un solo sitio** y 1 en dos: una partición por sitio las deja fuera de entrenamiento o de prueba. Por eso se propone restringirse a las presentes en ≥ 4 sitios.

## Decisiones de diseño propuestas (confírmalas con el EDA real)

- Unidad de muestra: **ventana de 5 s** (misma convención de BirdSet para este dataset: 21 h → 15,120 segmentos).
- Problema **multietiqueta** (varias especies cantan a la vez; en el amanecer de la selva es lo normal).
- Partición **por sitio**; la propone `analyze_annotations.py --propose-splits`.
- Especies: ≥ 100 llamados y ≥ 4 sitios (29 especies con los datos revisados).
- `????`: ignorar como etiqueta (no son una clase); las cajas > 60 s: decidir según el cálculo de cobertura (ver `PLAN.md`, paso 1.2).

## Referencia de rendimiento en la literatura (no comparable directamente)

BirdSet (Rauch et al., 2025) usa este dataset como conjunto de prueba **PER** (21 h, 132 clases, 15,120 segmentos de 5 s) y lo describe como uno de los más difíciles. Con AST entrenado en grabaciones focales de Xeno-canto (sin datos de este sitio) reporta cmAP 0.18, AUROC 0.72 y top-1 0.40. En BirdCLEF 2020, el mejor cmAP en el sitio de Perú fue 0.07 (2.05 especies por intervalo de 5 s). Nuestro entrenamiento es dentro del dominio (con otros sitios de la misma reserva), así que **estos números son contexto, no una meta ni una comparación justa**.
