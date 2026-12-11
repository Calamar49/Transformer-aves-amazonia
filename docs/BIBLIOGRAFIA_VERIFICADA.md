# Bibliografía verificada del proyecto (para el informe final)

Preparada el 11/12/2026. Cada fila indica **cómo se verificó**:
- **Leído completo:** se abrió el texto del paper y se leyó (hay ficha en `docs/fichas_papers/`).
- **Metadatos verificados:** se confirmaron autores, año, medio y DOI en la página del editor o en un buscador, pero el paper **no** se leyó. Quien lo cite debe leerlo antes.

**Sobre los cuartiles (Q1, Q2…):** solo existen para **revistas** (Scimago/SJR o JCR). Los congresos (Interspeech, ICLR, CLEF, ICASSP) y los preprints de arXiv **no tienen cuartil**; en la tabla figura «no aplica». El cuartil de la única revista de la lista debe confirmarse en scimagojr.com antes de ponerlo en el informe.

| # | Referencia (APA 7.ª ed.) | Tipo | Cuartil | DOI / enlace | Verificación |
|---|---|---|---|---|---|
| 1 | Gong, Y., Chung, Y.-A., & Glass, J. (2021). AST: Audio Spectrogram Transformer. *Proc. Interspeech 2021*. | Congreso | No aplica | arXiv:2104.01778 · https://arxiv.org/abs/2104.01778 | Metadatos verificados en `PAPERS.md`; ficha de Frank (`ficha_ast_frank.md`) |
| 2 | Rauch, L., Schwinger, R., Wirth, M., Heinrich, R., Huseljic, D., Herde, M., Lange, J., Kahl, S., Sick, B., Tomforde, S., & Scholz, C. (2025). BirdSet: A large-scale dataset for audio classification in avian bioacoustics. *ICLR 2025*. | Congreso | No aplica | arXiv:2403.10380 · https://arxiv.org/abs/2403.10380 | Leído (ficha `ficha_birdset_brayan.md`) |
| 3 | Kahl, S., Clapp, M., Hopping, W., Goëau, H., Glotin, H., Planqué, R., … Joly, A. (2020). Overview of BirdCLEF 2020: Bird sound recognition in complex acoustic environments. *CLEF 2020 Working Notes*. | Congreso (notas) | No aplica | https://ir.webis.de/anthology/2020.clef_conference-2020w.125/ | Metadatos verificados en `PAPERS.md`; **falta completar la lista de autores desde el PDF**; no se leyó completo |
| 4 | Kahl, S., Wilhelm-Stein, T., Klinck, H., Kowerko, D., & Eibl, M. (2018). Recognizing birds from sound: The 2018 BirdCLEF baseline system. arXiv:1804.07177. | Preprint | No aplica | https://arxiv.org/abs/1804.07177 | **Leído completo** (`ficha_birdclef2018_baseline_brayan.md`) |
| 5 | Henkel, C., Pfeiffer, P., & Singer, P. (2021). Recognizing bird species in diverse soundscapes under weak supervision. *CLEF 2021: Conference and Labs of the Evaluation Forum*. arXiv:2107.07728. | Congreso | No aplica | https://arxiv.org/abs/2107.07728 | **Leído completo** (`ficha_birdclef2021_2do_lugar_brayan.md`) |
| 6 | Park, D. S., Chan, W., Zhang, Y., Chiu, C.-C., Zoph, B., Cubuk, E. D., & Le, Q. V. (2019). SpecAugment: A simple data augmentation method for automatic speech recognition. arXiv:1904.08779. | Preprint (Interspeech 2019) | No aplica | https://arxiv.org/abs/1904.08779 | **Leído** (cuerpo completo); confirmar el medio de publicación antes de citar (`ficha_specaugment_brayan.md`) |
| 7 | Kahl, S., Wood, C. M., Eibl, M., & Klinck, H. (2021). BirdNET: A deep learning solution for avian diversity monitoring. *Ecological Informatics, 61*, Article 101236. | **Revista** | **Q1** (SJR; las fuentes consultadas la ubican en Q1, una dice Q2 con datos viejos): **confirmar en scimagojr.com** | https://doi.org/10.1016/j.ecoinf.2021.101236 | Metadatos verificados por búsqueda; **no leído** |
| 8 | Gemmeke, J. F., Ellis, D. P. W., Freedman, D., Jansen, A., Lawrence, W., Moore, R. C., Plakal, M., & Ritter, M. (2017). Audio Set: An ontology and human-labeled dataset for audio events. *2017 IEEE ICASSP*, 776–780. | Congreso | No aplica | https://doi.org/10.1109/ICASSP.2017.7952261 | Metadatos verificados por búsqueda; **no leído** (es el preentrenamiento del AST) |

## Recurso de datos (no cuenta entre los papers)

Hopping, W. A., Kahl, S., & Klinck, H. (2022). *A collection of fully-annotated soundscape recordings from the Southwestern Amazon Basin* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.7079124

## Resumen para quien arma el informe

- **Leídos completos con ficha:** filas 2, 4, 5 y 6 (más la ficha de AST de Frank, fila 1). Con eso se cumplen los 5 papers de la rúbrica si cada integrante completa su sección 7.
- **Solo metadatos, sin leer:** filas 3, 7 y 8. Se pueden citar para contexto, pero hay que leerlos antes de afirmar algo concreto sobre su contenido.
- **Revista Q1:** solo la fila 7 es revista; las demás no tienen cuartil por ser congresos o preprints. No se debe escribir «Q1» ni «Q2» para ellas.
