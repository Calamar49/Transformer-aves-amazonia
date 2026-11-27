# Identificación de aves de la Amazonía peruana por audio (AST + transfer learning)

Proyecto final de Inteligencia Artificial (SIS070, 2026-II), Universidad Andina del Cusco.

**Qué hace:** clasifica especies de aves en grabaciones de selva de Madre de Dios, con un Audio Spectrogram Transformer preentrenado en AudioSet y ajustado (fine-tuning) a los llamados del dataset de Hopping, Kahl y Klinck (2022, Zenodo, CC BY 4.0).

## Empezar

```bash
pip install -r requirements.txt
python scripts/download_data.py --annotations-only
python scripts/analyze_annotations.py --propose-splits
```

Lee `CLAUDE.md` (reglas), `PLAN.md` (qué hacer y cuándo), `docs/DATASET.md` y `docs/PAPERS.md`.

## Estado

Ver `PLAN.md`. Los resultados reproducibles se guardan en `outputs/` (no versionado).

## Cita de los datos

Hopping, W. A., Kahl, S., & Klinck, H. (2022). A collection of fully-annotated soundscape recordings from the Southwestern Amazon Basin (Versión 1) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.7079124
