"""Demo Gradio (Sprint 3.3): sube un clip de audio, el sistema lo corta en ventanas de
5 s y devuelve las especies de ave mas probables en cada una.

Uso local:
    python app.py                                   # usa el mejor checkpoint que encuentre
    python app.py --experimento e2 --usuario cuchuyrrumi
    python app.py --checkpoint outputs/checkpoints/e0_joseph_mejor.pt --experimento e0

En Hugging Face Spaces: define la variable de entorno HF_CHECKPOINT_REPO con el repo del
modelo (ej. "Calamar49/aves-amazonia-e2") y, si el archivo no se llama "e2_mejor.pt",
tambien HF_CHECKPOINT_FILE. app.py lo descarga automaticamente la primera vez.

Funciona sin GPU (usa CPU si no hay CUDA disponible). Si no encuentra ningun checkpoint
(ni local ni en Hugging Face Hub), lanza igual con el modelo recien inicializado (E0,
backbone congelado) y lo avisa en la propia interfaz: sirve para probar que el pipeline
de audio -> espectrograma -> tabla de especies funciona de principio a fin, pero las
probabilidades no sirven.
"""
import argparse
import os
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.data import build_feature_extractor, load_config
from src.models import build_model, forward_logits

ORDEN_PREFERENCIA = ["e2", "e1", "e4", "e0"]  # de mejor a peor cmAP de prueba (ver REPORT_NOTES.md)


def encontrar_mejor_checkpoint(checkpoints_dir: Path):
    candidatos = sorted(checkpoints_dir.glob("*_mejor.pt")) if checkpoints_dir.exists() else []
    if not candidatos:
        return None, None
    def orden(ruta: Path):
        exp = ruta.stem.split("_")[0]
        return ORDEN_PREFERENCIA.index(exp) if exp in ORDEN_PREFERENCIA else len(ORDEN_PREFERENCIA)
    elegido = sorted(candidatos, key=orden)[0]
    experimento = elegido.stem.split("_")[0]
    return elegido, experimento


def descargar_checkpoint_de_hf():
    """Si existe la variable HF_CHECKPOINT_REPO, descarga el checkpoint desde Hugging Face Hub
    (pensado para correr en Spaces, donde outputs/checkpoints/ no existe)."""
    repo_id = os.environ.get("HF_CHECKPOINT_REPO")
    if not repo_id:
        return None, None
    nombre_archivo = os.environ.get("HF_CHECKPOINT_FILE", "e2_cuchuyrrumi_mejor.pt")
    experimento = nombre_archivo.split("_")[0]
    try:
        from huggingface_hub import hf_hub_download
        ruta = hf_hub_download(repo_id=repo_id, filename=nombre_archivo)
        return Path(ruta), experimento
    except Exception as exc:
        print(f"No se pudo descargar el checkpoint de Hugging Face Hub ({repo_id}): {exc}")
        return None, None


def cargar_sistema(args):
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fe = build_feature_extractor(cfg)

    especies_df = pd.read_csv("outputs/eda/selected_species.csv")
    species = especies_df["code"].tolist()
    nombres = especies_df.set_index("code").rename(
        columns={"common_name": "Common Name", "scientific_name": "Scientific Name"})

    if args.checkpoint:
        ruta_checkpoint = Path(args.checkpoint)
        experimento = args.experimento or "e2"
    else:
        checkpoints_dir = Path("outputs/checkpoints")
        ruta_checkpoint, experimento_detectado = encontrar_mejor_checkpoint(checkpoints_dir)
        if ruta_checkpoint is None:
            ruta_checkpoint, experimento_detectado = descargar_checkpoint_de_hf()
        experimento = args.experimento or experimento_detectado or "e0"

    kwargs = {"n_bloques": args.n_bloques} if experimento == "e1" else {}
    model, _ = build_model(experimento, cfg, len(species), **kwargs)
    model.to(device)
    model.eval()

    checkpoint_real = ruta_checkpoint is not None and ruta_checkpoint.exists()
    if checkpoint_real:
        model.load_state_dict(torch.load(ruta_checkpoint, map_location=device))
        aviso_modelo = f"Checkpoint cargado: `{ruta_checkpoint}` (experimento {experimento})."
    else:
        aviso_modelo = ("**AVISO: no se encontro ningun checkpoint entrenado en `outputs/checkpoints/`.** "
                         "Esta demo corre con el modelo recien inicializado (sin entrenar): el pipeline "
                         "de audio funciona, pero las probabilidades que vas a ver NO SON VALIDAS. "
                         "Entrena primero con `src/train.py` o copia un checkpoint ya entrenado.")
        print(aviso_modelo)

    return cfg, device, fe, species, nombres, model, experimento, aviso_modelo


def procesar_audio(ruta_audio, umbral, estado):
    cfg, device, fe, species, nombres, model, experimento, _ = estado
    if ruta_audio is None:
        return None, None, "Sube un archivo de audio primero."

    sample_rate_model = cfg["data"]["sample_rate"]
    window_s = cfg["data"]["window_s"]

    audio, sr = sf.read(ruta_audio, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != sample_rate_model:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate_model)
        sr = sample_rate_model

    n_frames_ventana = int(round(window_s * sr))
    duracion_s = len(audio) / sr
    if duracion_s < window_s:
        return None, None, (f"El clip dura {duracion_s:.1f} s; se necesitan al menos {window_s:.0f} s "
                             f"para formar una ventana completa.")

    n_ventanas = int(len(audio) // n_frames_ventana)
    filas = []
    primer_espectrograma = None
    probs_maximas = np.zeros(len(species), dtype=np.float32)

    with torch.no_grad():
        for i in range(n_ventanas):
            trozo = audio[i * n_frames_ventana:(i + 1) * n_frames_ventana]
            feats = fe(trozo, sampling_rate=sr, return_tensors="pt")
            input_values = feats["input_values"].to(device)
            if primer_espectrograma is None:
                primer_espectrograma = input_values[0].cpu().numpy().T

            logits = forward_logits(experimento, model, input_values)
            probs = torch.sigmoid(logits)[0].cpu().numpy()
            probs_maximas = np.maximum(probs_maximas, probs)
            filas.append({"ventana": f"{i * window_s:.0f}-{(i + 1) * window_s:.0f} s",
                          **{sp: float(p) for sp, p in zip(species, probs)}})

    resumen = []
    for j, sp in enumerate(species):
        if probs_maximas[j] < umbral:
            continue
        fila_nombre = nombres.loc[sp] if sp in nombres.index else None
        comun = fila_nombre["Common Name"] if fila_nombre is not None else sp
        cientifico = fila_nombre["Scientific Name"] if fila_nombre is not None else ""
        resumen.append({"especie (codigo)": sp, "nombre comun": comun,
                         "nombre cientifico": cientifico, "probabilidad maxima": round(float(probs_maximas[j]), 3)})
    df_resumen = pd.DataFrame(resumen).sort_values("probabilidad maxima", ascending=False) if resumen else \
        pd.DataFrame(columns=["especie (codigo)", "nombre comun", "nombre cientifico", "probabilidad maxima"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.imshow(primer_espectrograma, origin="lower", aspect="auto", cmap="magma")
    ax.set_xlabel("fotograma de tiempo")
    ax.set_ylabel("banda mel")
    ax.set_title(f"Espectrograma de la primera ventana (0-{window_s:.0f} s)")
    plt.tight_layout()

    mensaje = f"{n_ventanas} ventana(s) de {window_s:.0f} s analizada(s) (clip de {duracion_s:.1f} s)."
    return df_resumen, fig, mensaje


AVISO_LIMITACIONES = """
**Demo academica, no un sistema de monitoreo listo para produccion.**
- Reconoce solo **29 especies** de aves (las que tienen al menos 100 llamados anotados en 4 o mas sitios del dataset de entrenamiento).
- Entrenado unicamente con grabaciones del **amanecer (05:00-06:00 hora de Peru)** de la reserva **Inkaterra Amazonica, Madre de Dios, Peru**: no hay garantia de que funcione a otras horas, en otro habitat o con otro ruido de fondo.
- El dataset tiene un solo anotador humano, que pudo dejar sin etiquetar llamados muy debiles: una probabilidad baja no es prueba de ausencia de la especie.
- Dataset: Hopping, Kahl y Klinck (2022), DOI 10.5281/zenodo.7079124, CC BY 4.0.
"""


def construir_interfaz(estado):
    _, _, _, _, _, _, _, aviso_modelo = estado

    with gr.Blocks(title="Identificacion de aves de la Amazonia por audio") as demo:
        gr.Markdown("# Identificacion de aves de la Amazonia peruana por audio")
        gr.Markdown("Sistema inteligente SIS070, 2026-II. Sube un clip de audio (minimo 5 s) de selva.")
        gr.Markdown(aviso_modelo)
        with gr.Row():
            with gr.Column():
                audio_in = gr.Audio(type="filepath", label="Clip de audio (wav/flac/mp3, >= 5 s)")
                umbral_in = gr.Slider(minimum=0.05, maximum=0.95, value=0.3, step=0.05,
                                       label="Umbral de probabilidad")
                boton = gr.Button("Analizar", variant="primary")
                mensaje_out = gr.Markdown()
            with gr.Column():
                tabla_out = gr.Dataframe(label="Especies mas probables (>= umbral)")
                figura_out = gr.Plot(label="Espectrograma (primera ventana)")

        boton.click(fn=lambda audio, umbral: procesar_audio(audio, umbral, estado),
                    inputs=[audio_in, umbral_in], outputs=[tabla_out, figura_out, mensaje_out])

        ejemplos_dir = Path("data/raw/soundscape_data")
        ejemplos = sorted(ejemplos_dir.glob("*.flac"))[:3] if ejemplos_dir.exists() else []
        if ejemplos:
            gr.Examples(examples=[[str(e), 0.3] for e in ejemplos], inputs=[audio_in, umbral_in],
                        label="Ejemplos (grabaciones completas de 1 hora; solo se analizan ventanas de 5 s)")

        gr.Markdown(AVISO_LIMITACIONES)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experimento", default=None, choices=["e0", "e1", "e2", "e4", None])
    ap.add_argument("--checkpoint", default=None, help="ruta explicita a un checkpoint .pt")
    ap.add_argument("--n-bloques", type=int, default=None)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    estado = cargar_sistema(args)
    demo = construir_interfaz(estado)
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
