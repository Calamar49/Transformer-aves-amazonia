"""Dataset y DataLoader para las ventanas de audio (paso 1.5 del Sprint 1).

Carga audio con soundfile, remuestrea a 16 kHz, y usa ASTFeatureExtractor de Hugging Face
para convertir cada ventana de 5 s en un espectrograma log-mel (128 bins, hasta 1024
fotogramas). El dataset lee las ventanas ya etiquetadas en outputs/windows/windows.parquet
(ver scripts/make_windows.py).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import ASTFeatureExtractor


def load_config(path: str | Path = "configs/default.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


class VentanasAudioDataset(Dataset):
    """Una ventana de 5s por elemento. Devuelve (input_values, labels, mask)."""

    def __init__(self, windows_path: str | Path, split: str, cfg: dict, feature_extractor: ASTFeatureExtractor):
        df = pd.read_parquet(windows_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        if len(self.df) == 0:
            raise ValueError(f"No hay ventanas para split={split!r} en {windows_path}")
        self.audio_dir = Path(cfg["data"]["audio_dir"])
        self.sample_rate_dataset = 32000  # los FLAC originales son 32 kHz (docs/DATASET.md)
        self.sample_rate_model = cfg["data"]["sample_rate"]  # 16 kHz, lo que espera AST
        self.window_s = cfg["data"]["window_s"]
        self.fe = feature_extractor
        self.label_cols = sorted(c for c in df.columns if c.startswith("label_"))
        self.mask_cols = sorted(c for c in df.columns if c.startswith("mask_"))
        self.species = [c.replace("label_", "") for c in self.label_cols]
        self._flac_cache: dict[str, Path] = {}

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_flac(self, filename: str) -> Path:
        if filename not in self._flac_cache:
            found = next(self.audio_dir.rglob(filename), None)
            if found is None:
                raise FileNotFoundError(f"No se encontro {filename} en {self.audio_dir}")
            self._flac_cache[filename] = found
        return self._flac_cache[filename]

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        flac = self._resolve_flac(row["filename"])
        start_frame = int(round(row["start_s"] * self.sample_rate_dataset))
        n_frames = int(round(self.window_s * self.sample_rate_dataset))
        audio, sr = sf.read(str(flac), start=start_frame, frames=n_frames, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != self.sample_rate_model:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate_model)

        feats = self.fe(audio, sampling_rate=self.sample_rate_model, return_tensors="pt")
        input_values = feats["input_values"].squeeze(0)  # (max_length, num_mel_bins)

        labels = torch.tensor(row[self.label_cols].to_numpy(dtype=np.float32))
        mask = torch.tensor(row[self.mask_cols].to_numpy(dtype=np.float32))
        return {"input_values": input_values, "labels": labels, "mask": mask}


def build_feature_extractor(cfg: dict) -> ASTFeatureExtractor:
    fe_cfg = cfg["model"]["feature_extractor"]
    return ASTFeatureExtractor.from_pretrained(
        cfg["model"]["ast_checkpoint"],
        num_mel_bins=fe_cfg["num_mel_bins"],
        max_length=fe_cfg["max_length"],
    )


def build_dataloader(split: str, cfg: dict, feature_extractor: ASTFeatureExtractor,
                      windows_path: str | Path = "outputs/windows/windows.parquet",
                      shuffle: bool | None = None, num_workers: int = 0) -> DataLoader:
    ds = VentanasAudioDataset(windows_path, split, cfg, feature_extractor)
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=shuffle,
                       num_workers=num_workers, drop_last=(split == "train"))


if __name__ == "__main__":
    # Prueba rapida: un lote de validacion y un grafico de ejemplo con su etiqueta.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = load_config()
    fe = build_feature_extractor(cfg)
    dl = build_dataloader("val", cfg, fe, num_workers=0)
    batch = next(iter(dl))
    print("input_values:", batch["input_values"].shape)   # (batch, max_length, num_mel_bins)
    print("labels:", batch["labels"].shape)
    print("mask:", batch["mask"].shape)

    ds = dl.dataset
    especies_positivas = [ds.species[j] for j, v in enumerate(batch["labels"][0]) if v == 1]
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(batch["input_values"][0].T, origin="lower", aspect="auto", cmap="magma")
    ax.set_xlabel("fotograma de tiempo")
    ax.set_ylabel("banda mel")
    ax.set_title(f"Ejemplo de validacion. Especies positivas: {especies_positivas or '(ninguna)'}")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    out_dir = Path("outputs/eda")
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / "ejemplo_espectrograma_ast.png", dpi=110)
    print(f"Guardado en {out_dir / 'ejemplo_espectrograma_ast.png'}")
