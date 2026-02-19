import io
import warnings
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import PIL.Image
import torch
import torchaudio
from hydra.utils import instantiate

from src.datasets.data_utils import get_dataloaders
from src.model.melspec import MelSpectrogram
from src.trainer import Inferencer
from src.utils.init_utils import set_random_seed
from src.utils.io_utils import ROOT_PATH
from src.logger.utils import plot_spectrogram

warnings.filterwarnings("ignore", category=UserWarning)
plt.switch_backend("agg")


def plot_waveform(waveform, name=None):
    plt.figure(figsize=(20, 3))
    plt.plot(waveform.squeeze().cpu().numpy())
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")
    plt.title(name)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close()
    buf.seek(0)
    return PIL.Image.open(buf).convert("RGB")


def hstack(imgs):
    w = sum(i.width for i in imgs)
    h = max(i.height for i in imgs)
    dst = PIL.Image.new("RGB", (w, h), (255, 255, 255))
    x = 0
    for img in imgs:
        dst.paste(img, (x, 0))
        x += img.width
    return dst


def vstack(imgs):
    w = max(i.width for i in imgs)
    h = sum(i.height for i in imgs)
    dst = PIL.Image.new("RGB", (w, h), (255, 255, 255))
    y = 0
    for img in imgs:
        dst.paste(img, (0, y))
        y += img.height
    return dst


def make_comparison_image(real_audio, fake_audio, real_mel, fake_mel, save_path):
    imgs = [
        plot_waveform(real_audio, "Real — Waveform"),
        plot_waveform(fake_audio, "Fake — Waveform"),
        plot_spectrogram(real_mel.squeeze().cpu().T, "Real — Mel"),
        plot_spectrogram(fake_mel.squeeze().cpu().T, "Fake — Mel"),
    ]
    vstack(imgs).save(save_path)


def run_analysis(config, model, dataloaders, save_path, device, mel_transform):
    sr = config.get("analysis", {}).get("sr", 22050)

    for part, dataloader in dataloaders.items():
        for batch_idx, batch in enumerate(dataloader):
            real_audio = batch["audio"].to(device)
            names = batch.get("paths") or [
                f"sample_{batch_idx}_{i}" for i in range(real_audio.shape[0])
            ]

            with torch.no_grad():
                mel_from_model = model.mel_generator(audio=real_audio)
                vocoder_out = model.vocoder(mel_from_model)
                fake_audio = vocoder_out["fake_waveform"]
                real_mel = mel_from_model
                fake_mel = mel_transform(fake_audio)

            for i, name in enumerate(names):
                stem = Path(str(name)).stem
                torchaudio.save(str(save_path / f"real_{stem}.wav"), real_audio[i].squeeze().unsqueeze(0).cpu(), sr)
                torchaudio.save(str(save_path / f"fake_{stem}.wav"), fake_audio[i].squeeze().unsqueeze(0).cpu(), sr)
                make_comparison_image(
                    real_audio[i], fake_audio[i],
                    real_mel[i], fake_mel[i],
                    save_path / f"cmp_{stem}.png",
                )


@hydra.main(version_base=None, config_path="src/configs", config_name="inference")
def main(config):
    set_random_seed(config.inferencer.seed)

    if config.inferencer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.inferencer.device

    dataloaders = get_dataloaders(config, device)
    model = instantiate(config.model).to(device)
    metrics = {"inference": []}

    save_path = ROOT_PATH / "data" / "saved" / config.inferencer.save_path
    save_path.mkdir(exist_ok=True, parents=True)

    inferencer = Inferencer(
        model=model,
        config=config,
        device=device,
        dataloaders=dataloaders,
        save_path=save_path,
        metrics=metrics,
        skip_model_load=False,
    )

    logs = inferencer.run_inference()

    for part in logs.keys():
        for key, value in logs[part].items():
            print(f"{part + '_' + key:15s}: {value}")

    if config.get("analysis", {}).get("enabled", False):
        print("\nRunning analysis...")
        mel_transform = MelSpectrogram().to(device)
        run_analysis(config, model, dataloaders, save_path, device, mel_transform)
        print(f"Analysis saved to {save_path}")


if __name__ == "__main__":
    main()
