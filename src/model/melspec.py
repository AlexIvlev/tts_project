from dataclasses import dataclass

import torch
from torch import nn

import torchaudio
import librosa


@dataclass
class MelSpectrogramConfig:
    sr: int = 22050
    win: int = 1024
    hop: int = 256
    n_fft: int = 1024
    f_min: int = 0
    f_max: int = 8000
    n_mels: int = 80
    power: float = 1.0
    pad: float = -11.5129251


class MelSpectrogram(nn.Module):

    def __init__(self, config: MelSpectrogramConfig = MelSpectrogramConfig()):
        super(MelSpectrogram, self).__init__()

        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=config.sr,
            win_length=config.win,
            hop_length=config.hop,
            n_fft=config.n_fft,
            f_min=config.f_min,
            f_max=config.f_max,
            n_mels=config.n_mels
        )

        self.mel_spectrogram.spectrogram.power = config.power
        self.pad_value = config.pad

        mel_basis = librosa.filters.mel(
            sr=config.sr,
            n_fft=config.n_fft,
            n_mels=config.n_mels,
            fmin=config.f_min,
            fmax=config.f_max
        ).T
        self.mel_spectrogram.mel_scale.fb.copy_(torch.tensor(mel_basis))

    def forward(self, audio: torch.Tensor, **batch) -> torch.Tensor:
        mel = self.mel_spectrogram(audio.squeeze(1)).clamp_(min=1e-5).log_()
        return mel
