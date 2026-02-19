import torch
import torch.nn as nn


class TTS(nn.Module):
    """
    TTS pipeline: text or waveform → mel spectrogram → waveform.

    Args:
        mel_generator: MelSpectrogram
        vocoder: mel-to-waveform module
    """
    def __init__(self, mel_generator: nn.Module, vocoder: nn.Module) -> None:
        super().__init__()
        self.mel_generator = mel_generator
        self.vocoder = vocoder

    def forward(self, **kwargs) -> torch.Tensor:
        mel = self.mel_generator(**kwargs)
        return self.vocoder(mel)
