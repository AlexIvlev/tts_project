import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils import weight_norm, spectral_norm
from typing import List

from src.model.melspec import MelSpectrogram


# utils

def _pad(k: int, d: int) -> int:
    return (k * d - d) // 2


def _init(m, std: float = 0.01):
    if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose1d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, std)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


# Generator

class MRFBlock(nn.Module):
    def __init__(self, channels: int, kr: List[int], Dr: List[int]):
        super().__init__()
        self.convs = nn.ModuleList(
            weight_norm(nn.Conv1d(channels, channels, k, dilation=d, padding=_pad(k, d)))
            for k in kr for d in Dr
        )
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x: Tensor) -> Tensor:
        for conv in self.convs:
            x = x + self.act(conv(x))
        return x


class Generator(nn.Module):
    """
    Mel-spectrogram → waveform upsampling network.
    Input:  [B, n_mels, T]
    Output: dict with fake_waveform, real_spectrogram, fake_spectrogram
    """
    def __init__(
        self,
        n_mels: int = 80,
        hu: int = 512,
        ku: List[int] = [16, 16, 4, 4],
        kr: List[int] = [3, 7, 11],
        Dr: List[int] = [1, 3, 5],
    ):
        super().__init__()
        self.mel_generator = MelSpectrogram()
        self.enc_conv = weight_norm(nn.Conv1d(n_mels, hu, 7, padding=3))
        self.act = nn.LeakyReLU(0.1)

        self.ups = nn.ModuleList()
        self.mrfs = nn.ModuleList()

        for l in range(len(ku)):
            in_ch  = hu // 2 ** l
            out_ch = hu // 2 ** (l + 1)
            up = nn.ConvTranspose1d(in_ch, out_ch, ku[l], stride=ku[l] // 2)
            _init(up)
            self.ups.append(weight_norm(up))
            self.mrfs.append(MRFBlock(out_ch, kr, Dr))

        final = nn.Conv1d(out_ch, 1, 1, padding="same")
        _init(final)
        self.final_conv = weight_norm(final)

    def forward(self, real_spectrogram: Tensor) -> dict:
        x = self.act(self.enc_conv(real_spectrogram))
        for up, mrf in zip(self.ups, self.mrfs):
            x = mrf(up(x))
        x = self.act(x)
        fake_waveform = torch.tanh(self.final_conv(x))

        fake_spectrogram = self.mel_generator(fake_waveform)
        fake_spectrogram, real_spectrogram = self.pad(fake_spectrogram, real_spectrogram)

        return {
            "fake_waveform":    fake_waveform,
            "real_spectrogram": real_spectrogram,
            "fake_spectrogram": fake_spectrogram,
        }

    def pad(self, mel1: Tensor, mel2: Tensor):
        T = max(mel1.size(-1), mel2.size(-1))
        p1, p2 = T - mel1.size(-1), T - mel2.size(-1)
        v = self.mel_generator.pad_value
        if p1 > 0:
            mel1 = F.pad(mel1, (0, p1), value=v)
        if p2 > 0:
            mel2 = F.pad(mel2, (0, p2), value=v)
        return mel1, mel2


# MPD

class PeriodDiscriminator(nn.Module):
    """Single-period sub-discriminator. Input: [B, 1, T]"""
    def __init__(self, p: int):
        super().__init__()
        self.p = p
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1,    64,   (5, 1), stride=(3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(64,   128,  (5, 1), stride=(3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(128,  512,  (5, 1), stride=(3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(512,  1024, (5, 1), stride=(3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(1024, 1024, (5, 1),                padding=(2, 0))),
        ])
        self.act  = nn.LeakyReLU(0.1)
        self.conv = weight_norm(nn.Conv2d(1024, 1, (3, 1), padding=(1, 0)))

    def forward(self, x: Tensor) -> list:
        B, C, T = x.shape
        pad = (self.p - T % self.p) % self.p
        if pad > 0:
            x = F.pad(x, (0, pad), mode="reflect")
            T += pad
        x = x.view(B, C, T // self.p, self.p)

        features = []
        for conv in self.convs:
            x = self.act(conv(x))
            features.append(x)
        x = self.conv(x)
        features.append(x)
        return features


class MultiPeriodDiscriminator(nn.Module):
    """Ensemble of PeriodDiscriminators. Input: fake/real [B, 1, T]"""
    def __init__(self, periods: List[int] = [2, 3, 5, 7, 11]):
        super().__init__()
        self.discriminators = nn.ModuleList(PeriodDiscriminator(p) for p in periods)

    def forward(self, fake_waveform: Tensor, real_waveform: Tensor):
        fake_feats, real_feats = [], []
        for d in self.discriminators:
            fake_feats.append(d(fake_waveform))
            real_feats.append(d(real_waveform))
        return fake_feats, real_feats


# MSD

class ScaleDisciminator(nn.Module):
    """Single-scale sub-discriminator. Input: [B, 1, T]"""
    def __init__(self, use_spectral_norm: bool = False):
        super().__init__()
        norm = spectral_norm if use_spectral_norm else weight_norm
        self.convs = nn.ModuleList([
            norm(nn.Conv1d(1,    128,  15, stride=1, padding=7)),
            norm(nn.Conv1d(128,  128,  41, stride=2, groups=4,  padding=20)),
            norm(nn.Conv1d(128,  256,  41, stride=2, groups=16, padding=20)),
            norm(nn.Conv1d(256,  512,  41, stride=4, groups=16, padding=20)),
            norm(nn.Conv1d(512,  1024, 41, stride=4, groups=16, padding=20)),
            norm(nn.Conv1d(1024, 1024, 41, stride=1, groups=16, padding=20)),
            norm(nn.Conv1d(1024, 1024, 5,  stride=1, padding=2)),
        ])
        self.act  = nn.LeakyReLU(0.1)
        self.conv = norm(nn.Conv1d(1024, 1, 3, stride=1, padding=1))

    def forward(self, x: Tensor) -> list:
        features = []
        for conv in self.convs:
            x = self.act(conv(x))
            features.append(x)
        x = self.conv(x)
        features.append(x)
        return features


class MultiScaleDiscriminator(nn.Module):
    """Ensemble of ScaleDiscriminators at different resolutions."""
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([
            ScaleDisciminator(use_spectral_norm=True),
            ScaleDisciminator(use_spectral_norm=False),
            ScaleDisciminator(use_spectral_norm=False),
        ])
        self.avgpools = nn.ModuleList([
            nn.Identity(),
            nn.AvgPool1d(kernel_size=4, stride=2, padding=2),
            nn.AvgPool1d(kernel_size=4, stride=2, padding=2),
        ])

    def forward(self, fake_waveform: Tensor, real_waveform: Tensor):
        fake_feats, real_feats = [], []
        for avg, d in zip(self.avgpools, self.discriminators):
            fake_waveform = avg(fake_waveform)
            real_waveform = avg(real_waveform)
            fake_feats.append(d(fake_waveform))
            real_feats.append(d(real_waveform))
        return fake_feats, real_feats


# HiFiGAN

class HiFiGAN(nn.Module):
    """
    HiFi-GAN vocoder: generator + dual discriminator system.
    Reference: Kong et al., NeurIPS 2020 (https://arxiv.org/pdf/2010.05646)
    """
    def __init__(
        self,
        n_mels:  int       = 80,
        hu:      int       = 512,
        ku:      List[int] = [16, 16, 4, 4],
        kr:      List[int] = [3, 7, 11],
        Dr:      List[int] = [1, 3, 5],
        periods: List[int] = [2, 3, 5, 7, 11],
    ):
        super().__init__()
        self.mpd       = MultiPeriodDiscriminator(periods=periods)
        self.msd       = MultiScaleDiscriminator()
        self.generator = Generator(n_mels, hu, ku, kr, Dr)

    def forward(self, spectrogram: Tensor, **batch) -> dict:
        return self.generator(spectrogram)

    def generate(self, spectrogram: Tensor, **batch) -> dict:
        return self.forward(spectrogram)

    def discriminate(self, fake_waveform: Tensor, audio: Tensor, train_d: bool, **batch) -> dict:
        if train_d:
            fake_waveform = fake_waveform.detach()
        padded_fake, padded_real = self.pad_pair(fake_waveform, audio)
        period_features_fake, period_features_real = self.mpd(padded_fake, padded_real)
        scale_features_fake,  scale_features_real  = self.msd(padded_fake, padded_real)
        return {
            "mpd_features_fake": period_features_fake,
            "mpd_features_real": period_features_real,
            "msd_features_fake": scale_features_fake,
            "msd_features_real": scale_features_real,
        }

    def pad_pair(self, a1: Tensor, a2: Tensor):
        T = max(a1.shape[-1], a2.shape[-1])
        p1, p2 = T - a1.shape[-1], T - a2.shape[-1]
        if p1 > 0:
            a1 = F.pad(a1, (0, p1))
        if p2 > 0:
            a2 = F.pad(a2, (0, p2))
        return a1, a2
