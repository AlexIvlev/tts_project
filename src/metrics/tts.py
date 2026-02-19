import torch.nn as nn

from src.metrics.base_metric import BaseMetric


class L1(BaseMetric):
    """
    Measures L1 distance between mel-spectrograms.

    Computes mean absolute error between generated and reference
    mel-spectrograms. This metric correlates with perceptual quality
    as mel-scale approximates human auditory perception.

    Lower values indicate closer match to ground truth.

    Mathematical formulation:
        L1 = (1/N) * Σ|mel_generated - mel_reference|
    where N is the total number of time-frequency bins.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss = nn.L1Loss()

    def __call__(self, **batch):
        pred_mel = batch["fake_spectrogram"]
        target_mel = batch["real_spectrogram"]

        return self.loss(pred_mel, target_mel)
