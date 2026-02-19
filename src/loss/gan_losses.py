import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.functional import l1_loss
from typing import Dict, List


class GANLoss(nn.Module):
    """
    Least Squares GAN objective for stable adversarial training.

    Implements LSGAN loss which uses mean squared error instead of
    binary cross-entropy. This formulation provides non-vanishing
    gradients even when the discriminator is confident.

    Mathematical formulation:
        For discriminator: E[(D(real)-1)²] + E[D(fake)²]
        For generator: E[(D(fake)-1)²]

    Args:
        is_disc: If True, compute discriminator loss; else generator loss

    Reference:
        Mao et al., "Least Squares Generative Adversarial Networks", ICCV 2017
    """
    def __init__(self, is_disc: bool):
        super().__init__()
        self.discriminator_mode = is_disc

    def forward(
            self,
            predictions: Tensor,
            ground_truth_predictions: Tensor
    ) -> Tensor:
        """
        Compute adversarial loss for a single discriminator output.

        Args:
            predictions: Discriminator scores for generated samples
            ground_truth_predictions: Discriminator scores for real samples

        Returns:
            Scalar loss value
        """
        if self.discriminator_mode:
            # Discriminator: penalize for not giving 1 to real, 0 to fake
            real_sample_loss = torch.mean(
                (ground_truth_predictions - 1.0) ** 2
            )
            fake_sample_loss = torch.mean(predictions ** 2)
            total_loss = real_sample_loss + fake_sample_loss
        else:
            # Generator: penalize for not fooling discriminator (not getting 1)
            total_loss = torch.mean((predictions - 1.0) ** 2)

        return total_loss


class DiscriminatorLoss(nn.Module):
    """
    Complete discriminator training objective for HiFi-GAN.

    Aggregates adversarial losses across all sub-discriminators in
    both Multi-Period and Multi-Scale discriminator ensembles.

    The discriminator learns to distinguish real from generated audio
    by minimizing classification errors across multiple representations.
    """
    def __init__(self):
        super().__init__()
        self.adversarial_criterion = GANLoss(is_disc=True)

    def forward(
            self,
            mpd_features_fake: List[List[Tensor]],
            mpd_features_real: List[List[Tensor]],
            msd_features_fake: List[List[Tensor]],
            msd_features_real: List[List[Tensor]],
            **batch_data
    ) -> Dict[str, Tensor]:
        """
        Compute discriminator loss across all critics.

        Extracts final decision layer from each sub-discriminator
        (both period-based and scale-based) and sums their losses.

        Args:
            mpd_features_fake: Period discriminator features for generated audio
            mpd_features_real: Period discriminator features for real audio
            msd_features_fake: Scale discriminator features for generated audio
            msd_features_real: Scale discriminator features for real audio
            **batch_data: Additional batch information (unused)

        Returns:
            Dictionary with single 'discriminator_loss' key
        """
        period_critic_loss = sum(
            self.adversarial_criterion(
                fake_pyramid[-1],
                real_pyramid[-1]
            )
            for fake_pyramid, real_pyramid in zip(
                mpd_features_fake, mpd_features_real
            )
        )

        scale_critic_loss = sum(
            self.adversarial_criterion(
                fake_pyramid[-1],
                real_pyramid[-1]
            )
            for fake_pyramid, real_pyramid in zip(
                msd_features_fake, msd_features_real
            )
        )

        combined_loss = period_critic_loss + scale_critic_loss

        return {'discriminator_loss': combined_loss}


class FeatureMatchingLoss(nn.Module):
    """
    Perceptual similarity loss based on discriminator internals.

    Encourages generated audio to match real audio not just at the
    decision layer, but throughout the discriminator's feature hierarchy.
    This captures perceptually-relevant differences that the discriminator
    has learned to detect.

    Computed as L1 distance between intermediate feature maps from
    discriminator layers.

    Mathematical formulation:
        L_FM = Σ_layers ||features_real - features_fake||_1
    """
    def __init__(self):
        super().__init__()

    def forward(
            self,
            generated_feature_pyramid: List[List[Tensor]],
            reference_feature_pyramid: List[List[Tensor]]
    ) -> Tensor:
        """
        Compute feature matching loss across discriminator hierarchies.

        Iterates through all sub-discriminators and their intermediate
        layers, accumulating L1 distances between corresponding features.

        Args:
            generated_feature_pyramid: Features from fake audio
            reference_feature_pyramid: Features from real audio

        Returns:
            Accumulated L1 distance across all feature levels
        """
        accumulated_distance = 0.0

        for fake_features, real_features in zip(
                generated_feature_pyramid, reference_feature_pyramid
        ):
            for fake_layer, real_layer in zip(fake_features, real_features):
                accumulated_distance += l1_loss(fake_layer, real_layer)

        return accumulated_distance


class GeneratorLoss(nn.Module):
    """
    Complete generator training objective for HiFi-GAN.

    Combines three complementary loss components:
    1. Adversarial loss: Fool the discriminator
    2. Feature matching: Match discriminator's internal representations
    3. Mel-spectrogram loss: Match time-frequency structure

    Final objective:
        L_G = L_adv + λ_fm * L_FM + λ_mel * L_mel

    where λ_fm = 2.0 and λ_mel = 45.0 (empirically determined)
    """
    def __init__(self):
        super().__init__()
        self.adversarial_criterion = GANLoss(is_disc=False)
        self.perceptual_criterion = FeatureMatchingLoss()
        self.spectral_criterion = nn.L1Loss()

        # Loss weighting factors from paper
        self.feature_matching_weight = 2.0
        self.mel_reconstruction_weight = 45.0

    def forward(
            self,
            mpd_features_fake: List[List[Tensor]],
            mpd_features_real: List[List[Tensor]],
            msd_features_fake: List[List[Tensor]],
            msd_features_real: List[List[Tensor]],
            real_spectrogram: Tensor,
            fake_spectrogram: Tensor,
            **batch_data
    ) -> Dict[str, Tensor]:
        """
        Compute generator loss with all three components.

        Args:
            mpd_features_fake: Period discriminator features for generated audio
            mpd_features_real: Period discriminator features for real audio
            msd_features_fake: Scale discriminator features for generated audio
            msd_features_real: Scale discriminator features for real audio
            real_spectrogram: Ground truth mel-spectrogram
            fake_spectrogram: Reconstructed mel-spectrogram from generated audio
            **batch_data: Additional batch information (unused)

        Returns:
            Dictionary containing:
                - generator_loss: Combined weighted loss
                - adv_loss: Adversarial component (for logging)
                - feature_loss: Feature matching component (for logging)
                - mel_loss: Mel-spectrogram component (for logging)
        """
        # Ensure spectrograms have batch dimension for loss computation
        if real_spectrogram.ndim == 3:
            real_spectrogram = real_spectrogram.unsqueeze(1)
        if fake_spectrogram.ndim == 3:
            fake_spectrogram = fake_spectrogram.unsqueeze(1)

        # Component 1: Adversarial loss across all critics
        period_adversarial = sum(
            self.adversarial_criterion(
                fake_pyramid[-1],
                real_pyramid[-1]
            )
            for fake_pyramid, real_pyramid in zip(
                mpd_features_fake, mpd_features_real
            )
        )

        scale_adversarial = sum(
            self.adversarial_criterion(
                fake_pyramid[-1],
                real_pyramid[-1]
            )
            for fake_pyramid, real_pyramid in zip(
                msd_features_fake, msd_features_real
            )
        )

        adversarial_component = period_adversarial + scale_adversarial

        # Component 2: Feature matching loss
        period_perceptual = self.perceptual_criterion(
            mpd_features_fake, mpd_features_real
        )
        scale_perceptual = self.perceptual_criterion(
            msd_features_fake, msd_features_real
        )

        perceptual_component = period_perceptual + scale_perceptual

        # Component 3: Mel-spectrogram reconstruction loss
        spectral_component = self.spectral_criterion(
            fake_spectrogram, real_spectrogram
        )

        # Weighted combination
        total_generator_loss = (
                adversarial_component +
                self.feature_matching_weight * perceptual_component +
                self.mel_reconstruction_weight * spectral_component
        )

        return {
            'generator_loss': total_generator_loss,
            'adv_loss': adversarial_component,
            'feature_loss': perceptual_component,
            'mel_loss': spectral_component
        }
