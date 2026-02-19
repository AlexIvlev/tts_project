from src.logger.utils import plot_spectrogram
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer
import torch

class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def process_batch(self, batch, metrics: MetricTracker):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)

        metric_funcs = self.metrics["train"] if self.is_train else self.metrics["inference"]

        outputs = self.model(**batch)
        batch.update(outputs)

        outputs = self.model.vocoder.discriminate(**batch, train_d=True)
        batch.update(outputs)

        if self.is_train:
            self.d_optimizer.zero_grad()
            d_loss = self.d_criterion(**batch)
            batch.update(d_loss)
            batch["discriminator_loss"].backward()
            self._clip_grad_norm('d')
            self.d_optimizer.step()

            self.g_optimizer.zero_grad()
            outputs = self.model.vocoder.discriminate(**batch, train_d=False)
            batch.update(outputs)

            g_loss = self.g_criterion(**batch)
            batch.update(g_loss)
            batch["generator_loss"].backward()
            self._clip_grad_norm('g')
            self.g_optimizer.step()

            if self.g_scheduler is not None:
                self.g_scheduler.step()
            if self.d_scheduler is not None:
                self.d_scheduler.step()

        if self.is_train:
            for loss_name in self.config.writer.loss_names:
                metrics.update(loss_name, batch[loss_name].item())

        for met in metric_funcs:
            metrics.update(met.name, met(**batch))
        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        try:
            self.log_spectrogram(**batch)
        except Exception as e:
            self.logger.warning(f"Failed to log spectrogram: {e}")
        try:
            self.log_audio(**batch)
        except Exception as e:
            self.logger.warning(f"Failed to log audio: {e}")

    def _random_idx(self, batch_size: int) -> int:
        return 0 if batch_size == 1 else torch.randint(0, batch_size, (1,)).item()

    def log_audio(self, fake_waveform, audio, sample_rate=22050, **batch):
        idx = self._random_idx(fake_waveform.size(0))
        self.writer.add_audio("fake_audio", fake_waveform[idx].detach().cpu(), sample_rate=sample_rate)
        self.writer.add_audio("real_audio", audio[idx].detach().cpu(), sample_rate=sample_rate)

    def log_spectrogram(self, real_spectrogram, fake_spectrogram, **batch):
        idx = self._random_idx(real_spectrogram.size(0))
        self.writer.add_image("real_spectrogram", plot_spectrogram(real_spectrogram[idx].detach().cpu()))
        self.writer.add_image("fake_spectrogram", plot_spectrogram(fake_spectrogram[idx].detach().cpu()))
