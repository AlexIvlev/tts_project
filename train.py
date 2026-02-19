import warnings

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.trainer import Trainer
from src.utils.init_utils import set_random_seed, setup_saving_and_logging

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="baseline")
def main(config):
    """
    Main script for training. Instantiates the model, optimizer, scheduler,
    metrics, logger, writer, and dataloaders. Runs Trainer to train and
    evaluate the model.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.trainer.seed)

    project_config = OmegaConf.to_container(config)
    logger = setup_saving_and_logging(config)
    writer = instantiate(config.writer, logger, project_config)

    if config.trainer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.trainer.device

    # setup data_loader instances
    dataloaders = get_dataloaders(config, device)

    # build model architecture, then print to console
    model = instantiate(config.model).to(device)
    logger.info(model)

    # get function handles of loss and metrics
    g_loss = instantiate(config.g_loss).to(device)
    d_loss = instantiate(config.d_loss).to(device)
    loss_function = (g_loss, d_loss)
    metrics = {
        split: [instantiate(m) for m in config.metrics.get(split, [])]
        for split in ["train", "inference"]
    }

    # build optimizer, learning rate scheduler
    g_trainable_params = filter(lambda p: p.requires_grad, model.vocoder.generator.parameters())
    d_trainable_params = list(filter(lambda p: p.requires_grad, model.vocoder.msd.parameters())) + list(filter(lambda p: p.requires_grad, model.vocoder.mpd.parameters()))

    g_optimizer = instantiate(config.g_optimizer, params=g_trainable_params)
    d_optimizer = instantiate(config.d_optimizer, params=d_trainable_params)
    optimizer = (g_optimizer, d_optimizer)
    g_lr_scheduler = instantiate(config.g_scheduler, optimizer=g_optimizer)
    d_lr_scheduler = instantiate(config.d_scheduler, optimizer=d_optimizer)
    lr_scheduler = (g_lr_scheduler, d_lr_scheduler)
    epoch_len = config.trainer.get("epoch_len")

    trainer = Trainer(
        model=model,
        criterion=loss_function,
        metrics=metrics,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        config=config,
        device=device,
        dataloaders=dataloaders,
        epoch_len=epoch_len,
        logger=logger,
        writer=writer,
        skip_oom=config.trainer.get("skip_oom", True),
    )

    trainer.train()


if __name__ == "__main__":
    main()
