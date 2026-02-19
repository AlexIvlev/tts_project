from torch.nn.utils.rnn import pad_sequence


def collate_fn(dataset_items: list[dict]) -> dict:
    """
    Pads and collates a list of dataset items into a single batch.

    Args:
        dataset_items (list[dict]): list of objects from dataset.__getitem__.

    Returns:
        dict[Tensor]: dict containing batch-version of the tensors.
    """
    batch = {
        'texts': [item['text'] for item in dataset_items],
        'paths': [item['path'] for item in dataset_items],
        'sample_rate': 22050,
    }

    if dataset_items[0].get('audio') is not None:
        batch['audio'] = pad_sequence(
            [item['audio'].squeeze(0) for item in dataset_items],
            batch_first=True,
            padding_value=0.0,
        ).unsqueeze(1)

    return batch
