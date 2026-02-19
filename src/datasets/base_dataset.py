import logging
import random
import torchaudio
from torch.utils.data import Dataset
import torch

logger = logging.getLogger(__name__)


class BaseDataset(Dataset):
    """
    Base class for the datasets.

    Given a proper index (list[dict]), allows to process different datasets
    for the same task in the identical manner. Therefore, to work with
    several datasets, the user only have to define index in a nested class.
    """

    def __init__(
        self,
        index,
        target_sr=22050,
        limit=None,
        shuffle_index=False,
        segment_size=8192,
    ):

        self._assert_index_is_valid(index)
        index = self._shuffle_and_limit_index(index, limit, shuffle_index)
        self._index: list[dict] = index
        self.target_sr = target_sr
        self.segment_size = segment_size

    def __getitem__(self, ind):
        """
        Get element from the index, preprocess it, and combine it
        into a dict.

        Args:
            ind (int): index in the self.index list.
        Returns:
            instance_data (dict): dict, containing instance
                (a single dataset element).
        """
        data_dict = self._index[ind]
        text = data_dict['text']
        path = data_dict['path']

        if data_dict.get("has_audio", False):

            audio_path = data_dict["path"]
            norm_transcript = data_dict["text"]
            audio = self.load_audio(audio_path)
            if self.segment_size is not None:
                T = audio.shape[-1]
                if T > self.segment_size:

                    start = torch.randint(0, T - self.segment_size + 1, (1,)).item()
                    audio = audio[:, start:start + self.segment_size]

            instance_data = {
                "audio": audio,
                "text": norm_transcript,
                "path": audio_path,
            }

            return instance_data
        
        instance_data = {
            "text": text,
            "path": path,
        }
        return instance_data
    
    def __len__(self):
        """
        Get length of the dataset (length of the index).
        """
        return len(self._index)

    def load_audio(self, path):
        audio_tensor, sr = torchaudio.load(path)
        audio_tensor = audio_tensor[0:1, :]  # remove all channels but the first
        target_sr = self.target_sr
        if sr != target_sr:
            audio_tensor = torchaudio.functional.resample(audio_tensor, sr, target_sr)
        return audio_tensor

    @staticmethod
    def _assert_index_is_valid(index):
        """
        Check the structure of the index and ensure it satisfies the desired
        conditions.

        Args:
            index (list[dict]): list, containing dict for each element of
                the dataset. The dict has required metadata information,
                such as label and object path.
        """
        for entry in index:
            assert "path" in entry, (
                "Each dataset item should include field 'path'" " - path to audio file."
            )
            assert "text" in entry, (
                "Each dataset item should include field 'text'"
                " - object ground-truth transcription."
            )

    @staticmethod
    def _shuffle_and_limit_index(index, limit, shuffle_index):
        """
        Shuffle elements in index and limit the total number of elements.

        Args:
            index (list[dict]): list, containing dict for each element of
                the dataset. The dict has required metadata information,
                such as label and object path.
            limit (int | None): if not None, limit the total number of elements
                in the dataset to 'limit' elements.
            shuffle_index (bool): if True, shuffle the index. Uses python
                random package with seed 42.
        """
        if shuffle_index:
            random.seed(42)
            random.shuffle(index)

        if limit is not None:
            index = index[:limit]
        return index
