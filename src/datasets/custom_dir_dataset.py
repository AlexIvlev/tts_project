import json
import logging
from pathlib import Path
from tqdm import tqdm

from src.datasets.base_dataset import BaseDataset

logger = logging.getLogger(__name__)

TARGET_SR = 22050
TRAIN_RATIO = 0.93


class CustomDirDataset(BaseDataset):
    """
    Dataset that loads a directory with audio/ and transcriptions/ subdirs.
    Each audio file (e.g. audio/001.wav) is paired with transcriptions/001.txt by stem.
    Audio is resampled to 22050 Hz in load_audio (BaseDataset) for 44100 Hz sources like RUSLAN.
    """

    def __init__(
        self,
        data_dir: str,
        part: str,
        segment_size: int = 8192,
        target_sr: int = TARGET_SR,
        train_ratio: float = TRAIN_RATIO,
        *args,
        **kwargs,
    ):
        """
        Args:
            data_dir: Root directory containing audio/ and transcriptions/ subdirs.
            part: "train" or "val".
            segment_size: Length of random segment in samples.
            target_sr: Target sample rate; audio is resampled to this in load_audio (default 22050).
            train_ratio: Fraction of data used for train split; rest is val (default 0.93).
        """
        assert part in ("train", "val", "inference"), "part must be 'train' or 'val'"
        self._data_dir = Path(data_dir).absolute().resolve()
        self._part = part
        self._train_ratio = train_ratio

        full_index = self._get_or_load_index()
        index = self._split_index(full_index, part)

        super().__init__(
            index=index,
            target_sr=target_sr,
            segment_size=segment_size,
            *args,
            **kwargs,
        )

    def _get_or_load_index(self):
        index_path = self._data_dir / "custom_dir_index.json"
        if index_path.exists():
            with index_path.open(encoding="utf-8") as f:
                index = json.load(f)
            return index
        index = self._create_index()
        with index_path.open("w", encoding="utf-8") as f:
            json.dump(index, f, indent=2, ensure_ascii=False)
        return index

    def _create_index(self):
        audio_dir = self._data_dir / "audio"
        text_dir = self._data_dir / "transcriptions"
        if not audio_dir.is_dir():
            raise FileNotFoundError(f"Expected directory: {audio_dir}")
        if not text_dir.is_dir():
            raise FileNotFoundError(f"Expected directory: {text_dir}")

        index = []
        # Prefer iterating over transcriptions so we only include samples that have text
        text_paths = sorted(
            p for p in text_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".txt"
        )
        for txt_path in tqdm(text_paths, desc="Building CustomDir index"):
            stem = txt_path.stem
            wav_path = audio_dir / f"{stem}.wav"
            if not wav_path.exists():
                logger.warning("Skipping %s: no matching audio %s", txt_path.name, wav_path.name)
                continue
            with txt_path.open(encoding="utf-8") as f:
                text = f.read().strip()
            index.append({
                "path": str(wav_path.resolve()),
                "text": text,
                "has_audio": True,
            })
        return index

    def _split_index(self, full_index: list, part: str) -> list:
        if part == "inference":
            return full_index
        n = len(full_index)
        split_idx = int(round(n * self._train_ratio))
        if part == "train":
            return full_index[:split_idx]
        return full_index[split_idx:]
