#!/usr/bin/env python3
import argparse
from pathlib import Path
import shutil


CSV_NAME = "metadata_RUSLAN_22200.csv"


def main():
    """
    Prepare RUSLAN dataset for CustomDirDataset: copy wavs to out/audio/ and write
    transcriptions to out/transcriptions/ from metadata_RUSLAN_22200.csv (pipe-separated, no header).
    """
    parser = argparse.ArgumentParser(
        description="Prepare RUSLAN dataset into audio/ and transcriptions/ for CustomDirDataset."
    )
    parser.add_argument(
        "--src",
        type=Path,
        required=True,
        help="Path to the ruslan folder containing wavs and metadata_RUSLAN_22200.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/datasets/ruslan"),
        help="Output directory (default: data/datasets/ruslan)",
    )
    args = parser.parse_args()

    src = args.src.resolve()
    out = args.out.resolve()

    if not src.is_dir():
        raise SystemExit(f"Not a directory: {src}")

    csv_path = src / CSV_NAME
    if not csv_path.is_file():
        raise SystemExit(f"Metadata not found: {csv_path}")

    audio_dir = out / "audio"
    text_dir = out / "transcriptions"
    audio_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    wavs_copied = 0
    transcriptions_written = 0
    skipped = 0

    with csv_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("|", 1)
            if len(parts) < 2:
                continue
            stem, text = parts[0].strip(), parts[1].strip()
            wav_src = src / f"{stem}.wav"
            if not wav_src.is_file():
                print(f"Warning: no wav for stem {stem!r}, skipping.")
                skipped += 1
                continue
            dest_wav = audio_dir / f"{stem}.wav"
            shutil.copy2(wav_src, dest_wav)
            wavs_copied += 1
            txt_path = text_dir / f"{stem}.txt"
            txt_path.write_text(text, encoding="utf-8")
            transcriptions_written += 1

    print("Summary:")
    print(f"Wavs copied: {wavs_copied}")
    print(f"Transcriptions written: {transcriptions_written}")
    print(f"Stems skipped (no wav): {skipped}")


if __name__ == "__main__":
    main()
