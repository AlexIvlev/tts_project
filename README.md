# HiFiGAN Vocoder for Russian TTS (RUSLAN)

## About

PyTorch-based HiFiGAN vocoder implementation for a Deep Learning for Audio course assignment in the HSE Master's program.

The model is trained on the RUSLAN Russian TTS dataset (22050 Hz, ~31h, single speaker) and converts mel-spectrograms to high-quality audio waveforms.

Experiment reports and analysis are located in the `notebooks/` folder.

## Installation

Required Python version: `python >= 3.10`

Follow these steps to install the project:

**1. (Optional) Create and activate a new environment using `conda` or `venv`.**

`conda` version:
```bash
# create env
conda create -n project_env python=3.10

# activate env
conda activate project_env
```

`venv` version:
```bash
# create env
python3 -m venv project_env

# activate env
source project_env/bin/activate
```

**2. Install all required packages:**
```bash
pip install -r requirements.txt
```

**3. Install `pre-commit`:**
```bash
pre-commit install
```

## Dataset Preparation

### 1. Download RUSLAN

Download the RUSLAN dataset from the [official website](https://ruslan-corpus.github.io/) and place it in a folder with the following structure:
```
{ruslan_raw}/
├── 000000_RUSLAN.wav
├── 000001_RUSLAN.wav
├── ...
└── metadata_RUSLAN_22200.csv
```

`metadata_RUSLAN_22200.csv` is pipe-separated with no header: `stem|text`.

### 2. Prepare

Run the prepare script to organize the dataset into the expected structure:
```bash
python prepare_ruslan.py --src {path_to_raw_ruslan} --out {output_dir}
```

**Example:**
```bash
python prepare_ruslan.py --src /RUSLAN --out data/datasets/ruslan
```

**Result:**
```
data/datasets/ruslan/
├── audio/
│   ├── 000000_RUSLAN.wav
│   └── ...
└── transcriptions/
    ├── 000000_RUSLAN.txt
    └── ...
```

The first training run will build `custom_dir_index.json` in that root automatically.

## Training
```bash
python train.py --config-name ruslan_train \
    datasets.train.data_dir={train_data_dir} \
    datasets.val.data_dir={val_data_dir} \
    trainer.save_dir={save_dir}
```

**Example:**
```bash
python train.py --config-name ruslan_train \
    datasets.train.data_dir=data/datasets/ruslan \
    datasets.val.data_dir=data/datasets/ruslan \
    trainer.save_dir=saved/my_experiment
```

To resume training from a checkpoint:
```bash
python train.py --config-name ruslan_train \
    datasets.train.data_dir={train_data_dir} \
    datasets.val.data_dir={val_data_dir} \
    trainer.resume_from={path_to_checkpoint}
```

## Inference

### Basic inference

Runs the vocoder on a dataset split and saves generated wavs to `data/saved/{save_path}/`.
```bash
python synthesize.py --config-name inference model=train datasets=ruslan_infer \
    inferencer.from_pretrained={path_to_checkpoint} \
    inferencer.save_path={save_path} \
    datasets.inference.data_dir={data_dir} \
    datasets.inference.segment_size=null \
    datasets.inference.part=inference \
    +datasets.inference.limit={n_samples} \
    inferencer.device_tensors=["audio"] \
    dataloader.num_workers=0
```

**Example:**
```bash
python synthesize.py --config-name inference model=train datasets=ruslan_infer \
    inferencer.from_pretrained=saved/testing/checkpoint-epoch115.pth \
    inferencer.save_path=ruslan_sample \
    datasets.inference.data_dir=data/datasets/ruslan \
    datasets.inference.segment_size=null \
    datasets.inference.part=inference \
    +datasets.inference.limit=20 \
    inferencer.device_tensors=["audio"] \
    dataloader.num_workers=0
```

### Inference with analysis

Add `analysis.enabled=true` to also save side-by-side comparisons of real vs synthesized audio. For each sample, the script saves:

- `real_{stem}.wav` -- original audio
- `fake_{stem}.wav` -- vocoder output
- `cmp_{stem}.png` -- 2x2 comparison grid: waveforms (top) and mel-spectrograms (bottom) for both real and fake
```bash
python synthesize.py --config-name inference model=train datasets=ruslan_infer \
    inferencer.from_pretrained={path_to_checkpoint} \
    inferencer.save_path={save_path} \
    datasets.inference.data_dir={data_dir} \
    datasets.inference.segment_size=null \
    datasets.inference.part=inference \
    inferencer.device_tensors=["audio"] \
    dataloader.num_workers=0 \
    analysis.enabled=true
```

**Example:**
```bash
python synthesize.py --config-name inference model=train datasets=ruslan_infer \
    inferencer.from_pretrained=saved/testing/checkpoint-epoch115.pth \
    inferencer.save_path=mos_test \
    datasets.inference.data_dir=mos_test \
    datasets.inference.segment_size=null \
    datasets.inference.part=inference \
    inferencer.device_tensors=["audio"] \
    dataloader.num_workers=0 \
    analysis.enabled=true
```

## Credits

Based on [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template) and the original HiFi-GAN paper: Kong et al., "HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis," NeurIPS 2020.

## License

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](/LICENSE)