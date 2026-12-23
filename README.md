# arXiv <!-- arXiv paper URL --> (ICLR 2027)

This repository contains the only official code implementation of *Large Language Models as Tutors of Clinical Semantics for Learning Cardiac Representations*. All other uploaded versions of the code are simplified demos.

## Overview

Follow the tutorial below to evaluate our pretrained ECG encoder on downstream tasks using linear probing. We use the training, validation, and test splits provided by MERL (ICML 2024) for these tasks.

## Backbone Implementation

The two files in [`backbone/`](backbone/) — [`encoder.py`](backbone/encoder.py) and [`wavlm.py`](backbone/wavlm.py) — together provide the complete ECG backbone implementation.

## Installation

You need Linux, Python 3.10, a CUDA-capable NVIDIA GPU, and a working `nvidia-smi` command. Run the following commands from the project root. This example uses the CUDA 12.1 build of PyTorch 2.3.0. For other CUDA versions, replace the PyTorch installation command with the appropriate command from the [official PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v230).

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

## Data and Checkpoint Setup

Prepare the raw ECG data for the datasets you need and download our pretrained weights: [ecg_encoder.pt](https://github.com/ShaBoZhao/llm-guided-ecg-language-pretraining/releases/download/v1.0.0/ecg_encoder.pt).

After downloading the weights, replace the paths below with the local paths to your data directory and the pretrained weights. Run the commands in the same terminal you will use to run the script. Both variables support `~`.

```bash
export ECG_DATA_ROOT="~/datasets"
export WAVLM_CHECKPOINT="~/checkpoints/ecg_encoder.pt"
```

`ECG_DATA_ROOT` points to the top-level directory in the tree below. You only need to prepare the dataset you select. Keep the original filenames and subdirectories. The example shows one record per dataset. The project includes the CSV files for the data splits in `finetune/data_split/`.

```text
$ECG_DATA_ROOT/
├── ptbxl/records500/00000/
│   ├── 00001_hr.hea
│   └── 00001_hr.dat
├── downstream/chapman/WFDBRecords/08/089/
│   ├── JS08246.hea
│   └── JS08246.mat
└── cpsc2018/
    └── classification-of-12-lead-ecgs-the-physionetcomputing-in-cardiology-challenge-2020-1.0.2/
        └── training/cpsc_2018/g1/
            ├── A0001.hea
            └── A0001.mat
```

`WAVLM_CHECKPOINT` points to the `.pt` file for the pretrained backbone. The file must contain an `ecg_encoder_state` parameter dictionary that matches the ECG encoder in this project.

## Running the Script

Each command below runs one task. Change the GPU IDs as needed.

```bash
python run_linear_probe.py --dataset ptbxl --task super --ratio 10 --gpu 1
python run_linear_probe.py --dataset ptbxl --task sub --ratio 1 --gpu 0
python run_linear_probe.py --dataset ptbxl --task form --ratio 1 --gpu 0
python run_linear_probe.py --dataset ptbxl --task rhythm --ratio 100 --gpu 1
python run_linear_probe.py --dataset csn --ratio 100 --gpu 0
python run_linear_probe.py --dataset cpsc2018 --ratio 10 --gpu 1
```

| Argument | Usage |
| --- | --- |
| `--dataset` | Required. Choose `ptbxl`, `csn`, or `cpsc2018`. |
| `--task` | Required for PTB-XL. Choose `super` (diagnostic superclasses), `sub` (diagnostic subclasses), `form` (waveform morphology), or `rhythm` (heart rhythm). Omit this argument for other datasets. |
| `--ratio` | Required. Use `1`, `10`, or `100` to select 1%, 10%, or 100% of the training set, respectively. |
| `--gpu` | Physical GPU ID shown by `nvidia-smi`. Defaults to 0. |

## Results

Each run creates a separate directory under `finetune/ckpt/` in the project. The `[OUTPUT]` line in the startup log shows the exact path. In this directory, `metrics.json` stores the evaluation metrics and run parameters, and `best_val.pt` stores the linear classifier weights.

## Future Work

Our evaluation focuses primarily on the quality of ECG representations learned during upstream pretraining. Although our method showed some advantages in both downstream linear probing and cross-domain transfer evaluations, our zero-shot experiments used a matched setting to assess the transferability of the pretrained ECG representations, as described in Section 4.2 of the paper. We extracted the pretrained ECG backbone from each method, paired each backbone with the same text encoder and applied the same global alignment strategy across all methods. Holding the text representations and the cross-modal alignment procedure constant allowed us to compare the ECG backbones more directly. Our method showed a relative advantage under this matched setting.

However, zero-shot performance depends both on the quality of the ECG representations and on how well they align with the text representations. Consequently, there is still a substantial gap between our zero-shot results under this matched setting and the results achieved by the baseline methods' native zero-shot systems.

We want to avoid having to deploy the large language model (LLM) used during upstream pretraining for downstream prediction, as doing so would incur enormous computational costs. We are currently exploring how to achieve competitive zero-shot performance without requiring a large LLM at the downstream stage. The remaining code for this paper will be released alongside that new work upon its publication.
