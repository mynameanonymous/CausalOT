# Towards Uncertainty-aware Unsupervised Domain Adaptation for Videos and Time-Series with Causal Optimal Transport


## Overview of CausalOT
CausalOT is a domain adaptation algorithm tailored for multivariate time-series data, addressing both feature and structural (causal) shifts between source and target domains. It combines temporal and frequency representations using a dual-branch encoder—spectral convolutions for low-frequency patterns and CNNs for high-frequency features. To capture temporal dependencies, it computes Granger causality graphs for each domain and incorporates their structural differences into the adaptation process through a causal-aware cost matrix.

To align domains, CausalOT solves a Sinkhorn-based optimal transport (OT) problem using the causal cost matrix, enabling effective sample matching between domains. It further enhances adaptation with pseudo-labeling, selecting confident target predictions based on entropy. This approach makes CausalOT robust to both covariate and label shifts, offering a principled solution for unsupervised domain adaptation in time-series tasks.

![diagram](./d.jpg)

## Installation and Setup

### 1: Clone the Repository

```bash
git clone <repository-url>
cd CausalOT
```

### 2: Install Dependencies

```bash
pip install -r requirement.txt
```

**Requirements:**
- Python 3
- PyTorch == 1.7
- NumPy == 1.20.1
- scikit-learn == 0.24.1
- Pandas == 1.2.4
- skorch == 0.10.0
- openpyxl == 3.0.7

---

## Dataset Preparation

This project supports **video datasets** and **time-series datasets** for domain adaptation.

---

### Video Dataset Preparation

#### Data Structure

You need to extract frame-level features for each video. The expected folder structure is:

```
video_dataset/
  all_list/
    list_DATASET_train_SUFFIX-feature.txt
    list_DATASET_val_SUFFIX-feature.txt
    ...
  DATASET/
    RGB/
      CLASS_01/
        VIDEO_0001.mp4
        VIDEO_0002.mp4
        ...
      CLASS_02/
      ...
    RGB-feature/
      VIDEO_0001/
        img_00001.t7
        img_00002.t7
        ...
      VIDEO_0002/
      ...
```

- `RGB-feature/` contains all the pre-extracted feature vectors (`.t7` files) used for training/testing.
- `RGB/` contains the raw video files (only needed if you are extracting features yourself).
- `all_list/` contains all the file list `.txt` files for training and validation.

There should be at least two `DATASET` folders: a source training set and a target/validation set. For domain adaptation you will typically have a source dataset (e.g., `ucf101`) and a target dataset (e.g., `hmdb51`).

#### File Lists for Training/Validation

Each line in the file list `.txt` contains the full path of the video feature folder, the video frame number, and the video class index:

```
video_dataset/ucf101/RGB-feature/VIDEO_0001/ 100 0
video_dataset/ucf101/RGB-feature/VIDEO_0002/ 150 1
......
```

#### Pre-extracted Features (Download)

We provide pre-extracted features so you can skip feature extraction and directly run training/testing. You may need to manually edit the paths in the data list files to match your local setup.

**Features:**
- UCF: [download](https://www.dropbox.com/s/ebtc1hz1paz9bmz/ucf101-feat.zip?dl=0)
- HMDB: [download](https://www.dropbox.com/s/aiac0ytb9jt83a2/hmdb51-feat.zip?dl=0)
- Olympic: [training](https://www.dropbox.com/s/0ljfsp52hydyqht/olympic_train-feat.zip?dl=0) | [validation](https://www.dropbox.com/s/yh09a2th4hf8hqp/olympic_val-feat.zip?dl=0)

**Data Lists:**
- UCF-Olympic
  - UCF: [training list](https://www.dropbox.com/s/du8d3qrzs9h8phn/list_ucf101_train_ucf_olympic-feature.txt?dl=0) | [validation list](https://www.dropbox.com/s/0qrhuen3o27g9k5/list_ucf101_val_ucf_olympic-feature.txt?dl=0)
  - Olympic: [training list](https://www.dropbox.com/s/0eafz1kjk71i0i9/list_olympic_train_ucf_olympic-feature.txt?dl=0) | [validation list](https://www.dropbox.com/s/ku27uniw4xm7wpm/list_olympic_val_ucf_olympic-feature.txt?dl=0)
- UCF-HMDB<sub>small</sub>
  - UCF: [training list](https://www.dropbox.com/s/2g04infpxwysjfb/list_ucf101_train_hmdb_ucf_small-feature.txt?dl=0) | [validation list](https://www.dropbox.com/s/6fjour5n1dcabfy/list_ucf101_val_hmdb_ucf_small-feature.txt?dl=0)
  - HMDB: [training list](https://www.dropbox.com/s/q6e7jwhr1ktmrrt/list_hmdb51_train_hmdb_ucf_small-feature.txt?dl=0) | [validation list](https://www.dropbox.com/s/qh3h619bdo2q3h1/list_hmdb51_val_hmdb_ucf_small-feature.txt?dl=0)
- UCF-HMDB<sub>full</sub>
  - UCF: [training list](https://www.dropbox.com/s/jrahoh6u8k90iec/list_ucf101_train_hmdb_ucf-feature.txt?dl=0) | [validation list](https://www.dropbox.com/s/7359sfsflfkf60c/list_ucf101_val_hmdb_ucf-feature.txt?dl=0)
  - HMDB: [training list](https://www.dropbox.com/s/thj7mkzof6pgfmj/list_hmdb51_train_hmdb_ucf-feature.txt?dl=0) | [validation list](https://www.dropbox.com/s/s9yc43u87kjcdhx/list_hmdb51_val_hmdb_ucf-feature.txt?dl=0)

- Kinetics-Gameplay: please fill [**this form**](https://forms.gle/bziHhvQJGmi7hwF26) to request the features and data lists.
<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-nc-sa/4.0/88x31.png" /></a>
The Kinetics-Gameplay dataset is licensed under <a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a> for non-commercial purposes only.
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

---

## Training a Model

The experiments are organised in a hierarchical way such that:
- Experiments are collected under one directory assigned by `--experiment_description`.
- Each experiment could have different trials, each is specified by `--run_description`.
- Each experiment could have different independent runs, which is determined by `--num_runs`.

### Training on Video Data

```bash
python main.py  --experiment_description "UCF_to_HMDB_Small_Adapt" \
                --run_description "CausalOT_run" \
                --da_method CausalOT \
                --dataset HMDB_UCF_small \
                --backbone CNN \
                --num_runs 1 \
                --device cuda
```

For the full HMDB-UCF benchmark, use `--dataset HMDB_UCF_full`.

---

### Time-Series Datasets

Download the pre-processed versions of the following datasets and place them in the `data/` directory:

- [WISDM](https://researchdata.ntu.edu.sg/dataset.xhtml?persistentId=doi:10.21979/N9/KJWE5B)
- [HAR](https://researchdata.ntu.edu.sg/dataset.xhtml?persistentId=doi:10.21979/N9/0SYHTZ)
- [HHAR](https://researchdata.ntu.edu.sg/dataset.xhtml?persistentId=doi:10.21979/N9/OWDFXO)
- [Boiler](https://github.com/DMIRLAB-Group/SASA/tree/main/datasets/Boiler)
- [Sleep-EDF](https://researchdata.ntu.edu.sg/dataset.xhtml?persistentId=doi:10.21979/N9/UD1IM9)

To add a new time-series dataset (*e.g.,* `NewData`), place it in a folder named `NewData` in the `data/` directory.

Since `NewData` has several domains, each domain should be split into train/test splits with naming style as
`train_x.pt` and `test_x.pt`.

The structure of data files should be in dictionary form as follows:
`train.pt = {"samples": data, "labels": labels}`, and similarly for `test.pt`.

### Training on Time-Series Data

```bash
python main.py  --experiment_description WISDM  \
                --run_description W_CausalOT \
                --da_method CausalOT \
                --dataset WISDM \
                --backbone CNN \
                --num_runs 5
```

**Supported time-series datasets:** `HAR`, `EEG`, `WISDM`, `HHAR_SA`, `Boiler`

An example bash script is provided in `scripts/run_WISDM.sh`.

---

## Configuration

Add a class with the name of your new dataset in `configs/data_model_configs.py`.
You can find similar classes for existing datasets as guidelines.
Also, specify the cross-domain scenarios in the `self.scenarios` variable.
Finally, add another class with the same name in `configs/hparams.py` to specify the training hyperparameters.

To see and/or modify the default hyperparameters, please see `configs/hparams.py` and `configs/data_model_configs.py`.
